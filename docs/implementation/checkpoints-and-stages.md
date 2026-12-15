# Checkpoints and fresh stages

Sources: [adapter snapshots](../../src/gammaboard_sampler.py),
[orchestrator persistence](../../src/glnis/core/nn/orchestrator.py), and
[proposal serialization](../../src/glnis/core/nn/sampler_module.py).

## Checkpoint contents

`sampler.snapshot()` requires `save_path`. It prepares a binary PyTorch checkpoint
in a temporary file beside that destination and returns JSON-safe metadata.
After the metadata is saved, `sampler.checkpoint_committed(snapshot=snapshot)`
atomically replaces the destination with the prepared file. GammaBoard sends
this acknowledgement; direct Python callers must send it themselves.

| Location | Contents |
| --- | --- |
| Adapter metadata | Adapter kind/configuration, public domain, orchestrator snapshot reference, pending mapping weights, feedback convention (`weighted_feedback`) |
| Orchestrator metadata | Kind, `destination`, prepared `temporary` path, `proposal_id`, configuration, training buffers/status, CPU and used CUDA RNG states |
| Binary checkpoint | Serialized module, optimizer state, scheduler state, `proposal_id` |

`proposal_id` names one state of the module, optimizer and scheduler. Every completed
training window starts a new one, so metadata can be matched with its binary. It is
null while the proposal is still the one its configuration initializes.

The metadata is strict JSON at every point of a training window: buffer rows that
are not generated or fed yet contain zeros.

The module is serialized with its Python class. Moving or renaming implementation
classes may require a checkpoint migration. Loading uses PyTorch/pickle and is
appropriate only for trusted files. A path is a mutable checkpoint destination:
saving again there replaces the previous binary state. A successful stage keeps
one binary artifact. Older metadata within that stage is not an independent
recovery point after another checkpoint replaces the binary; use a fresh stage
with its own destination to retain a separate proposal.

A proposal that no longer changes, in inference or after completed training,
prepares its binary once, including for a fresh inference-only stage. Repeated
snapshots reuse the prepared file until acknowledgement and the published
destination afterward. If the prepared file disappears before it is published,
the next snapshot writes a new one; the destination may still hold an older
proposal. A changed output destination is materialized once as well.

Completed training reports `FINISHED`, and a snapshot of it restores to that
state. The GammaBoard worker adapter's snapshots never change later draws, so it
stays finished permanently, as GammaBoard requires; continue its proposal in a
[fresh inference stage](#fresh-stages). The raw adapter (local runner and direct
callers) instead hands completed training to inference after its final snapshot
is written, and returns inference metadata. A failed write removes its temporary
file and can be retried without losing training buffers. Without a checkpoint
destination, call `sampler.orchestrator.enter_inference()` explicitly.

Mappings are reconstructed from adapter configuration. If their graph data come
from GammaLoop metadata rather than explicit `graph_properties`, the state and
optional parsing dependencies must remain available at reconstruction time.
Custom mapping-local RNGs/state are not automatically part of the default
orchestrator's PyTorch RNG persistence.

## Exact recovery

Given a sampler configured with a checkpoint path:

```python
snapshot = sampler.snapshot()
sampler.checkpoint_committed(snapshot=snapshot)
restored = GammaBoardSampler.from_snapshot(
    snapshot=snapshot,
    domain=sampler.domain,
    init_args={"save_path": "checkpoints/resumed.pt", "orchestrator": {"use_gpu": False}},
)
```

`from_snapshot()` keeps the proposal, optimizer/scheduler states, counters,
unfinished generation/feedback windows, and pending mapping factors. Outstanding
feedback must still arrive in its original order. This supports recovery during
a partially completed training window.

The public domain must remain compatible. These runtime/output settings may be
overridden through `init_args`:

| Setting | Location | Effect |
| --- | --- | --- |
| `save_path` | adapter | Future checkpoint destination |
| `use_gpu` | orchestrator | Device preference |
| `gpu_id` | orchestrator | Visible device index or automatic selection |
| `use_f64` | orchestrator | Model and training-buffer precision |
| `max_batch_size` | orchestrator | Generation/forward-pass chunk limit |
| `execution` | orchestrator | Eager/compiled policy and per-method compiler settings |

The binary state is read from the source paths in `snapshot["orchestrator_snapshot"]`,
even when the future output path changes. To relocate a standalone checkpoint,
update its `destination`. Comparison restoration resolves its relative
checkpoint references automatically.

GammaBoard commits the metadata before it sends the acknowledgement, and a worker can
stop in between. The supplied snapshot is authoritative in that case. Its prepared
`temporary` file holds the matching state while `destination` still holds an older
proposal or nothing, so recovery and stage handoff read the prepared file first and
the destination otherwise. Restoring only reads both paths. Publication still
requires `checkpoint_committed`, which can be repeated safely.

| Files found | Exact recovery or stage handoff |
| --- | --- |
| Prepared file with the snapshot's `proposal_id` | Uses it, whatever the destination contains |
| Otherwise, destination with that `proposal_id` | Uses it: the snapshot, or a later one from the same training window, was published |
| No matching binary, after a training step, with buffered training draws, or for a proposal loaded from another stage | Raises `ValueError`; the saved counters, buffers and statistics would describe another proposal |
| No matching binary, initial checkpoint without draws of a proposal initialized from its configuration | Initializes again from that configuration |

Keep `<save_path>.*.tmp` files while a snapshot that names them may be restored. A
prepared file that is never acknowledged is not removed automatically, because a saved
stage can still refer to it. Files are closed before metadata is returned, but not
flushed to the storage device: a host power failure can still lose a recent file, and
recovery then fails instead of using older state.

Changing proposal architecture, mapping, parser/graph configuration, or training
settings is rejected during exact recovery. Metadata must contain the current
configuration, domain, `pending_mapping_weights`, and `weighted_feedback` fields.
There are no configuration aliases, field migrations, or repairs for previous snapshots.

Unfinished training resumes only if its recorded `strat_cardinalities` are those of the
domain's sampled stratum axes. Versions that ignored the strata of nested discrete
domains recorded none, and trained the joint objective even with `loss.stratified=true`.
Their snapshots are refused before any state is restored. Use a
[fresh stage](#fresh-stages) to keep the proposal with new optimizer state, counters and
statistics. With `loss.stratified=false` only the recorded statistics lack the strata, so
the version that wrote the snapshot can also finish the run. Completed training and
inference no longer use strata, and their snapshots resume.

`weighted_feedback` records whether the
[GammaBoard worker adapter](sampling-and-feedback.md#feedback-conventions-and-correction-ownership)
wrote the snapshot. Ingested targets and statistics have the same meaning for
both adapters, so either adapter may restore a snapshot without outstanding
training draws, such as a completed proposal. Outstanding draws await feedback in
their original convention: restoring them requires the same adapter class, and
the raw adapter's `pending_mapping_weights` must match them. These checks run
before any orchestrator or RNG state is restored. Metadata without
`weighted_feedback` predates this field; GammaBoard workers of that version
treated weighted feedback as raw. Such metadata cannot be restored or used as a
stage source. Start a new run from its published proposal binary with top-level
`load_path` instead.

Restoring retains the saved numerical state and RNG states. Subsequent bitwise
continuation also depends on the execution environment, including compiler
artifacts. Device or precision overrides can change numerical results.

Execution callables are runtime objects, outside the serialized module. Saving a
checkpoint retains the raw module and training state without compilation. Restore
recreates the execution policy after device/precision placement and restores RNG
last; compilation happens lazily on first use and may reuse compatible PyTorch
caches. Switching eager/compiled policies or compiler settings can change random
streams and arithmetic and is not a promise of bitwise-identical continuation.
No compiler cache is required to read the checkpoint.
The [native six-dimensional benchmark](compilation-native-6d.md) recovered
bitwise with reused compiler artifacts. With an empty Inductor cache, some CUDA
graph runs differed at floating-point roundoff despite exactly restored state;
fresh compilation is not a guarantee of bitwise continuation.
The checkpoint is initially read on CPU; module/buffer placement and optimizer
loading then move the appropriate tensors, preserving Adam's CPU step counters.

## Fresh stages

```python
stage = GammaBoardSampler.from_stage(
    source_state=snapshot,
    source_args={},
    domain=sampler.domain,
    init_args={
        "save_path": "checkpoints/stage.pt",
        "orchestrator": {
            "training_steps": 20,
            "training_batch_size": 256,
            "learning_rate": 0.0005,
            "loss": {"kind": "variance"},
        },
    },
)
```

A stage keeps compatible proposal parameters and inherits source settings, with
`init_args` overrides. It creates fresh training buffers, statistics, counters,
optimizer, scheduler, and draw sequence.
Source pending feedback is discarded. It works with a fresh or previously
trained source proposal. Set `training_steps=0` for an inference stage.
Set the new stage's `save_path` explicitly to save it. Omitting it creates an
in-memory stage without inheriting the source output path; using the source's
destination or prepared file is rejected. The new destination need not exist yet.

Only `init_args["orchestrator"]["seed"]` chooses a stage's seed; neither the
source configuration nor `source_args` does. An explicit seed is used as given:
repeating the source's seed, or one equal to it modulo 2^32 on CPU, repeats the
source's draws, and siblings given the same seed share theirs. Without an explicit
seed, a stage of a seeded source uses the first NumPy `SeedSequence` child of the
source's recorded seed. This 32-bit seed never equals the low 32 bits of the source
seed and is recorded as the stage's own seed, so a later stage derives the next
child. Sibling stages of one source therefore share a derived stream: give each an
explicit distinct seed. A stage of a source with `seed=None`, or with an explicit
`seed=None`, instead continues the generator states recorded by the source
checkpoint: the CPU state, and the CUDA state when the stage runs on CUDA and the
source recorded one. A source that ran on CPU records no CUDA state. This continues
the source's draws only from a checkpoint taken after them, such as the final
checkpoint of a finished GammaBoard task.

For a proposal-only handoff without source snapshot metadata, construct a new
sampler with top-level `load_path="checkpoints/source.pt"` and a separate
`save_path`. The orchestrator loads compatible proposal parameters and creates
fresh training buffers, optimizer/scheduler and draw state from the new settings.
Its configured seed is used as given: reusing the source run's seed repeats its draws.
A missing `load_path` file raises `FileNotFoundError` instead of initializing an
untrained proposal. `load_path` is not a recovery source for `from_snapshot()`;
exact recovery continues to read the snapshot's recorded files.

The orchestrator explicitly selects training/evaluation mode from the new stage's
training status. Starting fresh training on a saved evaluation-mode module returns
it to training mode and creates new execution callables.

Proposal architecture, mapping, parser/graph configuration, public domain, and
orchestrator kind remain compatible. In particular, this factory does not
convert a rectangular orchestrator into a different orchestrator implementation.
`source_args` remains part of the GammaBoard stage-handoff protocol; the sampler
inherits configuration from the required snapshot metadata.

## Verification and local services

[Recovery tests](../../tests/test_sampler_checkpoints.py) cover pending feedback,
JSON metadata, precise continuation, runtime/precision overrides and strict field
names. [Stage tests](../../tests/test_sampler_stages.py) cover fresh training and
proposal-only loading; [publication tests](../../tests/test_checkpoint_commit_protocol.py)
cover atomic writes, artifact reuse, recovery after a lost acknowledgement, and
completed training across worker snapshots and frozen stages.
[Training-state tests](../../tests/test_training_status.py) cover owned buffers, exact
stratified statistics and refused feedback. [Factory tests](../../tests/test_losses_and_schedulers.py)
cover registered custom components through both lifecycle factories.

The [local aggregator](../usage/local-runs.md#read-only-services) can save and
restore completed proposals with an integrand/configuration. It starts fresh
histories and does not reconstruct a partially accumulated local training-step
statistical record from a sampler checkpoint.
