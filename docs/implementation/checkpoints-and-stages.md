# Checkpoints and fresh stages

Sources: [adapter snapshots](../../src/gammaboard_sampler.py),
[orchestrator persistence](../../src/glnis/core/nn/orchestrator.py), and
[proposal serialization](../../src/glnis/core/nn/sampler_module.py).

## Checkpoint contents

`sampler.snapshot()` requires `save_path`. It prepares a binary PyTorch checkpoint
in a temporary file beside that destination and returns JSON-safe metadata.
After the metadata is saved, `sampler.checkpoint_committed(snapshot=snapshot)`
atomically replaces the destination with the prepared file. GammaBoard sends
this acknowledgement; direct Python callers must send it themselves. Repeated
acknowledgements are harmless.

GammaBoard may miss the acknowledgement when a worker exits after the metadata
was committed. `from_snapshot()` and `from_stage()` therefore publish a prepared
file that the metadata still names before reading the destination. They skip a
prepared file older than the destination, so restoring older metadata never
replaces the binary of a newer acknowledged checkpoint.

| Location | Contents |
| --- | --- |
| Adapter metadata | Adapter kind/configuration, public domain, orchestrator snapshot reference, pending mapping weights |
| Orchestrator metadata | Kind, `destination`, prepared `temporary` path, configuration, training status (step, losses, evaluated-sample count, running statistics, inference flag), CPU and used CUDA RNG states |
| Binary checkpoint | Serialized module, optimizer state, scheduler state, training-strategy state (window in flight, replay buffer) |

The module is serialized with its Python class. Moving or renaming implementation
classes may require a checkpoint migration. Loading uses PyTorch/pickle and is
appropriate only for trusted files. A path is a mutable checkpoint destination:
saving again there replaces the previous binary state. A successful stage keeps
one binary artifact. Older metadata within that stage is not an independent
recovery point after another checkpoint replaces the binary; use a fresh stage
with its own destination to retain a separate proposal.

Inference prepares its binary once, including for a fresh inference-only stage.
Repeated inference snapshots reuse the prepared file until acknowledgement and
the published destination afterward. A changed output destination is materialized
once as well. The final training snapshot switches the live sampler to inference
only after the write succeeds; a failed write removes its temporary file and can
be retried without losing training buffers. The final training snapshot and
inference snapshots store no training-strategy state.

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
unfinished generation/feedback windows, training-strategy state (such as a
buffered-training replay buffer and the current window's composition), and
pending mapping factors. Outstanding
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

The binary state is read from `snapshot["orchestrator_snapshot"]["destination"]`,
even when the future output path changes. To relocate a standalone checkpoint,
update that source reference. Comparison restoration resolves its relative
checkpoint references automatically.

Exact recovery assumes that destination has been published and still contains
the binary corresponding to this metadata. A missing destination retains the
current initialization-from-configuration behavior; the prepared temporary file
is not used as a recovery source.

Changing proposal architecture, mapping, parser/graph configuration, or training
settings is rejected during exact recovery. Metadata must contain the current
configuration, domain, and `pending_mapping_weights` fields. There are no
configuration aliases, field migrations, or repairs for previous snapshots.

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
optimizer, scheduler, training strategy (with an empty replay buffer), and a new
draw sequence seeded by the effective stage seed. Stored points are not carried
over, so a stage may train the proposal on a different integrand.
Source pending feedback is discarded. It works with a fresh or previously
trained source proposal. Set `training_steps=0` for an inference stage.
Set the new stage's `save_path` explicitly to save it. Omitting it creates an
in-memory stage without inheriting the source output path; using the source's
destination is rejected. The new destination need not exist yet.

For a proposal-only handoff without source snapshot metadata, construct a new
sampler with top-level `load_path="checkpoints/source.pt"` and a separate
`save_path`. The orchestrator loads compatible proposal parameters and creates
fresh training buffers, optimizer/scheduler and draw state from the new settings.
`load_path` is not a recovery source for `from_snapshot()`; exact recovery continues
to read the snapshot's recorded destination.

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
cover atomic writes, artifact reuse and missed acknowledgements. [Training-state tests](../../tests/test_training_status.py)
cover window ownership, partial-window state, the status schema and exact stratified statistics; [strategy tests](../../tests/test_training_strategies.py)
cover buffered-training restore and stage resets. [Factory tests](../../tests/test_losses_and_schedulers.py)
cover registered custom components through both lifecycle factories.

The [local aggregator](../usage/local-runs.md#read-only-services) can save and
restore completed proposals with an integrand/configuration. It starts fresh
histories and does not reconstruct a partially accumulated local training-step
statistical record from a sampler checkpoint.
