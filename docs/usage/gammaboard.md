# Running with GammaBoard

Install the sampler using the [project README](../../README.md), then follow the
[example-resource setup](../../examples/README.md). `glnis-gammaboard-sampler`
(`python -u -m run_sampler`) is a process-protocol entry point: GammaBoard starts it
and exchanges framed requests on stdin/stdout. It is not a standalone integration
command and waits for requests when launched by itself.

GammaBoard owns run/task scheduling and evaluators. This project supplies the
sampler and its Python/ML environment. For deployment topology, use GammaBoard's
[local/Slurm overview](../../../gammaboard/docs/hybrid-slurm.md). Cross-repository
links here assume a sibling checkout named `gammaboard`; this sampler checkout
can be named `gammaboard_nis`, `glnis_gammaboard_api`, or something else.

## Choose where the sampler runs

| Sampler runtime | What the run card launches | Setup |
| --- | --- | --- |
| Local virtual environment | Absolute installed `glnis-gammaboard-sampler` path | [Python installation](../../README.md#python-installation) |
| Local Nix runtime | Absolute `result/bin/python -u -m run_sampler` | [Nix builds](../../README.md#nix-builds-and-editable-development) |
| Process-provider container | `apptainer exec ... glnis.sif glnis-gammaboard-sampler` | [Sampler image guide](../../ops/ubelix/README.md) |
| Hybrid Slurm sampler node | `/gb-process-sampler glnis-gammaboard-sampler` | [GammaBoard remote-sampler workflow](../../../gammaboard/ops/hybrid/README.md#optional-move-the-sampler-into-slurm) |

These fields belong inside the sampling task's `[task_queue.sampler.config]`:

```toml
kind = "process_sampler"
command = ["/absolute/sampler/.venv/bin/glnis-gammaboard-sampler"]
cwd = "$resources/.."
```

For Nix, replace `command` with:

```toml
command = ["/absolute/sampler/result/bin/python", "-u", "-m", "run_sampler"]
```

For a provider container launched directly by the sampler node:

```toml
command = ["apptainer", "exec", "--cleanenv", "--nv", "--bind", "/host/checkpoints:/checkpoints", "--pwd", "/checkpoints", "/host/images/glnis.sif", "glnis-gammaboard-sampler"]
```

Replace the paths and create the host checkpoint directory first. The image and
host bind source must be visible from the sampler node; a path on your laptop is
not automatically available on Slurm. If the node itself runs in a container,
both outer and inner binds matter. The hybrid wrapper handles this layout using
`HYBRID_SAMPLER_IMAGE` and `HYBRID_SAMPLER_STATE`; use that workflow instead of
assuming an outer `/gb-resources` mount is inherited by the provider.

Use `--nv` with a GPU allocation and forward its device mask through `--cleanenv`
as described in the [canonical UBELIX guide](../../ops/ubelix/README.md#gpu-runtime-what-is-needed).
For CPU execution, omit `--nv` and set `use_gpu=false`. Compiler caches also need
explicit writable binds. An absolute venv executable still inherits the worker's
environment; test imports in that environment when diagnosing Python/library errors.

## Process arguments and paths

GammaBoard supplies `domain` and `evaluator_metadata`. The process `args` table is
passed directly to `GammaBoardProcessSampler` (the `GammaBoardSampler` constructor);
it has no local-run `[sampler]` wrapper.
For example, inside one sampling task:

```toml
[task_queue.sampler.config.args]
save_path = "/checkpoints/run-001/train.pt"
module = { kind = "mixed flow" }

[task_queue.sampler.config.args.orchestrator]
kind = "rectangular"
training_steps = 10
training_batch_size = 128
use_gpu = false
execution = { kind = "eager" }
loss = { kind = "kl_divergence" }
```

Use a real writable path for the selected runtime. The example `/checkpoints`
path is the container mount above; local processes need a local path instead.
See the [configuration overview](../configuration/README.md) for the complete schema.

| Field | Resolution |
| --- | --- |
| Evaluator `state_folder` | GammaBoard evaluator's configured resource roots |
| `command` and `cwd` | GammaBoard expands `$resources` to the worker's first resource root; absolute paths avoid checkout-name assumptions |
| Sampler `args.save_path`, `load_path` | Paths seen by the sampler; relative values use its actual process cwd, including any container `--pwd` |
| Campaign `child_run.file` / `children.run.file` | Definition base directory, before replacement expansion; see [resource setup](../../examples/README.md#validate-and-submit) |

`$resources` is not recursively expanded inside sampler `args`. Give independent
training runs distinct checkpoint destinations. The sampler's binary checkpoint
files must survive worker/job replacement; a database backup alone does not
contain them.

## Select and submit a run

The templates live under [templates/runs/gammaboard_nis](../../examples/templates/runs/gammaboard_nis/):

- [Training then inference](../../examples/templates/runs/gammaboard_nis/gammaloop_train_sample.toml)
  and its [sign-stratified variant](../../examples/templates/runs/gammaboard_nis/gammaloop_train_sample_sgn_stratified.toml).
- [Pretrained inference](../../examples/templates/runs/gammaboard_nis/gammaloop_pretrained_inference.toml).
- Process-specific cards/campaigns under [epem_a_ttxh](../../examples/templates/runs/gammaboard_nis/epem_a_ttxh/),
  [epem_a_ttx](../../examples/templates/runs/gammaboard_nis/epem_a_ttx/), and
  [gg_hhh](../../examples/templates/runs/gammaboard_nis/gg_hhh/).
- NLO smooth-reference angular moments with GammaLoop's native channels, training on an
  observable component through a defensive mixture: [epem_z_bbx](../../examples/templates/runs/gammaboard_nis/epem_z_bbx/)
  and [epem_az_ttx](../../examples/templates/runs/gammaboard_nis/epem_az_ttx/), with optional
  [diagnostic tasks](../../examples/templates/tasks/gammaboard_nis/smooth_moments_diagnostics.toml).
  Their headers list the runtime settings the state must be prepared with.

Treat graph indices, targets, budgets and runtime paths as example settings.
Match them to the state actually generated; titles and historical graph labels
are not a substitute for checking its group selection. Set `sampler_command` in
`replacements` for a standalone template or `child_replacements` for a campaign.
The supplied relative executable paths depend on a particular installation.

Some current cards explicitly select `torch_compile`, even where an old comment
says eager is the default. To choose eager execution, set the whole replacement
to `execution = { kind = "eager" }`. Similarly, `scheduler = false` disables it.
GammaBoard expands a whole `$(name:default)` placeholder as a typed value.

Use `gb run validate` / `gb run create`, with the explicit definition base shown
in [resource setup](../../examples/README.md#validate-and-submit). Those operations
run on the service; validation does not create a run. For an offline check on the
sampler/evaluator host, `gb local run validate FILE` uses that host's instance;
`--probe` additionally constructs configured task runtimes. Native GammaLoop
preflight uses saved metadata, while external-provider discovery can start a process.
Neither mode proves that all remote compute-node paths are accessible.

Task definitions can be appended with `gb run task append RUN FILE`; task names
must be unique in that run. PDF diagnostics must match the selected domain,
discrete coordinates and source task name (the baseline names inference `sample`).
See GammaBoard's [CLI reference](../../../gammaboard/docs/local-cli.md).

## Training, checkpoints and inference

The baseline's `train` task uses `publish_result=false` and a vector accumulator,
so training does not publish inference estimates or request observable output.
Its `sample` task hands the trained proposal to a fresh inference stage with
`from_stage = "train"`, an explicit process-sampler `config` whose `args` set
`orchestrator.training_steps = 0` and a separate `save_path`, and a fresh observable
accumulator. Restoring the completed training task with `{ from_name = "train" }`
would return `FINISHED`, which is permanent. Without its own `orchestrator.seed`,
the stage derives a seed from the training seed instead of repeating its draws; give
several stages of one source distinct explicit seeds (see
[fresh stages](../implementation/checkpoints-and-stages.md#fresh-stages)). Keep
`train_samples >= train_steps * train_batch_size`; equality makes the displayed
training progress match the requested windows.

Draws report `training_remaining`. Full outstanding windows report `WAITING`;
feedback advances the optimizer, and completed training stops requesting feedback.
GammaBoard sends each projected evaluator value multiplied by the draw's complete
weight (the sampler weight times any batch-transform factors), with its stratum
mask. The worker entry point uses `GammaBoardProcessSampler`, which removes only
the proposal's `1/q`, so training uses the mapped value times the outer factors.
Do not divide feedback by the weights or send raw values to the worker; see the
[feedback conventions](../implementation/sampling-and-feedback.md#feedback-conventions-and-correction-ownership).

Feedback containing NaN or infinite values, in any row, raises `ValueError`
before training state changes, as do malformed stratum labels; nothing is clipped
or masked to zero. Set `reject_flagged_rows = true` on the GammaLoop evaluator
(also when it is a `group_mean` child) so that rows GammaLoop flags as NaN or
unstable fail their batch instead of reaching the sampler; see the
[refused values](../implementation/sampling-and-feedback.md#values-that-are-refused).

Configure `save_path` before using GammaBoard: this sampler requires it for
`snapshot()`, including inference snapshots. GammaBoard's periodic checkpointing,
completion and shutdown can request snapshots. The sampler prepares its file and
publishes it on `checkpoint_committed`; retain that binary alongside the database.
A worker can stop after the database save but before that notice. Recovery then reads
the prepared `<save_path>.*.tmp` file, so do not remove these files while their run or
stage may still be resumed. If no file matches a snapshot with training progress,
[recovery fails](../implementation/checkpoints-and-stages.md#exact-recovery)
instead of continuing with another proposal.
Exact recovery (`from_snapshot`) and a fresh stage (`from_stage`) have different
reset/override rules. Follow [checkpoints and stages](../implementation/checkpoints-and-stages.md),
including a separate destination for a new stage that must preserve its source.
Checkpoints from workers that treated weighted feedback as raw lack
`weighted_feedback` and cannot be resumed; start a new run from their published
proposal with top-level `load_path`.

## GammaLoop inputs

Generate evaluator states using GammaBoard's pinned preparation helper, following
[resource setup](../../examples/README.md#generate-a-state). A saved-state format
mismatch requires regeneration with the matching build/runtime. The ordinary
core process sampler can be used with GammaBoard's native GammaLoop evaluator.
Optional coordinate mappings are described separately in
[mapping configuration](../configuration/mappings.md).

A GammaLoop evaluator wrapped in GammaBoard's `group_mean` (`views = n`) is
supported without a mapping. The sampler then draws the packed `n * d` continuous
coordinates as one point and trains on the group mean; it refuses a `mapping`, a
domain that does not pack whole views, and malformed or nested group metadata.
See [grouped observations](../implementation/sampling-and-feedback.md#grouped-observations).

## Compilation and the process deadline

GammaBoard currently allows **300 seconds per process request**, including
initialization, generation, feedback and snapshots. There is no run-card override.
`shutdown_grace_seconds` controls process shutdown, not that request deadline.

Compilation is lazy. First use, new batch shapes and the transition to inference
can trigger compilation inside a timed request. Start with eager execution when
checking a deployment. For compiled workloads, use a persistent writable
`TORCHINDUCTOR_CACHE_DIR`/Triton cache and the actual model, device, precision and
batch shapes. A populated cache reduces repeated compilation; it does not extend
the timeout. See [GPU/cache bindings](../../ops/ubelix/README.md#data-and-compiler-cache-bindings)
and the [recorded compilation measurements](../implementation/compilation-native-6d.md).
