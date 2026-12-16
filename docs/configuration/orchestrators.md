# Orchestrators, optimizers, losses, and schedulers

The current orchestrator is `kind="rectangular"`. Options below belong under
`[sampler.orchestrator]` in local TOML. Source:
[RectangularOrchestratorConfig](../../src/glnis/core/nn/orchestrator.py).

Direct orchestrator construction accepts `module_kwargs` for the proposal
configuration. Through `GammaBoardSampler`, set the adapter's `module` argument
(`[sampler.module]` in local TOML); the adapter routes it to `module_kwargs`.

| Option | Type | Default | Meaning / constraint |
| --- | --- | --- | --- |
| `kind` | string | `rectangular` | Registered orchestrator implementation |
| `seed` | nonnegative integer or Python `None` | `42` | Seeds initialization and draws; fresh stages seed a new run |
| `training_steps` | integer ≥ 0 | `100` | Number of evaluated training windows; zero starts in inference |
| `training_batch_size` | integer > 0 | `1000` | Rows per optimizer step; a window evaluates this many points unless it replays |
| `max_batch_size` | integer > 0 | `100000` | Maximum model forward-pass size; also caps an inference draw |
| `use_gpu` | boolean | `true` | Use CUDA when available; otherwise use CPU |
| `use_f64` | boolean | `true` | Float64 model/training buffers; false uses float32 |
| `gpu_id` | `"auto"` or integer ≥ 0 | `"auto"` | Select a visible CUDA device automatically or by index |
| `learning_rate` | positive finite number | `0.001` | Initial learning rate of the selected optimizer |
| `optimizer` | table | `{kind="adam"}` | Registered [optimizer](#optimizers); its learning rate is `learning_rate` |
| `loss` | table | `{kind="kl_divergence"}` | Registered objective |
| `scheduler` | table, `false`, or Python `None` | `{kind="cosineannealing"}` | Registered learning-rate scheduler; false/None disables it |
| `execution` | table | `{kind="eager"}` | Runtime sampling/probability execution policy |
| `training` | table | `{kind="on_policy"}` | [Training strategy](#training-strategies) |

A training draw can exceed `max_batch_size` by combining several forward passes,
but cannot exceed the ungenerated remainder of its training window.

## GPU selection

`gpu_id="auto"` selects the first visible GPU with no active processes, using
`nvidia-smi` process information matched by UUID. CUDA visibility and ordering
are preserved, including reordered `CUDA_VISIBLE_DEVICES`. If all GPUs are busy,
process information is unavailable, or a MIG UUID cannot be matched, selection
uses the largest free VRAM reported by CUDA. Ties choose the first visible GPU.
The process query has a five-second timeout and needs no NVML Python dependency.

An explicit integer selects that visible device; an out-of-range index raises
an error instead of selecting another GPU. `use_gpu=false`, or unavailable CUDA,
selects CPU. Automatic selection reflects occupancy at construction time and
does not reserve the device against other workers starting concurrently.

## Execution and compilation

Source: [execution.py](../../src/glnis/core/nn/execution.py). Execution is owned by
the orchestrator; the proposal remains a regular `nn.Module` for parameters,
device moves, optimizer state, and serialization.

`kind="eager"` accepts no additional options. `kind="torch_compile"` accepts:

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `backend` | nonempty string | `inductor` | PyTorch compiler backend |
| `sample` | table or boolean | `{fullgraph=true, dynamic=true}` | Compile sampling; `false` keeps it eager, `true` uses defaults |
| `prob` | table or boolean | `{fullgraph=true, dynamic=false}` | Compile complete-point training probabilities; `false` keeps them eager |

Method tables accept `torch.compile` keyword arguments, including `mode`,
`fullgraph`, `dynamic`, and `options`. Their backend inherits the outer setting
unless overridden in the method table. `options` include `fallback_random=true`
unless overridden, so Inductor draws random numbers as eager PyTorch does.
`torch.compile` refuses `mode` together with `options`, so a non-default Inductor
`mode` is expanded into its option table with `torch._inductor.list_mode_options`.
Explicit `options` take precedence: `mode="max-autotune"` with
`options={"triton.cudagraphs"=false}` tunes kernels without CUDA graphs. A
non-default `mode` requires the `inductor` backend. Compilation is lazy, with no constructor
warmup, and errors propagate rather than silently falling back. If explicitly
using `fullgraph=false`, PyTorch may split execution at graph breaks.

```toml
[sampler.orchestrator.execution]
kind = "torch_compile"

[sampler.orchestrator.execution.sample]
dynamic = true

[sampler.orchestrator.execution.prob]
dynamic = false
```

For fixed sampling batches, `sample={dynamic=false, mode="reduce-overhead"}`
enables the CUDA-graph experiment. The orchestrator marks execution boundaries,
and the training strategy copies retained samples and densities into its window
before another compiled call. NumPy conversion, feedback, losses, optimizer/scheduler
policy, `pdf`, `discrete_mass`, and the scoring of buffered-training
perturbations remain eager. Compilation of `prob` includes
the associated autograd work, but does not compile the whole optimization loop.

Training generation uses `no_grad`; completed runs use `eval` and
`inference_mode`. A fresh stage explicitly returns to training mode.
Execution settings are saved as metadata and may be overridden on restore;
compiled callables are rebuilt outside the serialized module. Saving a checkpoint
does not compile or warm up anything. See [recovery semantics](../implementation/checkpoints-and-stages.md)
and the [native six-dimensional report](../implementation/compilation-native-6d.md)
for checkpoint/recovery costs. The earlier [tensor-method report](../implementation/compilation-6d.md)
also covers the observed float32 gradient discrepancy.

## Training strategies

Source: [training.py](../../src/glnis/core/nn/training.py). A strategy decides
what each training window evaluates and which batches the optimizer sees. The
orchestrator still owns the optimizer, scheduler, execution policy and
persistence.

| `kind` | Behaviour |
| --- | --- |
| `on_policy` | Each window evaluates `training_batch_size` proposal draws and takes one optimizer step on them |
| `buffered` | Stores evaluated points; windows can replay stored points instead of evaluating new ones, draw some evaluated points around high-priority stored points, and add replay-only optimizer steps |

`on_policy` accepts no options. `buffered` accepts:

| Option | Type | Default | Meaning / constraint |
| --- | --- | --- | --- |
| `capacity` | integer > 0 | `65536` | Number of stored evaluated points |
| `max_age` | integer > 0 or Python `None` | `None` | Ignore points evaluated more than this many windows ago |
| `eviction` | `fifo` or `priority` | `fifo` | When full, overwrite the oldest points, or keep the highest priorities |
| `replay.count` | integer ≥ 0 | `0` | Replayed rows `R` in the window's first optimizer step; the window evaluates `N - R` points |
| `replay.selection` | `prioritized` or `top` | `prioritized` | Weighted random selection with unbiasing weights, or the highest priorities |
| `replay.priority_exponent` | finite number ≥ 0 | `1.0` | Exponent `alpha` applied to the priority; zero selects uniformly |
| `replay.uniform_floor` | number in `[0, 1]` | `0.05` | Uniform share `epsilon` mixed into prioritized selection |
| `replay.steps` | integer ≥ 0 | `0` | Extra replay-only optimizer steps of `N` rows after each window's first step |
| `perturb.count` | integer ≥ 0 | `0` | Evaluated points `P` drawn around stored points instead of from the proposal |
| `perturb.anchors` | integer > 0 | `64` | Number of highest-priority stored points used as perturbation centers |
| `perturb.kernel` | table | `{kind="truncated_normal"}` | Registered perturbation kernel |

`N` is `training_batch_size`; `replay.count + perturb.count` must be smaller than
`N`. Every window, including the first, evaluates `N - replay.count` points. They
enter the buffer before the window's replays are selected, so the first window
replays its own points and a newly found high-priority point can be replayed in
the same step. A point's priority is `|f| / q`, with the proposal density `q` at
generation, refreshed with the densities scored whenever the point is trained
on. Without valid anchors, as in the first window, perturbed slots are drawn
from the proposal. With both counts and `replay.steps` at zero, `buffered`
trains like `on_policy` while filling its buffer.

The `truncated_normal` kernel moves each internal continuous coordinate
independently by a normal step of width `bandwidth` (default `0.02`), truncated
to the unit interval. Discrete coordinates, including strata and hidden mapping
channels, are copied from the anchor.

```toml
[sampler.orchestrator.training]
kind = "buffered"
capacity = 32768
max_age = 20

[sampler.orchestrator.training.replay]
count = 256
steps = 2

[sampler.orchestrator.training.perturb]
count = 128
kernel = { kind = "truncated_normal", bandwidth = 0.01 }
```

`training_steps` counts evaluated windows and so fixes the integrand budget at
`training_steps * (N - replay.count)` evaluations. The scheduler counts optimizer
steps; its default horizon is `training_steps * (1 + replay.steps)`, which is
`training_steps` on policy. `prioritized` selection gives each replayed row the weight `1 / (M P(i))` for `M` valid stored points, so replays
represent the buffer as a uniform draw would; a positive `uniform_floor` keeps
every stored point selectable. `top` concentrates training on the largest
priorities and biases the objective towards them. Neither choice affects the
integration estimate, which uses only evaluated points.
See [sampling and feedback](../implementation/sampling-and-feedback.md#buffered-training)
for the density and weighting contract.

## Losses

Source: [losses.py](../../src/glnis/core/nn/losses.py). Each loss receives a training
batch (internal samples, raw feedback values, the densities the samples were
drawn from, strata, and optional estimator weights), differentiable proposal
probabilities of those samples, and the run's accumulated statistics.

| `kind` | Options | Purpose |
| --- | --- | --- |
| `kl_divergence` | `threshold`, `normalize_across_training_steps` | Forward KL objective for the absolute integrand target |
| `rkl_divergence` | `threshold`, `normalize_across_training_steps` | Reverse KL objective with sampling-density correction |
| `variance` | `threshold`, `normalize_across_training_steps` | Integration-variance objective |

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `normalize_across_training_steps` | boolean | `false` | Use accumulated integration estimates instead of just the current window's normalization |
| `stratified` | boolean | `false` | Compute separate objectives for the declared stratum axes, then combine them |
| `stratum_weights` | `variance`, `mass`, or `uniform` | `variance` | Multiply each stratum's batch fraction by its accumulated absolute-weight variance, absolute-weight mean, or one |
| `threshold` | positive finite number or Python `None` | `None` | Soft-clip each sample's normalized importance ratio `f / (q_sample A)` with `T asinh(x / T)` before the objective uses it |

`A` is the absolute-integral estimate that normalizes the objective: the
accumulated one with `normalize_across_training_steps`, otherwise the batch's.
The clipped ratio is fixed per sample, so each objective still drives the
proposal toward `|f|`; only the pull of large ratios is compressed. With a batch
normalization, a ratio cannot exceed the number of rows, so the clip only acts
when that number exceeds `threshold`. For `variance`, the pull of a sample grows
with the square of its clipped ratio, roughly `(T log ratio)²`, so the same
`threshold` protects much less than for the KL objectives. Its per-batch mean
uses the clipped ratios. All-zero windows advance training with
loss `0.0` and skip optimizer/scheduler updates. Nonfinite losses or gradients
skip the update and emit a runtime warning; the window still finishes.

## Optimizers

Source: [optimizers.py](../../src/glnis/core/nn/optimizers.py). Each kind is the
PyTorch optimizer of the same name. It receives the trainable proposal
parameters and `learning_rate`, which an enabled scheduler then adjusts. The
table cannot set `params` or `lr`.

| `kind` | Option | Default | Meaning |
| --- | --- | --- | --- |
| `adam` | `betas` | `[0.9, 0.999]` | Decay rates of the first and second moments |
| `adam` | `eps` | `1e-8` | Offset added to the second-moment root |
| `adam` | `weight_decay` | `0.0` | L2 penalty added to the gradient |
| `adam` | `amsgrad` | `false` | Use the running maximum of the second moments |
| `adamw` | `betas`, `eps`, `amsgrad` | as for `adam` | As for `adam` |
| `adamw` | `weight_decay` | `0.01` | Decoupled weight decay |
| `sgd` | `momentum` | `0.0` | Momentum factor |
| `sgd` | `dampening` | `0.0` | Momentum dampening |
| `sgd` | `weight_decay` | `0.0` | L2 penalty added to the gradient |
| `sgd` | `nesterov` | `false` | Nesterov momentum; requires positive momentum and zero dampening |

The default `{kind="adam"}` reproduces PyTorch's `Adam` with only a learning
rate. Options are validated when the orchestrator configuration is built.
Exact restore keeps the optimizer state and rejects a changed `optimizer`
table; a fresh stage builds the configured optimizer with empty state.

## Schedulers

Source: [schedulers.py](../../src/glnis/core/nn/schedulers.py). Implementations use
PyTorch's `step`, `state_dict`, and `load_state_dict` interface.

| `kind` | Option | Default | Meaning |
| --- | --- | --- | --- |
| `cosineannealing` | `T_max` | `max(training_steps * (1 + replay.steps), 1)` | Positive integer horizon in optimizer steps |
| `cosineannealing` | `eta_min` | `0.0` | Minimum learning rate |
| `step` | `step_size` | required | Positive integer number of updates between LR changes |
| `step` | `gamma` | `0.1` | Multiplicative factor |
| `exponential` | `gamma` | required | Multiplicative factor per update |

Use `scheduler=false` in TOML or Python; Python also accepts `scheduler=None`.
Losses and enabled schedulers use their component tables. Configuration aliases
from previous schemas are not accepted.

For which settings can change during restore or stage transfer, see
[checkpoints and stages](../implementation/checkpoints-and-stages.md).
