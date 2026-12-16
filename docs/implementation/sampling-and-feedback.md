# Sampling and feedback contract

Sources: [GammaBoardSampler](../../src/gammaboard_sampler.py),
[RectangularOrchestrator](../../src/glnis/core/nn/orchestrator.py), and
[RectangularTrainingStatus](../../src/glnis/utils/types.py).

## Public arrays and internal coordinates

For `N` samples, the public `SampleBatch` contains:

| Field | Shape | Meaning |
| --- | --- | --- |
| `xs_discrete` | `(N, public_discrete_dims)` | Public discrete coordinates, including singleton axes |
| `xs_continuous` | `(N, public_continuous_dims)` | Coordinates after optional mapping |
| `weights` | `(N,)` | Integration weights, already including proposal and mapping corrections |
| `training_remaining` | positive integer or `None` | Ungenerated training-window size before this draw, or no feedback request |

All discrete cardinalities are positive. Continuous dimensions can be zero in
the sampler API. Internal discrete cardinalities consist of the public axes
followed by hidden mapping axes; singleton axes are removed before model
construction. Generation restores them as zero-valued columns before mapping.

A module's sampled tensor packs discrete and continuous coordinates according to
its configuration. `to_disc_cont()` splits this tensor into NumPy arrays. The
orchestrator retains internal samples and their original probabilities for the
loss; it does not reconstruct them from mapped evaluator coordinates.

## Training-window lifecycle

1. `generate(max_samples)` receives a positive integer bound. During training it
   returns at most the ungenerated window remainder; internally it may combine
   several model forward passes.
2. Generated internal samples/probabilities are appended to training buffers.
3. When a full window has been generated but its feedback is incomplete,
   generation returns `GenerationStatus.WAITING`.
4. `feedback(Feedback(...))` supplies values in generation order, in the
   adapter's [feedback convention](#feedback-conventions-and-correction-ownership).
   Feedback cannot exceed the number of generated but unconsumed training samples.
5. A complete window triggers optimization, records the loss, increments the step,
   and resets the active buffer counts.
6. After `training_steps`, generation reports `FINISHED`; extra valid feedback is
   ignored, while [invalid feedback](#values-that-are-refused) is still refused. The GammaBoard worker stays finished. The raw adapter's final snapshot,
   or an explicit `enter_inference()`, continues in inference, whose draws have
   `training_remaining=None`.

The GammaBoard process contract supplies complete draws. The buffers also support
fragmented draws/windows and persist their unfinished contents for recovery.
Every draw is copied into owned training buffers, including full windows, so
later CUDA-graph invocations cannot overwrite retained outputs. Training
generation uses `no_grad`; completed training switches the proposal to `eval`
and generates under `inference_mode`. See [execution options](../configuration/orchestrators.md#execution-and-compilation).
The local runner handles this handoff automatically. Snapshots never change a
GammaBoard worker's draws: it continues the trained proposal in a fresh inference
stage; see [the checkpoint lifecycle](checkpoints-and-stages.md). Inference is then
available until the caller's external budget is exhausted.

All-zero windows advance without changing the proposal or stepping the scheduler.
Nonfinite losses/gradients skip optimization, as do gradients whose squares overflow:
Adam accumulates those squares, and an infinite one would freeze its parameter for
the rest of the run. Such skips still complete a window and are visible in loss history.

### Values that are refused

Values that cannot be used correctly raise `ValueError` before they change training
state; nothing is clipped or replaced.

| Check | Refused | State afterwards |
| --- | --- | --- |
| Generated draw, before it is recorded | Density `q` that is nonpositive or nonfinite, `1/q` that is infinite in the model precision, nonfinite internal coordinates | No row of the draw is retained, including its earlier chunks |
| Each feedback call, also after training | A non-one-dimensional array; a NaN or infinite value in any row, including rows the stratum mask removes; stratum labels that do not label every value within their prefix table | Unchanged |
| Each training feedback call | Wrong count, or a target that is nonfinite in the training precision | Unchanged |
| Feedback completing a window | A weighted value `target/q` anywhere in the window above `min(max(training dtype), 1.2e142)` | Unchanged; the window stays open |

The last check protects the running statistics, which square these values. They are
always accumulated in float64, so every weighted value that float32 can represent has
a finite variance. The float64 bound leaves room for the sample counts that multiply
the squares; accepting a window therefore cannot make a later one fail. The message
names the sample: when an earlier draw of the window supplied it, sending the last
draw again cannot succeed. Restore an earlier checkpoint or start a new stage.

The SDK already refuses nonfinite values when it constructs `Feedback`. The
orchestrator checks again ([`checked_feedback_values`](../../src/glnis/core/nn/orchestrator.py)),
since the arrays stay mutable and direct callers build their own objects. A
nonfinite value marks a failed evaluation even in a masked row; masking it to zero
would silently train on a different window. Feedback from evaluations that succeeded
only numerically is not detectable here: configure GammaBoard's GammaLoop evaluator
with `reject_flagged_rows = true`, so that rows flagged as NaN or unstable fail their
batch before any feedback is sent. After a refusal, the same draw accepts its valid
feedback as if nothing had been sent.

Finite internal coordinates outside the unit cube are not refused by themselves, as
a custom module can define another support. For the built-in flow, points outside
its support have density zero. A finite point that its networks map to a
nonfinite latent coordinate instead has density NaN, because zero would be wrong
and a `uniform_fraction` would turn it into a plausible `epsilon * u`. For the
same reason a failed flow draw invalidates its row even when a uniform draw
replaces it.

Coordinate mappings multiply the public weights after generation. The worker
adapter checks every draw, mapped or not, for positive and finite weights and
finite coordinates, as required by the GammaBoard SDK. If the mapping raises
or this check fails, the draw is refused. Earlier outstanding draws keep their
feedback positions. This does not rewind the random stream. The local runner
counts nonfinite contributions as failures.

## Feedback conventions and correction ownership

`Feedback.unmasked_values` contains one value per generated sample.
`Feedback.values` applies the requested/actual stratum mask when assignments are
present. The adapters create corrected feedback without mutating the caller's
array or losing its assignments.

If the internal proposal probability is `q`, the mapping Jacobian is `J`, and
the separate integration correction is `r`, the returned batch weight is
`J * r / q`. The loss and the training statistics divide by `q` themselves, so
they receive the target `J * r * T * f`. Here `f` is the masked evaluator value
and `T` is the product of any outer factors applied after generation (one for
the local runner). The two adapters differ only in what their callers send:

| Caller | Adapter | Feedback value | Target supplied to the orchestrator |
| --- | --- | --- | --- |
| Local runner or direct Python use | `GammaBoardSampler` | `f` | `f * J * r` |
| GammaBoard worker ([run_sampler.py](../../src/run_sampler.py), `glnis-gammaboard-sampler`) | `GammaBoardProcessSampler` | `W * f`, with `W = T * J * r / q` | `W * f * q = J * r * T * f` |

GammaBoard multiplies each projected value by the draw's complete outer weight,
the product of the returned sampler weight and any later weight factors.
GammaBoard requires sampler weights to be finite and strictly positive.
The projection itself may be signed or zero.
The worker adapter asks the orchestrator to remove its own `1/q`, using the
probability retained for that draw in the training buffer. It never divides by
`J`, `r` or `T` and keeps no pending adapter state. Information lost through
rounding, underflow or overflow on the wire cannot be recovered. Treating
weighted feedback as raw applies the proposal correction twice.

The raw adapter stores pending `J * r` values in feedback order as
`pending_mapping_weights` in snapshot metadata; the worker adapter leaves this
list empty. Both copy feedback into owned buffers and
[check it](#values-that-are-refused) before changing any training state. Snapshots
record the convention; exact restore of outstanding draws requires the same
adapter, see [persistence](checkpoints-and-stages.md#exact-recovery).
See [mapping semantics](mappings.md).

### Grouped observations

GammaBoard's [`group_mean`](../../../gammaboard/docs/group-mean.md) evaluator packs
`n` views of a child's `d` continuous coordinates into one draw of `n * d`
coordinates. Its evaluator metadata nests the child's:
`{"kind": "group_mean", "views": n, "child": {"kind": "gammaloop", ...}}`.
The draw keeps one weight `W`, and the worker receives `W * mean(f_1, ..., f_n)`.
The proposal therefore samples the packed point as a whole, `1/q` is removed once,
and the target is `T * mean(f_1, ..., f_n)`. Feedback lengths, training windows,
checkpoints and pending draws count whole draws.

`parse_gammaloop_metadata` returns the child's GammaLoop metadata with its `views`.
The adapter records them as `views` (one without a group). It requires a purely
continuous public domain whose width is a positive multiple of `views`, and refuses
malformed or nested groups. It also refuses any coordinate `mapping` with a group:
each view would need its own Jacobian, which a single weight cannot carry, and a
graph mapping would treat the packed views as one point. A defensive
`uniform_fraction` mixes in the uniform density of the packed cube, so `W <= 1/epsilon`.

## Strata

Rectangular domains may declare leading stratum axes, through `strata_dims` or
as nested discrete domains with the `stratum` axis role. GammaBoard nests them this way
around a graph axis. The adapter preserves those public axes and passes a flat
domain with sampled singleton-free stratum axes to the orchestrator, so that
[every nesting of one layout](../../tests/test_nested_strata.py) trains identically.
All branches must declare the same number of stratum axes; other domains are
refused. GammaBoard can supply requested and actual stratum labels;
the feedback mask removes mismatched samples from the training target.

The built-in orchestrator uses the masked values; it does not duplicate models
or allocate stratum-specific budgets. A future orchestrator with separate child
models must retain draw provenance, route feedback, and checkpoint all pending
routing state. See [extension guidance](extending.md#orchestrators-and-strata).

With `loss.stratified=true`, the loss evaluates each requested stratum separately
and combines the objectives as `sum_s w_s * L_s` with
`w_s = n_s * a_s / sum_t n_t * a_t`, summed over the strata of the window.
`stratum_weights` selects the multiplier `a_s`: `uniform` uses one, `mass` uses
the running mean of absolute importance-weighted values within the stratum, and
`variance` uses their running sample variance. Thus `uniform` retains the batch
fractions `n_s / N`; it does not assign equal total weight to strata with different
sample counts. These multipliers always use accumulated statistics, independently of
`normalize_across_training_steps`, which selects the target normalization inside
each objective. Only their ratios matter for the objective, so the weights sum to
one: the loss and Adam's steps do not depend on the integrand's units (squared for
`variance`), and one large outlier does not overflow Adam's squared gradients. The
bases are divided by the largest one before `variance` squares them, so neither
underflows or overflows before the ratio is taken. If all multipliers vanish, for
example `variance` with constant values in every stratum, the loss is zero without
gradient. See [the configuration reference](../configuration/orchestrators.md#losses).

### Three-dimensional Sine comparison

These runs predate the normalization of the stratum weights to unit sum. At this
integrand's scale of order one, Adam's steps were not limited by its `eps`, but
the `mass` and `variance` losses had a different scale at each step; the table
was not measured again with the normalized weights.

The [comparison harness](../../tests/test_stratified_loss_smoke.py) was run with
the existing `SineIntegrand(continuous_dims=3, omega=1, offset=0.2)`, whose integral
is `0.2`. Each proposal includes a two-valued requested-sign axis; feedback masks
sign mismatches. The disabled-loss baseline retains this same proposal and mask.

The continuous flow uses 4-layer, 512-unit MLPs and 6-bin rational quadratic
splines, for 2,171,524 total proposal parameters. The discrete network retains
the smoke test's one-layer, 16-feature Transformer and 2-layer, 16-unit output MLP.
Every run trains for 256 Adam steps of 4,096 samples at learning rate `0.001`,
without a scheduler, then evaluates 262,144 independent inference draws. Execution
is eager, float64, on NVIDIA A30 GPUs with Python 3.13.15 / PyTorch 2.15.0+cu132.
Seeds 42–46 are paired across strategies and normalization settings. This measures
the local public sampler API, without GammaBoard IPC or Slurm overhead.

Ratios below are means of the five ratios to the disabled-loss baseline with
the same seed and normalization setting. Lower is better. "Joint" is the sample
variance of `W = masked_f / q(s,x)`. "Separate strata" is the equivalent
per-sample variance `N * sum_s pi_s^2 * Var(W | s) / N_s` of the estimate
`sum_s pi_s * mean(W | s)`, using the proposal's exact sign masses `pi_s` and
the observed counts `N_s`. Both estimates use the same inference draws; this
does not enforce fixed per-stratum generation budgets.

| Loss / `stratum_weights` | Joint, normalization off | Separate strata, off | Joint, normalization on | Separate strata, on |
| --- | ---: | ---: | ---: | ---: |
| Disabled | 1.000 | 1.000 | 1.000 | 1.000 |
| `uniform` | 1.340 | 1.146 | 1.370 | 0.973 |
| `mass` | 1.189 | 1.026 | 0.991 | 0.920 |
| `variance` | 1.380 | 1.292 | 1.017 | 0.828 |

No enabled strategy improves the joint estimator consistently across seeds.
With cumulative normalization, `variance` improves the separate-strata estimate
in four of five seeds, but its variance ratios range from `0.280` to `1.369`
(mean `0.828`, sample SD `0.400`). `mass` is more stable for the joint estimate
(mean ratio `0.991`, SD `0.023`). Without cumulative normalization, `variance`
can assign 95% of samples to the positive sign, and its worst joint variance
ratio is `1.929`. `uniform` keeps that allocation close to one half, rather than
the baseline's approximately 77% positive allocation.

All 40 runs have finite losses and densities. Their joint integral estimates
range from `0.199234` to `0.201675`, each within 2.4 estimated standard errors of
the target. The experiment supports retaining disabled stratified loss for this
joint estimator; the separate-strata result motivates a larger study of
`variance` with cumulative normalization, rather than a general performance claim.

The [raw results](../../benchmarks/results/sine_stratified_loss_3d_4x512_a30_2026-11-26.json)
include settings, source hashes, loss histories, seed-level measurements and
reproduction arguments; the [CSV summary](../../benchmarks/results/sine_stratified_loss_3d_4x512_a30_2026-11-26.csv)
includes the spread across seeds. Reproduce either normalization setting with:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python tests/test_stratified_loss_smoke.py \
  --seeds 42 43 44 45 46 --steps 256 --window 4096 --evaluation-samples 262144 \
  --flow-layers 4 --flow-units 512 --device cuda:0 --max-batch-size 8192 \
  --generation-batch-size 4096 --stratum-weights all --output /tmp/sine-study.json
# Add --normalize-across-training-steps for cumulative normalization.
```

## Local execution

`SamplerAggregator` serializes sampler operations and evaluates independent chunks
concurrently. It restores training order before calling the adapter with raw
projected values. It retains weighted values separately for integration statistics.
Inference chunks can update the accumulator in completion order.

Relevant checks are in [sampler tests](../../tests/test_gammaboard_sampler.py),
[flow tests](../../tests/test_flow_modules.py),
[mapped feedback tests](../../tests/test_mapped_sampler.py), and
[ordered local aggregation tests](../../tests/test_sampler_aggregator.py).
