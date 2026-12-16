# Sampling and feedback contract

Sources: [GammaBoardSampler](../../src/gammaboard_sampler.py),
[RectangularOrchestrator](../../src/glnis/core/nn/orchestrator.py), and
[training strategies, windows and status](../../src/glnis/core/nn/training.py).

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
2. Generated internal samples, their strata, and the densities they were drawn
   from are appended to the training strategy's window.
3. When a full window has been generated but its feedback is incomplete,
   generation returns `GenerationStatus.WAITING`.
4. `feedback(Feedback(...))` supplies raw values in generation order. Feedback
   cannot exceed the number of generated but unconsumed training samples.
5. A complete window adds its estimates `f / g` to the running statistics and
   then triggers the training strategy's optimizer steps. The status records
   their mean loss and increments the step; the window closes.
6. After `training_steps`, generation reports `FINISHED` until the final snapshot
   succeeds, or the local runner explicitly enters inference without persistence.
   Subsequent draws have `training_remaining=None`; extra feedback is ignored.

The orchestrator's JSON `training_status` holds only progress and statistics:
step, loss history, evaluated-sample count, running stratified results and the
inference flag. The window in flight (samples, sampling densities, raw values,
strata and generation/feedback counts) belongs to the training strategy and is
saved with its binary state. The adapter exposes it as `training_window`, which
is `None` at a step boundary; the local runner starts training only there.

The GammaBoard process contract supplies complete draws. Windows also support
fragmented draws and persist their unfinished contents for recovery. Every draw
is copied into tensors owned by the window, including full windows, so later
CUDA-graph invocations cannot overwrite retained outputs. Training
generation uses `no_grad`; completed training switches the proposal to `eval`
and generates under `inference_mode`. See [execution options](../configuration/orchestrators.md#execution-and-compilation).
The local runner handles this handoff automatically. Persistent workers prepare
and acknowledge their final checkpoint; see [the checkpoint lifecycle](checkpoints-and-stages.md).
Inference is then available until the caller's external budget is exhausted.

All-zero windows advance without changing the proposal or stepping the scheduler.
Nonfinite losses/gradients skip optimization. Such skips still complete a window
and are visible in loss history.

## Raw feedback and correction ownership

`Feedback.unmasked_values` contains raw evaluator values. `Feedback.values`
applies the requested/actual stratum mask when assignments are present. The
adapter creates corrected feedback without mutating the caller's array or
losing its assignments.

If the internal density a point was drawn from is `g`, the mapping Jacobian is
`J`, and the separate integration correction is `r`, then:

```text
returned batch weight       = J * r / g
value supplied to the loss  = raw masked evaluator value * J * r
```

For on-policy training and inference, `g` is the proposal probability `q`;
[buffered training](#buffered-training) can draw from a mixture instead. The loss
already accounts for `g`. Multiplying feedback by the batch's full
importance weight would apply the proposal correction twice. Pending `J * r`
values follow feedback order and are stored as `pending_mapping_weights` in
snapshot metadata. See [mapping semantics](mappings.md).

## Strata

Rectangular domains may declare leading stratum axes. The adapter preserves
those public axes and passes a domain with sampled singleton-free stratum axes
to the orchestrator. GammaBoard can supply requested and actual stratum labels;
the feedback mask removes mismatched samples from the training target.

The built-in orchestrator uses the masked values; it does not duplicate models
or allocate stratum-specific budgets. A future orchestrator with separate child
models must retain draw provenance, route feedback, and checkpoint all pending
routing state. See [extension guidance](extending.md#orchestrators-and-strata).

With `loss.stratified=true`, the loss evaluates each requested stratum separately
and combines the objectives as `sum_s (n_s / N) * a_s * L_s`. `stratum_weights`
selects the multiplier `a_s`: `uniform` uses one, `mass` uses the running mean
of absolute importance-weighted values within the stratum, and `variance` uses
their running sample variance. Thus `uniform` retains the batch fractions; it
does not assign equal total weight to strata with different sample counts.
These multipliers always use accumulated statistics, independently of
`normalize_across_training_steps`, which selects the target normalization inside
each objective. See [the configuration reference](../configuration/orchestrators.md#losses).

### Three-dimensional Sine comparison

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

## Buffered training

With `training={kind="buffered"}`, every training window of
`N = training_batch_size` rows evaluates `E = N - R` points and adds `R`
replayed points. `P` of the `E` evaluated points are drawn around `A`
high-priority stored points (anchors) with a kernel `k`, and the remaining
`F = E - P` from the proposal. The window assigns these roles to randomly
permuted slots, so each point, including those of fragmented draws, is
marginally drawn from the same mixture. Every evaluated point receives the
balance-heuristic density

```text
g(x) = (F * q(x) + P * (1/A) * sum_a k(x | anchor_a)) / E
```

where the kernel term vanishes unless the discrete coordinates equal the
anchor's. The returned batch weight and the training statistics use `g`, so the
integration estimate stays unbiased while the proposal is mixed with
perturbations. A stored point keeps the value and density `g` of its original
evaluation. Each generation chunk draws its full size from the proposal and
replaces the perturbed slots, so compiled sampling sees the same sizes as in
on-policy training; every optimizer step scores exactly `N` rows.

Once its feedback is complete, the window stores its `E` evaluated points with
priority `|f| / q`, using the proposal density `q` at generation, and then
selects replays. The buffer therefore already contains the window's own points:
the first window replays only those, and a point can appear in the same step
both as an evaluated row and as a replay. The window's first optimizer step
trains on its `E` evaluated rows with estimator weight one, together with the
`R` replayed rows. Each of the `replay.steps` extra steps trains on `N`
replayed rows. Prioritized selection uses

```text
P(i) = (1 - epsilon) * softmax_i(alpha * log(|f_i| / q_i)) + epsilon / M
c_i  = 1 / (M * P(i))
```

over the `M` valid stored points, where `q_i` is the proposal density at the
point's generation or latest training step. Losses average with weights `c`, as
`sum(c * l) / sum(c)` within each stratum; stratified losses weight stratum `s`
by `sum_s(c) / sum(c)` instead of `n_s / N`. Replays are selected with
replacement; an integer weight `c` gives the same objective as `c` duplicated rows.
`selection="top"` uses unit weights and is biased towards high priorities.

The run's statistics (`result`, which supplies loss normalizations and stratum
multipliers) are updated once per evaluated point with `f / g`. Replays are
never counted again, so the statistics and the local integration record agree.
The recorded window loss is the mean over its completed optimizer steps, and
the trained-sample count advances by the `E` evaluated points. See
[the configuration reference](../configuration/orchestrators.md#training-strategies).

## Local execution

`SamplerAggregator` serializes sampler operations and evaluates independent chunks
concurrently. It restores training order before calling the adapter with raw
projected values. It retains weighted values separately for integration statistics.
Inference chunks can update the accumulator in completion order.

Relevant checks are in [sampler tests](../../tests/test_gammaboard_sampler.py),
[flow tests](../../tests/test_flow_modules.py),
[mapped feedback tests](../../tests/test_mapped_sampler.py), and
[ordered local aggregation tests](../../tests/test_sampler_aggregator.py).
