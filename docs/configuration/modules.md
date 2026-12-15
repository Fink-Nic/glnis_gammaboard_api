# Proposal modules

These paths assume local TOML nesting. Direct sampler construction uses the
contents of `sampler.module` as its `module` argument. Dimensions and external
conditioning widths are supplied by the caller/domain, not repeated in these tables.

## Mixed flow

Source: [MixedFlowConfig](../../src/glnis/core/nn/sampler_module.py).

| Option under `sampler.module` | Type | Default | Meaning |
| --- | --- | --- | --- |
| `kind` | string | `mixed flow` | Registered rectangular sampler module |
| `discrete_dims_first` | boolean | `true` | Factorize as discrete proposal followed by a conditionally continuous proposal |
| `flow` | table | `{}` | Continuous flow |
| `discrete` | table | `{}` | Discrete flow, omitted internally if no discrete axes are sampled |
| `uniform_fraction` | float in `[0, 1)` | `0.0` | Weight `e` of a uniform component in the proposal; `0` disables it |

With `discrete_dims_first=false`, continuous samples condition the discrete
proposal. Exact discrete marginal masses are then unavailable when continuous
dimensions are present. Purely continuous and purely discrete domains are supported.

A positive `uniform_fraction` makes the proposal the defensive mixture
`(1 - e) q + e u` in internal coordinates, where `q` is the flow and `u` is uniform
on the unit continuous cube and on every internal discrete axis, including hidden
mapping-channel axes. Generation draws each point from `u` with
probability `e`. Generated probabilities, `prob`, `pdf` and `discrete_mass` all
return the mixture for every point, whichever component drew it, and training
gradients reach the flow through `(1 - e) q`. Inside the internal rectangle the
density is at least `e / prod(discrete cardinalities)` for any condition, so each
internal weight `1 / q_mix` is at most `prod(discrete cardinalities) / e`. Points
outside the rectangle get no uniform contribution, and NaN or infinite flow
densities are returned unchanged. Mapping Jacobians, integration and partition
weights, and evaluator values still multiply public weights, so the bound applies
to public weights only where those factors are bounded.

The value must be finite and in `[0, 1)`. Negative values do not define a density,
and `1` would leave no trainable flow in the proposal. Booleans and NaN are refused.
The default `0` keeps the flow's results and random-number use unchanged. A
positive value draws additional uniform candidates and evaluates the flow
density at them for every generated row, adding roughly one density pass to
generation. The branch selection uses a double-precision uniform draw even for
a float32 flow. Restore and stage handoff preserve the fraction. For a
proposal-only `load_path`, the configured value must match the value stored in
the binary. A binary saved before this option was introduced has fraction zero.

## Continuous flow

Source: [FlowConfig](../../src/glnis/core/nn/flow/continuous_flow.py).

| Option under `sampler.module.flow` | Type | Default | Meaning / constraint |
| --- | --- | --- | --- |
| `kind` | string | `coupling` | Coupling-block flow |
| `permutations` | `log`, `random`, or `exchange` | `log` | Strategy for selecting conditioning coordinates |
| `condition_masks` | boolean matrix or Python `None` | `None` | Explicit `(blocks, continuous_dims)` masks; true coordinates condition transformed false coordinates |
| `blocks` | integer or Python `None` | `None` | Required when `permutations` is `random` or `exchange` |
| `spline` | table | `{}` | Coupling transformation |
| `subnet` | table | `{}` | Coupling network |

Explicit masks override mask generation. One-dimensional flows use a dummy
regular input for their subnets; zero-dimensional continuous flows are identities.
The latent distribution is uniform on the unit cube. The retired
`uniform_latent` Gaussian-latent option is not part of this configuration.

## Discrete flow

Source: [TransformerConfig](../../src/glnis/core/nn/flow/discrete_flow.py).

| Option under `sampler.module.discrete` | Type | Default | Meaning |
| --- | --- | --- | --- |
| `kind` | string | `transformer` | Autoregressive discrete transformer |
| `embedding_dim` | integer | `64` | Embedding width; must be compatible with `heads` |
| `feedforward_dim` | integer | `256` | Transformer feed-forward width |
| `heads` | integer | `8` | Attention heads |
| `layers` | integer | `3` | Transformer encoder layers |
| `subnet` | table | `{kind="mlp", layers=3, units=256}` | Output network |

The model's cardinality mask limits each discrete coordinate to its own allowed
values. External conditions are embedded into the transformer and appended as
conditioning features to the output subnet. Its sampling and probability paths
use the same autoregressive prefix convention.

`prob(x, c)` requires complete discrete vectors of shape
`(batch, num_discrete_dims)`. Prefixes and holes marked `-1` belong to
`discrete_mass`, which evaluates their exact masses eagerly. Full-point scoring,
prefix scoring, and sampling share the cardinality mask and log-probability
normalization. Mixed-flow `prob` likewise requires all packed internal coordinates.

## Subnets

The active source is [flow/subnet_constructor.py](../../src/glnis/core/nn/flow/subnet_constructor.py).
Both continuous and discrete subnet tables use this factory.

| `kind` | Options | Behavior |
| --- | --- | --- |
| `mlp` | `layers=3`, `units=128` | Fully connected network; regular and conditional features are combined at the input |
| `mlp fully conditioned` | `layers=3`, `units=128` | Appends the original condition to each hidden layer |
| `stacked mlp` | required `channels`, `layers=3`, `units=128` | Independent channel networks; requires compatible caller-side batching/channel routing |

The transform supplies `features_in`, `features_c`, and `features_out`.
Conditioning features occupy the final input axis positions. The regular MLP
uses `features_in + features_c` as its input width. Callable activation/layer
constructors are Python extension points, not TOML values.

Selecting `stacked mlp` does not create a stratum orchestrator or provide automatic
channel routing. Its caller must honor its supported channel/batch layout.

## Spline

Source: [RQSConfig](../../src/glnis/core/nn/flow/spline_transform.py).

| Option under `sampler.module.flow.spline` | Default | Meaning |
| --- | --- | --- |
| `kind` | `rqs` | Stabilized rational quadratic spline; `legacy rqs` selects the original arithmetic for numerical comparisons |
| `bins` | `10` | Number of bins |
| `left`, `right` | `0.0`, `1.0` | Forward-coordinate interval |
| `bottom`, `top` | `0.0`, `1.0` | Transformed-coordinate interval |
| `min_bin_width` | `0.001` | Minimum normalized bin width |
| `min_bin_height` | `0.001` | Minimum normalized bin height |
| `min_bin_derivative` | `0.001` | Derivative regularization parameter |

Choose positive bin sizes with `bins * min_bin_width < 1` and
`bins * min_bin_height < 1`. Bounds and spline settings must remain compatible
with the flow's unit-cube latent distribution. Shape-dependent checks occur at
model construction or evaluation; not every mathematical constraint is validated
by the configuration dataclass.

RQS evaluates its upper bounds slightly inward. For each interval `[a, b]`, the
effective upper bound is `b - 4 * eps * max(b - a, abs(a), abs(b))`, where `eps`
comes from the input tensor's dtype. The interval width handles negative and
zero upper bounds; the coordinate magnitudes keep the offset representable for
translated intervals. The lower bounds are unchanged. Internal endpoints remain
inclusive, and coordinates outside the effective input interval pass through
with unit Jacobian. This does not add a unit-cube validation or output clamp.

The forward and inverse formulas evaluate distances from both bin endpoints and
avoid cancellation in the quadratic inverse. Endpoint derivatives remain learned;
they are not fixed to one. The spline and its Jacobian are analytically unchanged
within the effective bounds. See the [boundary and gradient tests](../../tests/test_spline_transform.py).

`kind="legacy rqs"` retains the same configuration, inclusive internal endpoints,
learned derivatives, interval-scaled guard, and identity tails. Only the forward,
inverse, and Jacobian arithmetic changes. It is an experimental comparison
implementation; it retains the original cancellation and boundary-overshoot
behavior. The former `right * (1 - eps)` / `top * (1 - eps)` guard is not restored.

See [extending components](../implementation/extending.md) for adding implementations.
