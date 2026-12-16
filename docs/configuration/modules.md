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

With `discrete_dims_first=false`, continuous samples condition the discrete
proposal. Exact discrete marginal masses are then unavailable when continuous
dimensions are present. Purely continuous and purely discrete domains are supported.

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
| `mlp` | `layers=3`, `units=128`, `activation={kind="relu"}` | Fully connected network; regular and conditional features are combined at the input |
| `mlp fully conditioned` | `layers=3`, `units=128`, `activation={kind="relu"}` | Appends the original condition to each hidden layer |
| `stacked mlp` | required `channels`, `layers=3`, `units=128`, `activation={kind="relu"}` | Independent channel networks; requires compatible caller-side batching/channel routing |

`activation` selects the hidden-layer activation of every subnet kind. The
output layer stays linear.

| Activation `kind` | Options | Function |
| --- | --- | --- |
| `relu` | none | `max(x, 0)` (default) |
| `leaky_relu` | `negative_slope=0.01` | `max(x, 0) + negative_slope * min(x, 0)` |
| `gelu` | `approximate="none"` or `"tanh"` | `x Φ(x)`, optionally with the tanh approximation |
| `silu` | none | `x sigmoid(x)` |
| `softplus` | `beta=1.0`, `threshold=20.0` | `log(1 + exp(beta x)) / beta`, linear above `threshold` |
| `tanh` | none | `tanh(x)` |

Activations have no parameters. They are part of the module architecture, so a
fresh stage cannot change them. With ReLU, spline parameters are piecewise
linear in the conditioning coordinates; [spline density limits](../implementation/spline-density-limits.md)
explains why smooth activations matter for thin curved features.

The transform supplies `features_in`, `features_c`, and `features_out`.
Conditioning features occupy the final input axis positions. The regular MLP
uses `features_in + features_c` as its input width. The callable layer
constructor is a Python extension point, not a TOML value.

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
| `min_bin_derivative` | `0.001` | Knot-slope floor: every knot slope is at least `m / (m + ln 2)` for this value `m` |

Choose positive bin sizes with `bins * min_bin_width < 1` and
`bins * min_bin_height < 1`. [Spline density limits](../implementation/spline-density-limits.md)
describes how these settings bound the flow density. Bounds and spline settings must remain compatible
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
