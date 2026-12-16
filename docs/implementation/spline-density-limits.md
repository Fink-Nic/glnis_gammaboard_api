# Spline density limits

This page records which densities the rational-quadratic spline (`rqs`, and
`legacy rqs`, which shares its parameterization) can represent inside a coupling
flow, and which effects keep training below that ceiling. Values marked as
measured were evaluated with [`RQS`](../../src/glnis/core/nn/flow/spline_transform.py)
in float64. The section on training limits is analysis; it has not been measured
in this project.

## Parameterization

The forward spline (`inverse=False`) maps a data coordinate to a latent
coordinate and is used for density evaluation; generation applies the inverse
([`continuous_flow.py`](../../src/glnis/core/nn/flow/continuous_flow.py)). The
latent distribution is uniform on the unit cube, so every layer multiplies the
density of a transformed coordinate by its forward slope `T'(x)`.

For each transformed coordinate, the coupling subnet outputs `3K + 1` raw values,
where `K` is `bins`: `K` width logits, `K` height logits and `K + 1` knot-slope
values `u`, including both endpoints. With `w_min`, `h_min` and `m` for
`min_bin_width`, `min_bin_height` and `min_bin_derivative`:

```text
w_k = w_min + (1 - K w_min) softmax_k(width logits)    data-axis bin widths
h_k = h_min + (1 - K h_min) softmax_k(height logits)   latent-axis heights = bin probability mass
d_j = (m + softplus(u_j)) / (m + ln 2)                 knot slopes; d_j = 1 at u_j = 0
s_k = h_k / w_k                                        bin-average density
```

The `mlp` subnet zero-initializes its output layer, so a new layer has uniform
bins and unit knot slopes: it starts as the identity.

## One layer

| Limit for one layer and one coordinate | Set by | Formula | Defaults | GammaLoop templates |
| --- | --- | --- | --- | --- |
| Largest bin-average density | `min_bin_width` | `(1 - (K-1) h_min) / w_min` | 991 | 3318 |
| Largest density inside a bin | `min_bin_width` | `2 s`, with small knot slopes | 1980 | 6635 |
| Smallest probability mass of a bin | `min_bin_height` | `h_min` | `1e-3` | `5e-4` |
| Smallest density at a knot | `min_bin_derivative` | `m / (m + ln 2)` | `1.44e-3` | `1.44e-4` |
| Largest density at a knot | none | about `1.44 u` for large `u` | unbounded | unbounded |

The defaults are `K = 10` with `1e-3` for all three minima. The GammaLoop
templates, for example
[gammaloop_train_sample.toml](../../examples/templates/runs/gammaboard_nis/gammaloop_train_sample.toml),
use `K = 10`, `w_min = 3e-4`, `h_min = 5e-4` and `m = 1e-4`. All finite values
in the table were measured.

- **Bin width sets the peak height.** One bin at the minimum width that holds
  nearly all of the mass reaches `s ≈ 1 / w_min`. The softmax makes this cheap:
  a logit gap of about 10 suffices. With small knot slopes, the density inside
  that bin peaks at `2 s` in its middle.
- **Bin height bounds mass, not density.** Every bin keeps at least `h_min` of
  the probability, so a peak bin holds at most `1 - (K-1) h_min`. The density at
  a point can still fall far below `h_min`: with equal knot slopes `d`, the
  midpoint density is `2 s² / (s + d)`. For `s = 5e-4` and `d = 1` this measured
  `5.0e-7`.
- **The derivative minimum only bounds knot densities from below.** It does not
  limit peaks.
- **Knot spikes are unbounded but expensive to learn.** A knot slope `D` gives
  `q ≈ D / (1 + D |r| / h)²` at distance `r` from the knot, inside an adjacent
  bin of mass `h`. The core is `h / D` wide and the tails fall like `r⁻²`, as for
  a Breit-Wigner. This matched to three digits for `u = 100` and `u = 1000`.
  Softplus is linear for large inputs, so knot densities of `1e2`, `1e3` and
  `1e4` require `u` of about 69, 693 and 6930 from the subnet's last linear
  layer. Small slopes need only moderately negative `u`, and narrow bins reach
  high densities with logits of order 10.
- **More bins add shape, not height.** `K` is the number of bins per conditional
  slice and layer. An isolated peak uses two or three knots. A power-law profile
  needs roughly one or two knots per decade, and one layer resolves scales only
  down to `w_min`, about 3.5 decades for `w_min = 3e-4`. The configuration must
  satisfy `K w_min < 1` and `K h_min < 1`. Each transformed coordinate costs
  `3K + 1` subnet outputs.
- **The density has a maximum.** For fixed parameters, every layer has a finite
  maximum slope, so the flow density is bounded. If `∫ f² dx` diverges, the
  importance-sampling variance is infinite for every parameter value. Near a
  set of codimension `k`, `f ~ r^(-a)` diverges in this sense when `a ≥ k / 2`.

## Stacked layers

Peak densities multiply across layers. A layer that concentrates density on a
narrow interval stretches that interval over its latent bin height. The next
layer acting on the same coordinate sees the feature widened and can
concentrate it again at full resolution. Bins of different layers do not need
to be aligned at the fine scale. With the template minima, two stacked layers
measured `6070 × 6635 = 4.0e7` at one point. `L` layers reach about
`(2 / w_min)^L`.

The coupling masks decide how many layers transform a coordinate. With
`permutations = "log"`, a flow over `d` continuous dimensions has
`2 ceil(log2 d)` blocks, and each coordinate is transformed `ceil(log2 d)`
times: three for `d ≤ 8` and four for `9 ≤ d ≤ 16`. `blocks` is ignored in this
mode. With `exchange` or `random`, each coordinate is transformed in about half
of the `blocks`. With the template minima, an isolated peak aligned with a
coordinate axis can therefore reach about `3e11` with three transforms or
`2e15` with four.

## What limits training

The following effects keep training below the representable ceiling. They are
analysis, not measurements.

1. **Mass share.** A layer concentrates a region by the region's share of the
   slice's mass divided by its width. Full concentration requires the feature to
   hold nearly all of the probability in that conditional slice. For a power law
   `f ~ r^(-a)`, the innermost `w_min` holds only `w_min^(1-a)` of the mass, so
   one layer concentrates by `w_min^(-a)`. At `w_min = 3e-4`, that is 7.6, 58 and
   439 for `a = 0.25`, `0.5` and `0.75`.
2. **Conditioner precision for features that move.** Multiplication requires
   every layer to place its narrow bin on the feature. When the feature's
   location in a coordinate is constant, the subnet output that places the bin
   is constant. For a curved feature `x_i = g(x_other)`, the first layer must
   represent `g` to about `w_min`. The next layer sees the remaining error
   magnified by the first layer's concentration, and so on. Together, the
   subnets must represent `g` to about the feature's width, for example `1e-8`
   for a concentration of `1e8`. Three effects bound that precision:
   - *Representation.* With the default ReLU subnet
     [activation](../configuration/modules.md#subnets), spline parameters are
     piecewise linear in the conditioning coordinates before the softmax and
     softplus.
     Approximating curvature `κ` to error `ε` with linear pieces requires pieces
     of size about `sqrt(8 ε / κ)` along the feature, about `3e-4` for
     `ε = 1e-8` and `κ = 1`.
   - *Gradient noise.* The per-sample gradients of the KL and reverse-KL losses
     remain nonzero at their optimum; only their mean vanishes. The per-sample
     gradients of the variance loss vanish only when `q ∝ f` holds exactly. With
     noise-dominated gradients, Adam, the default
     [optimizer](../configuration/orchestrators.md#optimizers), moves every parameter by a fixed fraction
     of the learning rate per step, regardless of the gradient's size. The
     parameters therefore keep moving at the learning-rate scale until the
     schedule decays it.
   - *Conditioning.* The loss curvature in the direction that moves a feature
     grows like the inverse square of the feature's width. Elsewhere it is of
     order one. Adam's per-parameter scaling does not remove this mismatch,
     because the feature's location depends on many weights at once.

   Adam-trained networks commonly level off at relative errors of about `1e-3`
   to `1e-4` in high-precision regression, for example in physics-informed
   networks. That would limit thin curved features to concentrations of
   roughly that order.
3. **Saturation and training signal.** A bin at `w ≈ w_min` and `h ≈ 1`
   saturates the softmax, so the other bins of that slice receive small
   gradients. Each refinement also needs training points inside the region that
   is already concentrated, and a window may contain only a few.

## Choosing settings

- Lower `min_bin_width` to raise the peak per layer. For example, `1e-6` in
  float64 gives about `2e6` per layer. This helps features aligned with
  coordinate axes; it does not address conditioner precision.
- `min_bin_height` limits how much mass a bin can lose. Lowering it does not
  raise peaks.
- `min_bin_derivative` only affects the lowest knot densities.
- Increase `bins` for several features per slice or for power-law profiles.
- For a thin curved feature, a coordinate mapping that turns the feature into a
  coordinate axis removes the precision requirement, because the subnet output
  that places the bin becomes constant.
- Without such a mapping, select a smooth subnet activation such as `silu`,
  `gelu` or `softplus`. The local `shell` integrand is a thin curved test feature
  whose required concentration grows like `1 / width`.

Proposed extensions, none of them implemented:

- A spline kind with exponential knot slopes clamped to `[m, 1 / m]`, which
  makes knot spikes as cheap to learn as narrow bins.
- An element-wise power-law layer that represents `q ~ x^(a-1)` at a boundary.
- An adaptive per-axis grid applied after the coupling blocks in the sampling
  direction.
