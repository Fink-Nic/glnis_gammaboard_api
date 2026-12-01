# type: ignore
import math
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F

from glnis.core.config import dataclass
from glnis.utils.types import BuildFromKind, Config

@dataclass
class SplineConfig(Config):
    left: float = 0.0
    right: float = 1.0
    bottom: float = 0.0
    top: float = 1.0
    bins: int = 10

class SplineTransform(BuildFromKind, ABC):
    KIND = "ABCSplineTransform"
    DEFAULT_KIND = "rqs"

    def __init__(
        self,
        dims_in: int,
        **kwargs,
    ):
        """
        Args:
            dims_in: number of input dimensions. The input and output of the spline transform will have shape (n, dims_in).
        """
        self.dims_in = dims_in

    @abstractmethod
    def get_cond_dims(self) -> int:
        pass

    @abstractmethod
    def __call__(
        self,
        x: torch.Tensor,
        c: torch.Tensor | None = None,
        inverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Applies the spline transformation to the input data.

        Args:
            x: input tensor, shape (n, dims)
            c: conditional tensor, shape (n, cond_dims)
            inverse: if True, applies the inverse transformation
        Returns:
            tuple containing the transformed tensor with shape (n, dims) and the log-Jacobian determinants of the transformation with shape (n, )
        """
        pass

    
@dataclass
class RQSConfig(SplineConfig):
    min_bin_width: float = 1e-3
    min_bin_height: float = 1e-3
    min_bin_derivative: float = 1e-3


class RQS(SplineTransform):
    KIND = "rqs"
    DEFAULT_KIND = "rqs"

    def __init__(
        self,
        dims_in: int,
        **kwargs,
    ):
        super().__init__(dims_in)
        self.cfg = RQSConfig.from_kwargs(**kwargs)

    def get_cond_dims(self) -> int:
        return self.dims_in * (3 * self.cfg.bins + 1)

    @property
    def _spline(self):
        return rational_quadratic_spline

    def __call__(
        self,
        x: torch.Tensor,
        c: torch.Tensor | None = None,
        inverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if c is None:
            raise ValueError("Conditional tensor c must be provided for RQS transform")
        # Implementation for forward pass
        unnormalized_widths = c[:, :, : self.cfg.bins]
        unnormalized_heights = c[:, :,  self.cfg.bins : 2 * self.cfg.bins]
        unnormalized_derivatives = c[:, :,  2 * self.cfg.bins :]
        # Previously right/top were multiplied by (1 - eps). That moved a
        # negative upper bound outward and did nothing when it was zero.
        # Reserve four eps of the interval/coordinate scale instead; including
        # the endpoint magnitudes keeps the offset representable after a large
        # translation. This changes the spline bounds, not out-of-range inputs.
        margin = 4 * torch.finfo(x.dtype).eps
        right = self.cfg.right - margin * max(
            self.cfg.right - self.cfg.left, abs(self.cfg.left), abs(self.cfg.right))
        top = self.cfg.top - margin * max(
            self.cfg.top - self.cfg.bottom, abs(self.cfg.bottom), abs(self.cfg.top))
        return unconstrained_rational_quadratic_spline(
            inputs=x,
            unnormalized_widths=unnormalized_widths,
            unnormalized_heights=unnormalized_heights,
            unnormalized_derivatives=unnormalized_derivatives,
            inverse=inverse,
            left=self.cfg.left,
            right=right,
            bottom=self.cfg.bottom,
            top=top,
            min_bin_width=self.cfg.min_bin_width,
            min_bin_height=self.cfg.min_bin_height,
            min_derivative=self.cfg.min_bin_derivative,
            _spline=self._spline,
        )



def unconstrained_rational_quadratic_spline(
    inputs: torch.Tensor,
    unnormalized_widths: torch.Tensor,
    unnormalized_heights: torch.Tensor,
    unnormalized_derivatives: torch.Tensor,
    inverse: bool = False,
    left: float = 0.0,
    right: float = 1.0,
    bottom: float = 0.0,
    top: float = 1.0,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
    min_derivative: float = 1e-3,
    _spline=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Unconstrained rational quadratic spline transformations as introduced in 1906.04032.
    Points outside the bounds are mapped onto themselves.

    Args:
        inputs: input tensor, shape (..., )
        unnormalized_widths: unnormalized spline bin widths, shape (..., n_bins)
        unnormalized_heights: unnormalized spline bin heights, shape (..., n_bins)
        unnormalized_derivatives: unnormalized derivatives at spline bin edges,
            shape (..., n_bins + 1)
        inverse: if True, perform inverse transformation
        left: lower bound of inputs
        right: upper bound of inputs
        bottom: lower bound of outputs
        top: upper bound of outputs
        min_bin_width: minimal bin width
        min_bin_height: minimal bin height
        min_derivative: minimal derivative at bin edges
    Returns:
        tuple containing the output tensor and the log-Jacobian determinants
        of the transformation, both with shape (..., )
    """
    # Keep the internal endpoint inclusive: a spline result rounded to that
    # endpoint must still use the spline Jacobian on the reverse pass.
    if not inverse:
        inside_interval_mask = torch.all((inputs >= left) & (inputs <= right), dim=-1)
    else:
        inside_interval_mask = torch.all((inputs >= bottom) & (inputs <= top), dim=-1)

    # Retain the batch shape instead of selecting a data-dependent number of
    # rows. Evaluate inactive rows at an interior point so invalid/outside inputs
    # cannot introduce NaNs into gradients through the unused branch of where.
    inside = inside_interval_mask[..., None]
    midpoint = (bottom + top) / 2 if inverse else (left + right) / 2
    safe_inputs = torch.where(inside, inputs, midpoint)
    # Arithmetic is selected by the registered RQS implementation; bounds and
    # inactive-row handling stay shared so kind changes compare the same map.
    spline = rational_quadratic_spline if _spline is None else _spline
    outputs, logabsdet = spline(
        inputs=safe_inputs,
        unnormalized_widths=unnormalized_widths,
        unnormalized_heights=unnormalized_heights,
        unnormalized_derivatives=unnormalized_derivatives,
        inverse=inverse,
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        min_bin_width=min_bin_width,
        min_bin_height=min_bin_height,
        min_derivative=min_derivative,
    )

    return torch.where(inside, outputs, inputs), torch.where(inside, logabsdet, 0.0)


def rational_quadratic_spline(
    inputs: torch.Tensor,
    unnormalized_widths: torch.Tensor,
    unnormalized_heights: torch.Tensor,
    unnormalized_derivatives: torch.Tensor,
    inverse: bool = False,
    left: float = 0.0,
    right: float = 1.0,
    bottom: float = 0.0,
    top: float = 1.0,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
    min_derivative: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Constrained rational quadratic spline transformations as introduced in 1906.04032.
    The input points have to be within the spline boundaries.

    Args:
        inputs: input tensor, shape (..., )
        unnormalized_widths: unnormalized spline bin widths, shape (..., n_bins)
        unnormalized_heights: unnormalized spline bin heights, shape (..., n_bins)
        unnormalized_derivatives: unnormalized derivatives at spline bin edges,
            shape (..., n_bins + 1)
        inverse: if True, perform inverse transformation
        left: lower bound of inputs
        right: upper bound of inputs
        bottom: lower bound of outputs
        top: upper bound of outputs
        min_bin_width: minimal bin width
        min_bin_height: minimal bin height
        min_derivative: minimal derivative at bin edges
    Returns:
        tuple containing the output tensor and the log-Jacobian determinants
        of the transformation, both with shape (..., )
    """
    num_bins = unnormalized_widths.shape[-1]

    widths = F.softmax(unnormalized_widths, dim=-1)
    widths = min_bin_width + (1 - min_bin_width * num_bins) * widths
    cumwidths = torch.cumsum(widths, dim=-1)
    cumwidths = F.pad(cumwidths, pad=(1, 0), mode="constant", value=0.0)
    cumwidths = (right - left) * cumwidths + left
    cumwidths[..., 0] = left
    cumwidths[..., -1] = right
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    derivatives = (min_derivative + F.softplus(unnormalized_derivatives)) / (
        min_derivative + math.log(2)
    )

    heights = F.softmax(unnormalized_heights, dim=-1)
    heights = min_bin_height + (1 - min_bin_height * num_bins) * heights
    cumheights = torch.cumsum(heights, dim=-1)
    cumheights = F.pad(cumheights, pad=(1, 0), mode="constant", value=0.0)
    cumheights = (top - bottom) * cumheights + bottom
    cumheights[..., 0] = bottom
    cumheights[..., -1] = top
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    if inverse:
        bin_idx = (torch.searchsorted(cumheights, inputs[..., None], right=True) - 1)# [..., None]
    else:
        bin_idx = (torch.searchsorted(cumwidths, inputs[..., None], right=True) - 1)# [..., None]
    bin_idx = bin_idx.clamp(0, num_bins - 1)

    input_cumwidths = cumwidths.gather(-1, bin_idx)[..., 0]
    input_upper_widths = cumwidths.gather(-1, bin_idx + 1)[..., 0]
    input_bin_widths = widths.gather(-1, bin_idx)[..., 0]

    input_cumheights = cumheights.gather(-1, bin_idx)[..., 0]
    input_upper_heights = cumheights.gather(-1, bin_idx + 1)[..., 0]
    delta = heights / widths
    input_delta = delta.gather(-1, bin_idx)[..., 0]

    input_derivatives = derivatives.gather(-1, bin_idx)[..., 0]
    input_derivatives_plus_one = derivatives[..., 1:].gather(-1, bin_idx)[..., 0]

    input_heights = heights.gather(-1, bin_idx)[..., 0]

    if inverse:
        # Previous inverse (q = inputs - input_cumheights, h = input_heights,
        # s = input_delta, d0/d1 = the two learned knot derivatives):
        # a = q * (d0 + d1 - 2*s) + h * (s - d0)
        # b = h*d0 - q * (d0 + d1 - 2*s)
        # c = -s*q
        # root = 2*c / (-b - sqrt(b*b - 4*a*c))
        # outputs = input_cumwidths + root * input_bin_widths
        # Those coefficient differences can lose the distance to the upper
        # knot. Solve the equivalent normalized quadratic from both ends,
        # retaining each small distance without subtracting it from one.
        t = (inputs - input_cumheights) / input_heights
        u = (input_upper_heights - inputs) / input_heights
        theta = _rqs_inverse_root(t, u, input_derivatives, input_derivatives_plus_one, input_delta)
        complement = _rqs_inverse_root(u, t, input_derivatives_plus_one, input_derivatives, input_delta)
        outputs = torch.where(
            theta <= complement,
            input_cumwidths + input_bin_widths * theta,
            input_upper_widths - input_bin_widths * complement,
        )
    else:
        theta = (inputs - input_cumwidths) / input_bin_widths
        # Previously complement = 1 - theta. Subtract the actual knots instead
        # so a small distance to the upper edge survives normalization.
        complement = (input_upper_widths - inputs) / input_bin_widths

    theta_one_minus_theta = theta * complement
    # Previous denominator:
    # s + (d0 + d1 - 2*s) * theta * (1 - theta)
    # Expand into positive terms to avoid cancellation; the analytical spline
    # and all learned derivatives, including its endpoints, stay the same.
    denominator = input_delta * (theta.square() + complement.square()) + (
        input_derivatives + input_derivatives_plus_one) * theta_one_minus_theta

    if not inverse:
        # Previously outputs = input_cumheights + numerator / denominator,
        # numerator = h * (s*theta**2 + d0*theta*(1-theta)). Evaluate the
        # complementary fraction as well and reconstruct from the nearer edge.
        lower_distance = (
            input_delta * theta.square() + input_derivatives * theta_one_minus_theta
        ) / denominator
        upper_distance = (
            input_delta * complement.square() + input_derivatives_plus_one * theta_one_minus_theta
        ) / denominator
        outputs = torch.where(
            lower_distance <= upper_distance,
            input_cumheights + input_heights * lower_distance,
            input_upper_heights - input_heights * upper_distance,
        )

    # Same analytical derivative as before, using the independently evaluated
    # complement instead of repeatedly subtracting theta/root from one.
    derivative_numerator = input_delta.square() * (
        input_derivatives_plus_one * theta.square()
        + 2 * input_delta * theta_one_minus_theta
        + input_derivatives * complement.square()
    )
    logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)
    return outputs, -logabsdet if inverse else logabsdet


def _rqs_inverse_root(t, u, d0, d1, secant):
    """Normalized distance from one bin edge, with u measured from the other."""
    residual = u * d0 - t * d1
    b = residual + 2 * secant * t
    # The old discriminant b*b - 4*a*c is algebraically this positive sum.
    sqrt_discriminant = (residual.square() + 4 * secant.square() * t * u).sqrt()
    positive = b >= 0
    # Previously a single rationalized root was used for both signs of b.
    # Select the non-cancelling formula; safe inactive denominators also keep
    # torch.where's unused branch from contaminating backward with NaNs.
    denominator_positive = torch.where(positive, b + sqrt_discriminant, 1.0)
    denominator_negative = torch.where(positive, 1.0, 2 * (secant - b))
    return torch.where(
        positive,
        2 * secant * t / denominator_positive,
        (sqrt_discriminant - b) / denominator_negative,
    )


def legacy_rational_quadratic_spline(
    inputs: torch.Tensor,
    unnormalized_widths: torch.Tensor,
    unnormalized_heights: torch.Tensor,
    unnormalized_derivatives: torch.Tensor,
    inverse: bool = False,
    left: float = 0.0,
    right: float = 1.0,
    bottom: float = 0.0,
    top: float = 1.0,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
    min_derivative: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Original RQS arithmetic retained for numerical comparisons.
    The input points have to be within the spline boundaries.

    Args:
        inputs: input tensor, shape (..., )
        unnormalized_widths: unnormalized spline bin widths, shape (..., n_bins)
        unnormalized_heights: unnormalized spline bin heights, shape (..., n_bins)
        unnormalized_derivatives: unnormalized derivatives at spline bin edges,
            shape (..., n_bins + 1)
        inverse: if True, perform inverse transformation
        left: lower bound of inputs
        right: upper bound of inputs
        bottom: lower bound of outputs
        top: upper bound of outputs
        min_bin_width: minimal bin width
        min_bin_height: minimal bin height
        min_derivative: minimal derivative at bin edges
    Returns:
        tuple containing the output tensor and the log-Jacobian determinants
        of the transformation, both with shape (..., )
    """
    num_bins = unnormalized_widths.shape[-1]

    widths = F.softmax(unnormalized_widths, dim=-1)
    widths = min_bin_width + (1 - min_bin_width * num_bins) * widths
    cumwidths = torch.cumsum(widths, dim=-1)
    cumwidths = F.pad(cumwidths, pad=(1, 0), mode="constant", value=0.0)
    cumwidths = (right - left) * cumwidths + left
    cumwidths[..., 0] = left
    cumwidths[..., -1] = right
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    derivatives = (min_derivative + F.softplus(unnormalized_derivatives)) / (
        min_derivative + math.log(2)
    )

    heights = F.softmax(unnormalized_heights, dim=-1)
    heights = min_bin_height + (1 - min_bin_height * num_bins) * heights
    cumheights = torch.cumsum(heights, dim=-1)
    cumheights = F.pad(cumheights, pad=(1, 0), mode="constant", value=0.0)
    cumheights = (top - bottom) * cumheights + bottom
    cumheights[..., 0] = bottom
    cumheights[..., -1] = top
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    if inverse:
        bin_idx = (torch.searchsorted(cumheights, inputs[..., None], right=True) - 1)# [..., None]
    else:
        bin_idx = (torch.searchsorted(cumwidths, inputs[..., None], right=True) - 1)# [..., None]
    bin_idx = bin_idx.clamp(0, num_bins - 1)

    input_cumwidths = cumwidths.gather(-1, bin_idx)[..., 0]
    input_bin_widths = widths.gather(-1, bin_idx)[..., 0]

    input_cumheights = cumheights.gather(-1, bin_idx)[..., 0]
    delta = heights / widths
    input_delta = delta.gather(-1, bin_idx)[..., 0]

    input_derivatives = derivatives.gather(-1, bin_idx)[..., 0]
    input_derivatives_plus_one = derivatives[..., 1:].gather(-1, bin_idx)[..., 0]

    input_heights = heights.gather(-1, bin_idx)[..., 0]

    if inverse:
        a = (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        ) + input_heights * (input_delta - input_derivatives)
        b = input_heights * input_derivatives - (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        )
        c = -input_delta * (inputs - input_cumheights)

        discriminant = b.pow(2) - 4 * a * c
        # assert (discriminant >= 0).all()

        root = (2 * c) / (-b - torch.sqrt(discriminant))
        outputs = root * input_bin_widths + input_cumwidths

        theta_one_minus_theta = root * (1 - root)
        denominator = input_delta + (
            (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
            * theta_one_minus_theta
        )
        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_plus_one * root.pow(2)
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - root).pow(2)
        )
        logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

        return outputs, -logabsdet
    else:
        theta = (inputs - input_cumwidths) / input_bin_widths
        theta_one_minus_theta = theta * (1 - theta)

        numerator = input_heights * (
            input_delta * theta.pow(2) + input_derivatives * theta_one_minus_theta
        )
        denominator = input_delta + (
            (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
            * theta_one_minus_theta
        )
        outputs = input_cumheights + numerator / denominator

        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_plus_one * theta.pow(2)
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - theta).pow(2)
        )
        logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

        return outputs, logabsdet


class LegacyRQS(RQS):
    """Original arithmetic, sharing current RQS bounds and identity-tail policy."""

    KIND = "legacy rqs"
    DEFAULT_KIND = "legacy rqs"
    _spline = staticmethod(legacy_rational_quadratic_spline)
