"""Boundary stability, analytic Jacobians, and configured RQS intervals."""
import math

import pytest
import torch
import torch.nn.functional as F

from glnis.core.nn.flow.spline_transform import (
    RQS,
    rational_quadratic_spline,
    unconstrained_rational_quadratic_spline,
)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("scale", [5., 50.])
def test_boundary_probes_remain_inside_with_finite_jacobians(dtype, inverse, scale):
    eps = torch.finfo(dtype).eps
    steps = (torch.arange(512) % 16).to(dtype).reshape(-1, 1)
    inputs = torch.cat((steps * eps / 2, 1 - steps * eps / 2))
    params = scale * torch.randn(1024, 1, 31, dtype=dtype,
                                 generator=torch.Generator().manual_seed(493))
    kwargs = dict(min_bin_width=3e-4, min_bin_height=5e-4, min_derivative=1e-4)
    output, jac = rational_quadratic_spline(
        inputs, params[..., :10], params[..., 10:20], params[..., 20:], inverse=inverse, **kwargs)
    assert torch.isfinite(output).all() and torch.isfinite(jac).all()
    assert ((output >= 0) & (output <= 1)).all()
    reconstructed, reverse_jac = rational_quadratic_spline(
        output, params[..., :10], params[..., 10:20], params[..., 20:], inverse=not inverse, **kwargs)
    assert torch.isfinite(reconstructed).all() and torch.isfinite(reverse_jac).all()
    torch.testing.assert_close(reconstructed, inputs, rtol=0, atol=8 * eps)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("bounds", [(-3., -1.), (-2., 0.), (2., 5.), (1e6, 1e6 + 1000)])
@pytest.mark.parametrize("inverse", [False, True])
def test_scaled_guard_preserves_tail_and_includes_internal_endpoint(dtype, bounds, inverse):
    lower, upper = bounds
    spline = RQS(1, bins=4, left=lower, right=upper, bottom=lower, top=upper)
    # The endpoint derivative is deliberately learned and different from one.
    params = torch.zeros(3, 1, 13, dtype=dtype)
    params[..., -1] = 2.
    configured_upper = torch.tensor(upper, dtype=dtype)
    predecessor = torch.nextafter(configured_upper, torch.tensor(lower, dtype=dtype))
    internal_upper = torch.tensor(upper - 4 * torch.finfo(dtype).eps * max(
        upper - lower, abs(lower), abs(upper)), dtype=dtype)
    assert internal_upper < predecessor < configured_upper
    inputs = torch.stack((configured_upper, predecessor, internal_upper)).reshape(-1, 1)
    output, jac = spline(inputs, params, inverse=inverse)
    torch.testing.assert_close(output, inputs, rtol=0, atol=0)
    # The identity strip must have unit Jacobian, whereas its inclusive inner
    # endpoint retains the non-unit spline Jacobian in both directions.
    torch.testing.assert_close(jac[:2], torch.zeros_like(jac[:2]), rtol=0, atol=0)
    derivative = (spline.cfg.min_bin_derivative + F.softplus(params[-1, 0, -1])) / (
        spline.cfg.min_bin_derivative + math.log(2))
    expected = derivative.log() * (-1 if inverse else 1)
    torch.testing.assert_close(jac[-1, 0], expected)


@pytest.mark.parametrize("inverse", [False, True])
def test_roundtrip_and_jacobian_for_different_input_and_output_intervals(inverse):
    generator = torch.Generator().manual_seed(481)
    widths = .7 * torch.randn(19, 2, 5, generator=generator)
    heights = .7 * torch.randn(19, 2, 5, generator=generator)
    derivatives = .7 * torch.randn(19, 2, 6, generator=generator)
    lower, upper = (4., 11.) if inverse else (-2., 3.)
    inputs = lower + (upper - lower) * torch.rand(19, 2, generator=generator)
    inputs[0], inputs[-1] = lower, upper
    inputs.requires_grad_()
    kwargs = dict(left=-2., right=3., bottom=4., top=11.)
    output, jac = rational_quadratic_spline(inputs, widths, heights, derivatives, inverse=inverse, **kwargs)
    reconstructed, reverse_jac = rational_quadratic_spline(
        output, widths, heights, derivatives, inverse=not inverse, **kwargs)
    torch.testing.assert_close(reconstructed, inputs, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(jac, -reverse_jac, rtol=1e-12, atol=1e-12)
    derivative = torch.autograd.grad(output.sum(), inputs)[0]
    torch.testing.assert_close(derivative.log(), jac, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("inverse", [False, True])
def test_endpoint_derivatives_remain_trainable(inverse):
    params = torch.zeros(2, 1, 13, requires_grad=True)
    with torch.no_grad():
        params[0, 0, 8] = -.7
        params[1, 0, -1] = 2.
    inputs = torch.tensor([[0.], [1.]])
    output, jac = rational_quadratic_spline(
        inputs, params[..., :4], params[..., 4:8], params[..., 8:], inverse=inverse)
    torch.testing.assert_close(output, inputs, rtol=0, atol=0)
    expected_derivatives = (1e-3 + F.softplus(torch.tensor([-.7, 2.]))) / (1e-3 + math.log(2))
    torch.testing.assert_close(jac[:, 0], expected_derivatives.log() * (-1 if inverse else 1))
    jac.sum().backward()
    assert torch.isfinite(params.grad).all()
    assert params.grad[0, 0, 8] != 0 and params.grad[1, 0, -1] != 0


@pytest.mark.parametrize("inverse", [False, True])
def test_coordinate_and_parameter_gradients(inverse):
    generator = torch.Generator().manual_seed(391)
    inputs = torch.tensor([[.24], [.71]], requires_grad=True)
    params = (.4 * torch.randn(2, 1, 13, generator=generator)).requires_grad_()

    def evaluate(xs, coefficients):
        return rational_quadratic_spline(
            xs, coefficients[..., :4], coefficients[..., 4:8], coefficients[..., 8:], inverse=inverse)

    assert torch.autograd.gradcheck(evaluate, (inputs, params))


@pytest.mark.parametrize("inverse", [False, True])
def test_custom_interval_leaves_outside_coordinates_unchanged(inverse):
    inputs = torch.tensor([[-5., -3.], [-3., 7.]], requires_grad=True)
    params = torch.randn(2, 2, 13, generator=torch.Generator().manual_seed(13), requires_grad=True)
    output, jac = unconstrained_rational_quadratic_spline(
        inputs, params[..., :4], params[..., 4:8], params[..., 8:],
        left=-4., right=-2., bottom=-4., top=-2., inverse=inverse)
    torch.testing.assert_close(output, inputs, rtol=0, atol=0)
    torch.testing.assert_close(jac, torch.zeros_like(jac), rtol=0, atol=0)
    (output.sum() + jac.sum()).backward()
    torch.testing.assert_close(inputs.grad, torch.ones_like(inputs))
    torch.testing.assert_close(params.grad, torch.zeros_like(params))
