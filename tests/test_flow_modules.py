"""Probability identities must hold beyond zero-initialized networks."""
from itertools import product

import numpy as np
import pytest
import torch

from gammaboard_process import RectangularDomain
from glnis.core.nn.flow.discrete_flow import DiscreteTransformer
from glnis.core.nn.flow.continuous_flow import Flow
from glnis.core.nn.flow.subnet_constructor import MLP, MLP_fully_conditioned, StackedMLP
from glnis.core.nn.sampler_module import MixedFlow


@pytest.mark.parametrize("dimensions", [(2,), (2, 3), (2, 3, 2)])
@pytest.mark.parametrize("conditional_dims", [0, 2])
@pytest.mark.parametrize("subnet", ["mlp", "mlp fully conditioned"])
def test_transformer_generation_equals_probability_and_prefix_sums(dimensions, conditional_dims, subnet):
    torch.manual_seed(42)
    model = DiscreteTransformer(dims_in=dimensions, dims_c=conditional_dims, embedding_dim=8,
                               feedforward_dim=8, heads=2, layers=1,
                               subnet={"kind": subnet, "layers": 2, "units": 8})
    with torch.no_grad():
        for parameter in model.subnet.parameters():
            parameter.normal_(0, .2)
    condition = torch.randn(7, conditional_dims) if conditional_dims else None
    x, density = model.sample(n=7, c=condition, return_prob=True)
    torch.testing.assert_close(density, model.prob(x, c=condition), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(model.discrete_mass(x[:, :0], condition), torch.ones(7))
    with pytest.raises(ValueError, match="complete discrete"):
        model.prob(x[:, :-1], condition)
    if len(dimensions) > 1:
        # Marginalize a hole before an observed axis, after nonuniform updates.
        constraint = torch.tensor([[-1, 0]])
        candidates = torch.tensor(list(product(range(dimensions[0]), [0], *[range(d) for d in dimensions[2:]])))
        c = None if condition is None else condition[:1].expand(len(candidates), -1)
        expected = model.prob(candidates, c).sum()
        torch.testing.assert_close(model.discrete_mass(constraint, None if condition is None else condition[:1])[0], expected)
    model.prob(x, c=condition).log().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.x_embedding.parameters()) if len(dimensions) > 1 else True


@pytest.mark.parametrize("subnet", ["mlp", "mlp fully conditioned"])
@pytest.mark.parametrize("discrete_first", [True, False])
@pytest.mark.parametrize("activation", [{"kind": "relu"}, {"kind": "silu"}])
def test_mixed_flow_external_conditioning(sampler_settings, subnet, discrete_first, activation):
    settings = sampler_settings["module"]
    settings.pop("kind")
    settings["flow"]["subnet"].update(kind=subnet, activation=activation)
    settings["discrete"]["subnet"].update(kind=subnet, activation=activation)
    model = MixedFlow(domain=RectangularDomain((2, 3), 2), dims_c=2,
                      discrete_dims_first=discrete_first, **settings)
    condition = torch.randn(5, 2)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(.01 * torch.randn_like(parameter))
    x, q = model.sample(5, c=condition, return_prob=True)
    torch.testing.assert_close(q, model.prob(x, c=condition), rtol=1e-10, atol=1e-12)
    discrete, continuous = model.to_disc_cont(x)
    np.testing.assert_allclose(model.pdf(discrete, continuous, condition.numpy()), q.detach().numpy(), rtol=1e-10)


@pytest.mark.parametrize("dims", [0, 1, 3])
def test_continuous_flow_roundtrip_and_support(dims):
    flow = Flow(dims_in=dims, subnet={"layers": 2, "units": 8}, spline={"bins": 4})
    with torch.no_grad():
        for subnet in flow.subnets:
            subnet.layers[-1].weight.normal_(0, .05)
    x, q = flow.sample(11, return_prob=True)
    torch.testing.assert_close(q, flow.prob(x), rtol=1e-10, atol=1e-12)
    z, forward = flow.transform(x)
    reconstructed, reverse = flow.transform(z, inverse=True)
    torch.testing.assert_close(reconstructed, x)
    torch.testing.assert_close(forward, -reverse)
    assert flow.prob(torch.empty((0, dims))).shape == (0,)
    if dims:
        outside = torch.ones((1, dims)) * 2
        assert flow.prob(outside).item() == 0.
        assert torch.isfinite(flow.prob(torch.ones((1, dims)))).all()



@pytest.mark.parametrize("settings, module", [
    ({}, torch.nn.ReLU),
    ({"kind": "relu"}, torch.nn.ReLU),
    ({"kind": "leaky_relu", "negative_slope": .2}, torch.nn.LeakyReLU),
    ({"kind": "gelu", "approximate": "tanh"}, torch.nn.GELU),
    ({"kind": "silu"}, torch.nn.SiLU),
    ({"kind": "softplus", "beta": 2.}, torch.nn.Softplus),
    ({"kind": "tanh"}, torch.nn.Tanh),
])
def test_subnet_activation_is_selected_by_configuration(settings, module):
    config = {} if not settings else {"activation": settings}
    original = {key: dict(value) for key, value in config.items()}
    subnets = [MLP(3, 1, 4, layers=3, units=5, **config),
               MLP_fully_conditioned(3, 1, 4, layers=3, units=5, **config),
               StackedMLP(3, 1, 4, channels=2, layers=3, units=5, **config)]
    assert config == original
    activations = [m for subnet in subnets for m in subnet.modules() if isinstance(m, module)]
    assert len(activations) == 4  # two hidden layers in MLP, one shared module in each other subnet
    x = torch.linspace(-2, 2, 7)
    torch.testing.assert_close(activations[0](x), module(**{k: v for k, v in settings.items() if k != "kind"})(x))
    assert all(sum(p.numel() for p in a.parameters()) == 0 for a in activations)


@pytest.mark.parametrize("settings, error", [
    ({"kind": "missing"}, "Unknown kind"),
    ({"kind": "relu", "beta": 2.}, "activation"),
    ("silu", "configuration table"),
])
def test_invalid_subnet_activation_is_rejected(settings, error):
    with pytest.raises(ValueError, match=error):
        MLP(3, 1, 4, activation=settings)
