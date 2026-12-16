"""Defensive uniform mixture of the mixed-flow proposal in internal coordinates."""
from copy import deepcopy
from itertools import product
import json
import math

import numpy as np
import pytest
import torch
from torch._dynamo.utils import counters

from gammaboard_process import Feedback, RectangularDomain
from gammaboard_sampler import GammaBoardProcessSampler
from glnis.core.nn.orchestrator import RectangularOrchestrator
from glnis.core.nn.sampler_module import MixedFlow, MixedFlowConfig

FLOW = {"kind": "coupling", "spline": {"kind": "rqs", "bins": 4},
        "subnet": {"kind": "mlp", "layers": 2, "units": 8}}
DISCRETE = {"kind": "transformer", "embedding_dim": 8, "feedforward_dim": 8, "heads": 2, "layers": 1,
            "subnet": {"kind": "mlp", "layers": 2, "units": 8}}


def module_kwargs(**options):
    return {"kind": "mixed flow", "flow": deepcopy(FLOW), "discrete": deepcopy(DISCRETE), **options}


def make(cardinalities, continuous, dims_c=0, **options):
    kwargs = module_kwargs(**options)
    kwargs.pop("kind")
    return MixedFlow(domain=RectangularDomain(tuple(cardinalities), continuous), dims_c=dims_c, **kwargs)


def perturb(model, scale=.5):
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(scale * torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype))


def twin(model, uniform_fraction=0.0):
    """The same flow parameters with another uniform fraction; 0 gives the bare flow."""
    other = make(model.discrete_cardinalities, model.continuous_dims, model.dims_c,
                 discrete_dims_first=model.cfg.discrete_dims_first, uniform_fraction=uniform_fraction)
    other.load_state_dict(model.state_dict())
    return other.to(dtype=model.dummy.dtype)


def reference_sample(model, n, c):
    """The flow composition used before the uniform component existed."""
    options = {"return_prob": True, "device": model.dummy.device, "dtype": model.dummy.dtype}
    if model.discrete_flow is None:
        return model.continuous_flow.sample(n=n, c=c, **options)
    if model.cfg.discrete_dims_first:
        x_discrete, q_discrete = model.discrete_flow.sample(n=n, c=c, **options)
        condition = model._encode_discrete(x_discrete)
        condition = condition if c is None else torch.cat((c, condition), dim=1)
        x_continuous, q_continuous = model.continuous_flow.sample(c=condition, **options)
        return torch.cat((x_discrete.to(x_continuous.dtype), x_continuous), dim=1), q_discrete * q_continuous
    x_continuous, q_continuous = model.continuous_flow.sample(n=n, c=c, **options)
    condition = x_continuous if c is None else torch.cat((c, x_continuous), dim=1)
    x_discrete, q_discrete = model.discrete_flow.sample(c=condition, **options)
    return torch.cat((x_continuous, x_discrete.to(x_continuous.dtype)), dim=1), q_discrete * q_continuous


def reference_prob(model, x, c):
    if model.discrete_flow is None:
        return model.continuous_flow.prob(x, c=c)
    discrete, continuous = model._to_disc_cont_tensor(x)
    if model.cfg.discrete_dims_first:
        condition = model._encode_discrete(discrete)
        condition = condition if c is None else torch.cat((c, condition), dim=1)
        return model.discrete_flow.prob(discrete, c=c) * model.continuous_flow.prob(continuous, c=condition)
    condition = continuous if c is None else torch.cat((c, continuous), dim=1)
    return model.continuous_flow.prob(continuous, c=c) * model.discrete_flow.prob(discrete, c=condition)


def train(cardinalities, continuous, steps, uniform_fraction, **options):
    orchestrator = RectangularOrchestrator(
        domain=RectangularDomain(tuple(cardinalities), continuous), seed=3, use_gpu=False,
        training_steps=steps, training_batch_size=256, max_batch_size=128, learning_rate=.05,
        scheduler=None, module_kwargs=module_kwargs(uniform_fraction=uniform_fraction), **options)
    while orchestrator.training_status.step < steps:
        batch = orchestrator.generate(128)
        x, d = batch.xs_continuous[:, 0], batch.xs_discrete[:, -1]
        orchestrator.feedback(Feedback(np.exp(-((x - .2) / .05) ** 2) * (1 + 9 * (d == 2)) + 1e-3))
    return orchestrator


@pytest.mark.parametrize("value", [-.1, 1, 1.5, math.nan, math.inf, -math.inf, True, False, "0.1", None])
def test_invalid_uniform_fraction_is_refused(value):
    with pytest.raises(ValueError, match="uniform_fraction"):
        MixedFlowConfig(uniform_fraction=value)
    with pytest.raises(ValueError, match="uniform_fraction"):
        make((2,), 1, uniform_fraction=value)


@pytest.mark.parametrize("value", [0, 0.0, .25, np.float64(.5), 1 - 1e-12])
def test_valid_uniform_fraction_is_stored_as_float(value):
    stored = MixedFlowConfig(uniform_fraction=value).uniform_fraction
    assert type(stored) is float and stored == value
    assert MixedFlowConfig().uniform_fraction == 0.0


@pytest.mark.parametrize("saved,requested", [(0., .3), (.3, 0.), (None, .3)])
def test_loaded_proposal_cannot_misreport_defensive_fraction(tmp_path, saved, requested):
    domain = RectangularDomain((), 2)
    path = str(tmp_path / "source.pt")
    original = GammaBoardProcessSampler(
        domain=domain, save_path=path, module=module_kwargs(uniform_fraction=saved or 0.),
        orchestrator={"use_gpu": False})
    if saved is None:
        # Exercise a proposal saved before the option existed.
        del original.orchestrator.module.cfg.uniform_fraction
    original.checkpoint_committed(snapshot=original.snapshot())
    with pytest.raises(ValueError, match="uniform_fraction"):
        GammaBoardProcessSampler(domain=domain, load_path=path,
                                 module=module_kwargs(uniform_fraction=requested),
                                 orchestrator={"use_gpu": False})
    loaded = GammaBoardProcessSampler(
        domain=domain, load_path=path, save_path=str(tmp_path / "next.pt"),
        module=module_kwargs(uniform_fraction=saved or 0.), orchestrator={"use_gpu": False})
    batch = loaded.generate(16)
    np.testing.assert_allclose(loaded.pdf(batch.xs_discrete, batch.xs_continuous),
                               1 / batch.weights, rtol=1e-12)
    snapshot = loaded.snapshot()
    assert loaded.orchestrator.module.cfg.uniform_fraction == snapshot["config"]["module"]["uniform_fraction"]
    loaded.checkpoint_committed(snapshot=snapshot)


@pytest.mark.parametrize("shape", [((2, 3), 2), ((), 2), ((1, 3), 0)])
@pytest.mark.parametrize("dims_c", [0, 2])
@pytest.mark.parametrize("discrete_first", [True, False])
@pytest.mark.parametrize("options", [{}, {"uniform_fraction": 0}])
def test_disabled_mixture_keeps_flow_results_and_random_stream(shape, dims_c, discrete_first, options):
    model = make(*shape, dims_c, discrete_dims_first=discrete_first, **options)
    perturb(model, .2)
    condition = torch.randn(6, dims_c) if dims_c else None
    torch.manual_seed(11)
    expected_x, expected_q = reference_sample(model, 6, condition)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(11)
    x, q = model.sample(6, c=condition, return_prob=True)
    assert torch.equal(x, expected_x) and torch.equal(q, expected_q)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    torch.manual_seed(11)
    assert torch.equal(model.sample(6, c=condition), expected_x)
    assert torch.equal(model.prob(x, c=condition), reference_prob(model, x, c=condition))
    if model.discrete_flow is not None and discrete_first:
        subspace = torch.tensor([[1 if len(shape[0]) > 1 else 0, -1]])
        c = None if condition is None else condition[:1]
        assert model.discrete_mass(subspace.numpy(), c) == model.discrete_flow.discrete_mass(subspace, c)[0].item()
    # Negative control: the same parameters with a positive fraction extend the random stream.
    mixed = twin(model, .1)
    torch.manual_seed(11)
    mixed.sample(6, c=condition)
    assert not torch.equal(torch.get_rng_state(), expected_rng)


def test_trained_mixture_identities_normalization_and_distribution():
    epsilon, cardinalities = .25, (1, 3)
    orchestrator = train(cardinalities, 1, steps=20, uniform_fraction=epsilon)
    model = orchestrator.module
    floor = epsilon / math.prod(cardinalities)
    grid = (torch.arange(4096, dtype=torch.float64) + .5) / 4096
    points = torch.cat([torch.cat((torch.tensor([[0., d]]).expand(len(grid), -1), grid[:, None]), dim=1)
                        for d in range(3)])
    with torch.no_grad():
        mixture, flow = model.prob(points), twin(model).prob(points)
    # Training made the flow strongly nonuniform, so the floor is active.
    assert flow.min() < .05 / 3 and flow.max() > 10 / 3
    assert torch.equal(mixture, (1 - epsilon) * flow + floor)
    assert mixture.min() >= floor
    cell_mass = mixture.reshape(3, 4096).mean(dim=1)
    torch.testing.assert_close(cell_mass.sum(), torch.tensor(1.), rtol=0, atol=1e-5)
    for d in range(3):
        torch.testing.assert_close(torch.tensor(model.discrete_mass(np.array([[0, d]]))), cell_mass[d],
                                   rtol=0, atol=1e-5)
        assert model.discrete_mass(np.array([[-1, d]])) == model.discrete_mass(np.array([[0, d]]))
    assert model.discrete_mass(np.array([[-1, -1]])) == pytest.approx(1, abs=1e-12)
    assert model.discrete_mass(np.array([[0, 3]])) == 0.0
    assert model.discrete_mass(np.array([[0]])) == pytest.approx(1, abs=1e-12)

    with torch.no_grad():
        x, q = model.sample(60_000, return_prob=True)
    torch.testing.assert_close(q, model.prob(x), rtol=1e-10, atol=0)
    discrete, continuous = model.to_disc_cont(x)
    np.testing.assert_allclose(model.pdf(discrete, continuous), q.numpy(), rtol=1e-10)
    assert q.min() >= floor
    # Self-normalized identity E_q[u / q] = 1 for the uniform density u = 1/3.
    assert abs((1 / 3 / q).mean().item() - 1) < .02
    counts = np.zeros((3, 16))
    np.add.at(counts, (discrete[:, 1], np.minimum((continuous[:, 0] * 16).astype(int), 15)), 1)

    def chi_square(density):
        expected = density.reshape(3, 16, 256).mean(dim=2).numpy() / 16 * len(x)
        return ((counts - expected) ** 2 / expected).sum()
    assert chi_square(mixture) < 100  # 47 degrees of freedom
    # Negative control: the same samples are inconsistent with the bare flow.
    assert chi_square(flow) > 2000


@pytest.mark.parametrize("discrete_first", [True, False])
@pytest.mark.parametrize("dims_c", [0, 2])
def test_conditional_mixture_scores_every_draw_and_trains_flow(discrete_first, dims_c):
    epsilon = .3
    model = make((2, 1, 3), 2, dims_c, discrete_dims_first=discrete_first, uniform_fraction=epsilon)
    perturb(model)
    floor = epsilon / 6
    condition = torch.randn(400, dims_c) if dims_c else None
    x, q = model.sample(400, c=condition, return_prob=True)
    flow = twin(model)
    assert torch.equal(model.prob(x, c=condition), (1 - epsilon) * flow.prob(x, c=condition) + floor)
    torch.testing.assert_close(q, model.prob(x, c=condition), rtol=1e-10, atol=0)
    assert q.min() >= floor
    discrete, continuous = model.to_disc_cont(x)
    assert discrete[:, 1].max() == 0 and 0 <= discrete.min() and (discrete < [2, 1, 3]).all()
    assert ((0 <= continuous) & (continuous <= 1)).all()
    c = None if condition is None else condition.numpy()
    np.testing.assert_allclose(model.pdf(discrete, continuous, c), q.detach().numpy(), rtol=1e-10)
    # The flow consumes the stream first, so about epsilon of its draws are replaced.
    repeated = None if condition is None else condition[:1].expand(4000, -1)
    torch.manual_seed(5)
    flow_x = flow.sample(4000, c=repeated)
    torch.manual_seed(5)
    mixed_x = model.sample(4000, c=repeated)
    replaced = (mixed_x != flow_x).any(dim=1).double().mean().item()
    assert abs(replaced - epsilon) < .03

    if discrete_first:
        c1 = None if condition is None else condition[:1].numpy()
        complete = list(product(range(2), range(1), range(3)))
        masses = {point: model.discrete_mass(np.array([point]), c1) for point in complete}
        assert sum(masses.values()) == pytest.approx(1, abs=1e-12)
        assert model.discrete_mass(np.array([[-1, -1, 2]]), c1) == pytest.approx(
            masses[(0, 0, 2)] + masses[(1, 0, 2)], abs=1e-12)
        assert model.discrete_mass(np.array([[1, -1]]), c1) == pytest.approx(
            sum(masses[(1, 0, k)] for k in range(3)), abs=1e-12)
        assert model.discrete_mass(np.array([[1, 0, 2]]), c1) == pytest.approx(
            (1 - epsilon) * flow.discrete_mass(np.array([[1, 0, 2]]), c1) + floor, rel=1e-12)
        assert min(masses.values()) >= floor
    else:
        assert model.discrete_mass(np.array([[1, 0, 2]])) is None

    # Training gradients reach the flow through (1 - epsilon) q.
    model.prob(x.detach(), c=condition).sum().backward()
    flow.prob(x.detach(), c=condition).sum().backward()
    for (name, mixed), bare in zip(model.named_parameters(), flow.parameters()):
        if bare.grad is None:
            assert mixed.grad is None, name
        else:
            torch.testing.assert_close(mixed.grad, (1 - epsilon) * bare.grad, rtol=1e-10, atol=1e-11)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.continuous_flow.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.discrete_flow.parameters())


@pytest.mark.parametrize("shape", [((), 2), ((2, 3), 0)])
def test_pure_domains_precision_and_empty_batches(shape):
    epsilon = .2
    model = make(*shape, uniform_fraction=epsilon).to(dtype=torch.float32)
    perturb(model)
    floor = torch.tensor(epsilon / math.prod(shape[0]), dtype=torch.float32)
    x, q = model.sample(500, return_prob=True)
    assert x.dtype == q.dtype == torch.float32 and x.shape == (500, len(shape[0]) + shape[1])
    assert q.min() >= floor
    torch.testing.assert_close(q, model.prob(x), rtol=1e-5, atol=0)
    empty, empty_q = model.sample(0, return_prob=True)
    assert empty.shape == (0, x.shape[1]) and empty_q.shape == (0,)
    assert model.prob(empty).shape == (0,)


def test_support_is_exact_and_invalid_flow_values_are_not_floored():
    epsilon = .2
    orchestrator = RectangularOrchestrator(domain=RectangularDomain((2, 3), 1), use_gpu=False,
                                           module_kwargs=module_kwargs(uniform_fraction=epsilon))
    model = orchestrator.module
    perturb(model)
    outside = torch.tensor([[0., 0., 1.5], [0., 0., -.1], [1., 2., math.inf], [0., 0., math.nan]])
    assert torch.equal(model.prob(outside), torch.zeros(4))
    inside = torch.tensor([[1., 2., 0.], [1., 2., 1.], [0., 0., .5]])
    assert (model.prob(inside) >= epsilon / 6).all()
    # Nonfinite flow densities stay nonfinite instead of being floored; generation refuses them.
    with torch.no_grad():
        model.continuous_flow.subnets[0].layers[-1].bias.fill_(math.nan)
        _, q = model.sample(200, return_prob=True)
    assert torch.isnan(q).float().mean() > .5
    with pytest.raises(ValueError, match="nonfinite"):
        orchestrator.generate(200)



def overflow_category(model, category=None):
    """Finite weights whose first spline logit overflows to inf only for one discrete category."""
    with torch.no_grad():
        layers = [layer for layer in model.continuous_flow.subnets[0].layers if hasattr(layer, "weight")]
        layers[-1].weight[0] = 1.
        if category is not None:
            # Conditions follow the coupling input: the one-hot category selects this column.
            column = layers[0].in_features - sum(model.discrete_cardinalities) + category
            layers[0].weight[:, column] = torch.finfo(model.dummy.dtype).max / 2


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_failed_transform_is_not_scored_with_the_defensive_floor(dtype):
    epsilon = .2
    model = make((3,), 2, uniform_fraction=epsilon).to(dtype=dtype)
    perturb(model)
    points = torch.cat((torch.arange(3.).repeat(50)[:, None], torch.rand(150, 2)), dim=1).to(dtype)
    overflow_category(model)
    healthy = model.prob(points).detach()
    assert (healthy >= epsilon / 3 * (1 - 1e-6)).all()
    overflow_category(model, 2)
    q, flow = model.prob(points), twin(model).prob(points)
    failed = points[:, 0] == 2
    # The flow has no known density there. Zero would give a plausible mixture density e / 3.
    assert torch.isnan(q[failed]).all() and torch.isnan(flow[failed]).all()
    assert torch.equal(q[~failed], healthy[~failed])


@pytest.mark.parametrize("uniform_fraction", [0., .2])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_finite_points_outside_the_support_keep_zero_density(uniform_fraction, dtype):
    model = make((3,), 2, uniform_fraction=uniform_fraction).to(dtype=dtype)
    perturb(model)
    huge = torch.finfo(dtype).max / 2
    outside = torch.tensor([[0., 1.5, .5], [1., .5, -.1], [2., 2., 2.], [0., huge, .5], [1., .5, -huge],
                            [0., math.inf, .5], [0., .5, math.nan]], dtype=dtype)
    # Coordinates this large overflow the networks conditioned on them, but the
    # point itself is still known to lie outside the support.
    assert torch.equal(model.prob(outside), torch.zeros(len(outside), dtype=dtype))


def test_transform_failing_after_generation_skips_the_optimization_step():
    orchestrator = RectangularOrchestrator(
        domain=RectangularDomain((3,), 2), use_gpu=False, training_steps=2, training_batch_size=32,
        module_kwargs=module_kwargs(uniform_fraction=.2))
    batch = orchestrator.generate(32)
    assert (batch.xs_discrete == 2).any()
    overflow_category(orchestrator.module, 2)
    before = deepcopy(orchestrator.module.state_dict())
    with pytest.warns(RuntimeWarning, match="nonfinite batch loss"):
        orchestrator.feedback(Feedback(1 + batch.xs_continuous[:, 0]))
    assert orchestrator.training_status.loss_history == [None]
    for name, tensor in before.items():
        assert torch.equal(orchestrator.module.state_dict()[name], tensor), name


def test_generation_refuses_failed_draws_hidden_by_uniform_replacements(monkeypatch):
    orchestrator = RectangularOrchestrator(
        domain=RectangularDomain((3,), 2), use_gpu=False, training_steps=1, training_batch_size=64,
        module_kwargs=module_kwargs(uniform_fraction=1 - 1e-12))
    model = orchestrator.module
    perturb(model)
    healthy = deepcopy(model.state_dict())
    assert len(orchestrator.generate(16).weights) == 16
    # Uniform draws landing in the failing category: the missing density is not floored.
    overflow_category(model, 2)
    monkeypatch.setattr(model, "_flow_sample", lambda n, c=None: (
        torch.full((n, 3), .5), torch.ones(n)))
    with pytest.raises(ValueError, match="nonfinite"):
        orchestrator.generate(32)
    model.load_state_dict(healthy)
    # One failed flow draw that a valid uniform draw replaces.
    for x, q in ((math.nan, 1.), (.5, math.nan), (.5, math.inf)):
        samples, density = torch.full((32, 3), .5), torch.ones(32)
        samples[:, 0] = 0.
        samples[7, 2], density[7] = x, q
        monkeypatch.setattr(model, "_flow_sample", lambda n, c=None: (samples.clone(), density.clone()))
        _, mixed = model.sample(32, return_prob=True)
        assert torch.isnan(mixed).nonzero().flatten().tolist() == [7]
        with pytest.raises(ValueError, match="nonfinite"):
            orchestrator.generate(32)
    assert orchestrator.training_status.num_generated == 16


def test_exact_restore_with_pending_feedback(tmp_path):
    def values(batch):
        return 1 + batch.xs_continuous.sum(axis=1) + 3 * (batch.xs_discrete[:, -1] == 2)

    domain = RectangularDomain((1, 3), 2)
    orchestrator = RectangularOrchestrator(
        domain=domain, save_path=str(tmp_path / "sampler.pt"), seed=1, use_gpu=False,
        training_steps=3, training_batch_size=8, max_batch_size=4,
        module_kwargs=module_kwargs(uniform_fraction=.4))
    orchestrator.feedback(Feedback(values(orchestrator.generate(8))))
    consumed = orchestrator.generate(2)
    orchestrator.feedback(Feedback(values(consumed)))
    outstanding = orchestrator.generate(4)
    checkpoint = json.loads(json.dumps(orchestrator.snapshot().to_dict()))
    orchestrator.checkpoint_committed(snapshot=checkpoint)
    expected = orchestrator.generate(2)
    orchestrator.feedback(Feedback(values(outstanding)))
    orchestrator.feedback(Feedback(values(expected)))
    expected_parameters = deepcopy(orchestrator.module.state_dict())
    expected_next = orchestrator.generate(8)

    restored = RectangularOrchestrator.from_snapshot(snapshot=checkpoint, domain=domain)
    assert restored.module.cfg.uniform_fraction == .4
    actual = restored.generate(2)
    for name in ("xs_discrete", "xs_continuous", "weights"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    assert actual.weights.max() <= 1 / (.4 / 3)
    restored.feedback(Feedback(values(outstanding)))
    restored.feedback(Feedback(values(actual)))
    for name, tensor in expected_parameters.items():
        assert torch.equal(restored.module.state_dict()[name], tensor), name
    actual_next = restored.generate(8)
    for name in ("xs_discrete", "xs_continuous", "weights"):
        np.testing.assert_array_equal(getattr(actual_next, name), getattr(expected_next, name))


@pytest.mark.compile
def test_full_graph_capture_matches_eager():
    def run(execution):
        orchestrator = train((1, 3), 2, steps=2, uniform_fraction=.3, execution=execution)
        orchestrator.enter_inference()
        batch = orchestrator.generate(64)
        return batch, orchestrator.module.state_dict()

    eager_batch, eager_state = run({"kind": "eager"})
    graphs = counters["stats"]["unique_graphs"]
    # fullgraph=True: any graph break in sample or prob raises instead of falling back.
    compiled_batch, compiled_state = run({"kind": "torch_compile", "backend": "eager",
                                          "sample": True, "prob": True})
    assert counters["stats"]["unique_graphs"] >= graphs + 2
    # The captured graph consumes the same random stream; its arithmetic may round differently.
    np.testing.assert_array_equal(compiled_batch.xs_discrete, eager_batch.xs_discrete)
    for name in ("xs_continuous", "weights"):
        np.testing.assert_allclose(getattr(compiled_batch, name), getattr(eager_batch, name), rtol=1e-12)
    for name, tensor in eager_state.items():
        torch.testing.assert_close(compiled_state[name], tensor, rtol=1e-10, atol=1e-12)
    assert compiled_batch.weights.max() <= 1 / (.3 / 3)
