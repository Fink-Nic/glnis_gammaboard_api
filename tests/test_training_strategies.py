"""Buffered training: unbiased densities, replay estimators, buffers and recovery."""
from copy import deepcopy
import json
import math

import numpy as np
import pytest
import torch

from gammaboard_process import Feedback, RectangularDomain, StratumAssignments
from gammaboard_sampler import GammaBoardSampler
from glnis.core.integrand import GhostBumpsIntegrand
from glnis.core.nn.training import (BufferedTraining, PerturbationKernel, Proposal, ReplayBuffer, TrainingStatus,
                                    TrainingStrategy)

CPU = torch.device("cpu")


def buffered(**overrides):
    settings = {"kind": "buffered", "capacity": 64, "replay": {"count": 4, "steps": 1},
                "perturb": {"count": 4, "anchors": 3, "kernel": {"kind": "truncated_normal", "bandwidth": .05}}}
    settings.update(overrides)
    return settings


def uniform_proposal(dims):
    return Proposal(sample=lambda n: (torch.rand(n, dims, dtype=torch.float64), torch.ones(n, dtype=torch.float64)),
                    prob=lambda x: torch.ones(len(x), dtype=torch.float64),
                    split=lambda x: (x[:, :0].long(), x), join=lambda discrete, continuous: continuous)


def fill(buffer, samples, log_ratio, window=0, eviction="fifo"):
    samples = torch.as_tensor(samples, dtype=torch.float64)
    count = len(samples)
    return buffer.insert(samples, torch.ones(count), torch.ones(count), None,
                         torch.as_tensor(log_ratio, dtype=torch.float64), window, eviction=eviction,
                         valid=buffer.valid(window, None))


def mixed_feedback(batch):
    raw = 1 + np.sin(3 * batch.xs_continuous).sum(1) ** 2
    requested = batch.xs_discrete[:, 0]
    actual = np.where(batch.xs_continuous[:, 0] > .2, requested, 1 - requested)
    return Feedback(raw, StratumAssignments(((0,), (1,)), requested, actual))


def train_windows(sampler, windows, fragment=5, feedback=mixed_feedback):
    for _ in range(windows):
        remaining = sampler.orchestrator.training_samples_remaining()
        while remaining:
            batch = sampler.generate(min(fragment, remaining))
            sampler.feedback(feedback(batch))
            remaining -= len(batch.weights)


@pytest.mark.parametrize("centers", [[[.5]], [[0.], [.003], [.999], [1 - 2 ** -53]]])
def test_truncated_normal_kernel_is_normalized_on_the_unit_interval(centers):
    kernel = PerturbationKernel.from_kwargs(kind="truncated_normal", bandwidth=.01)
    nodes, weights = np.polynomial.legendre.leggauss(400)
    edges = np.linspace(0, 1, 201)
    points = np.concatenate([(nodes + 1) / 2 * (b - a) + a for a, b in zip(edges[:-1], edges[1:])])
    quadrature = np.concatenate([weights / 2 * (b - a) for a, b in zip(edges[:-1], edges[1:])])
    density = kernel.log_density(torch.as_tensor(points)[:, None], torch.as_tensor(centers, dtype=torch.float64)).exp()
    np.testing.assert_allclose(quadrature @ density.numpy(), 1, rtol=1e-9)


def test_truncated_normal_samples_follow_the_kernel_density():
    kernel = PerturbationKernel.from_kwargs(kind="truncated_normal", bandwidth=.08)
    centers = torch.tensor([[.02, .5, .97]], dtype=torch.float64).expand(200_000, 3)
    points = kernel.sample(centers)
    assert points.min() >= 0 and points.max() < 1
    density = kernel.log_density(points[:1000], centers[:1]).exp().squeeze(1)
    # For x ~ K, E[h(x) / K(x)] is the integral of h over the cube.
    for h, exact in ((lambda x: torch.ones(len(x)), 1.), (lambda x: x[:, 0] * x[:, 2], .25)):
        estimate = h(points[:1000]) / density
        assert abs(estimate.mean().item() - exact) < 5 * estimate.std().item() / math.sqrt(1000)
    # Truncated moments: the boundary centre is pushed inward, the central one is not.
    assert points[:, 0].mean() > .02 + .05 and abs(points[:, 1].mean().item() - .5) < 1e-3


def test_mixture_densities_keep_running_statistics_unbiased():
    torch.manual_seed(3)
    integrand = GhostBumpsIntegrand(centers=[[.3, .6], [.9, .05]], sigma=[.2, .03], amplitude=[1., 40.])
    status = TrainingStatus()
    strategy = BufferedTraining(status=status, batch_size=200, sample_dim=2, strata_dims=0, device=CPU,
                                dtype=torch.float64, capacity=8,
                                perturb={"count": 80, "anchors": 2, "kernel": {"bandwidth": .05}})
    fill(strategy.buffer, [[.9, .05], [.3, .6]], [0., -1.])
    proposal, naive = uniform_proposal(2), []
    generator = np.random.default_rng(0)
    for _ in range(150):
        start = 0
        while strategy.remaining():
            # Fragmented generation: every prefix is a draw from the mixture.
            size = min(int(generator.integers(1, 60)), strategy.remaining())
            samples, density = strategy.generate(proposal, size)
            start += size
        values = integrand(strategy.window.samples.numpy())
        naive.append(values.mean())
        assert int(strategy.plan["perturbed"].sum()) == 80
        assert strategy.add_feedback(values)
        strategy.finish_window(None)
    result = status.result.result.result
    exact = integrand.unit_cube_integral()
    assert result._n == 150 * 200
    assert abs(result.mean - exact) < 4 * result.error
    # Weighting perturbed draws by the proposal alone would be strongly biased.
    assert abs(np.mean(naive) - exact) > 10 * result.error


def test_prioritized_replay_is_an_unbiased_estimate_of_the_buffer_mean():
    torch.manual_seed(4)
    strategy = BufferedTraining(status=TrainingStatus(), batch_size=16, sample_dim=1, strata_dims=0, device=CPU,
                                dtype=torch.float64, capacity=8,
                                replay={"count": 4, "priority_exponent": 1., "uniform_floor": .1})
    log_ratio = torch.tensor([3., 0., -1., -torch.inf, 1., 2.])
    fill(strategy.buffer, torch.linspace(.1, .6, 6)[:, None], log_ratio)
    losses = torch.tensor([2., -1., 5., 7., .5, 3.])
    valid = strategy._valid()
    probabilities = strategy.buffer.selection_probabilities(valid, 1., .1)
    assert probabilities.sum().item() == pytest.approx(1)
    assert probabilities[3] > 0 and not probabilities[6:].any()
    index, weights = strategy._select(400_000)
    estimate = weights * losses[index]
    assert abs(estimate.mean().item() - losses.mean().item()) < 5 * estimate.std().item() / math.sqrt(400_000)
    np.testing.assert_allclose(weights.numpy(), 1 / (6 * probabilities[index].numpy()))


def test_top_selection_is_deterministic_and_unweighted():
    strategy = BufferedTraining(status=TrainingStatus(), batch_size=16, sample_dim=1, strata_dims=0, device=CPU,
                                dtype=torch.float64, capacity=8, replay={"count": 4, "selection": "top"})
    fill(strategy.buffer, torch.linspace(.1, .5, 5)[:, None], [0., 3., 1., 2., -1.])
    index, weights = strategy._select(7)
    assert index.tolist() == [1, 3, 2, 0, 4, 1, 3]
    assert torch.equal(weights, torch.ones(7, dtype=torch.float64))


def test_replay_buffer_eviction_and_age():
    buffer = ReplayBuffer(4, 1, 0, CPU, torch.float64)
    fill(buffer, [[.1], [.2], [.3]], [0., 1., 2.], window=0)
    fill(buffer, [[.4], [.5], [.6]], [3., -5., 4.], window=1)
    # FIFO overwrites the oldest entries in insertion order.
    assert sorted(buffer.samples[:buffer.size, 0].tolist()) == pytest.approx([.3, .4, .5, .6])
    assert buffer.valid(3, max_age=2).tolist() == [True, True, False, True]
    priority = ReplayBuffer(4, 1, 0, CPU, torch.float64)
    fill(priority, [[.1], [.2], [.3]], [0., 1., 2.], eviction="priority")
    fill(priority, [[.4], [.5], [.6]], [3., -5., 4.], eviction="priority")
    assert priority.samples[:priority.size, 0].tolist() == pytest.approx([.6, .4, .3, .2])


def test_replay_buffer_reports_the_slots_of_inserted_points():
    fifo = ReplayBuffer(4, 1, 0, CPU, torch.float64)
    assert fill(fifo, [[.1], [.2], [.3]], [0., 1., 2.]).tolist() == [0, 1, 2]
    assert fill(fifo, [[.4], [.5]], [3., 4.]).tolist() == [3, 0]
    overflow = fill(fifo, [[.6], [.7], [.8], [.9], [1.]], [0.] * 5)
    assert overflow.tolist() == [-1, 0, 1, 2, 3]
    assert fifo.samples[overflow[1:], 0].tolist() == pytest.approx([.7, .8, .9, 1.])
    priority = ReplayBuffer(4, 1, 0, CPU, torch.float64)
    fill(priority, [[.1], [.2], [.3]], [0., 1., 2.], eviction="priority")
    slots = fill(priority, [[.4], [.5], [.6]], [3., -5., 4.], eviction="priority")
    assert slots.tolist() == [1, -1, 0]
    assert priority.samples[slots[slots >= 0], 0].tolist() == pytest.approx([.4, .6])


def test_windows_store_their_points_before_replays(sampler_settings):
    sampler_settings["orchestrator"].update(training_steps=2, training_batch_size=16, training=buffered())
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2, strata_dims=1), **sampler_settings)
    orchestrator = sampler.orchestrator
    strategy = orchestrator.strategy
    first_steps, inserted = [], []
    step, insert = orchestrator.optimization_step, strategy.buffer.insert

    def recorded_step(batch):
        if batch.new_rows:
            # Proposal densities before this window's update equal those at generation.
            first_steps.append((batch, orchestrator.module.prob(batch.samples).detach(), strategy.plan["perturbed"]))
        return step(batch)

    orchestrator.optimization_step = recorded_step
    strategy.buffer.insert = lambda *args, **kwargs: inserted.append(args[4].clone()) or insert(*args, **kwargs)
    assert orchestrator.training_samples_remaining() == 12
    train_windows(sampler, 2)
    assert [len(batch) for batch, _, _ in first_steps] == [16, 16]
    assert first_steps[0][2] is None and int(first_steps[1][2].sum()) == 4
    for (batch, q, _), log_ratio in zip(first_steps, inserted):
        # New points enter with priority |f| / q, also when drawn around an anchor.
        expected = torch.log(batch.values[:12].abs()) - torch.log(q[:12])
        torch.testing.assert_close(log_ratio, expected.masked_fill(~torch.isfinite(expected), -torch.inf),
                                   rtol=1e-8, atol=0)
    # The first window replays its own points with weights 1 / (M P(i)), M = 12.
    batch, _, _ = first_steps[0]
    assert batch.buffer_index[:12].tolist() == list(range(12))
    replayed = batch.buffer_index[12:]
    assert torch.equal(batch.samples[12:], batch.samples[replayed])
    probabilities = .95 * torch.softmax(inserted[0], 0) + .05 / 12
    torch.testing.assert_close(batch.estimator_weights[12:], 1 / (12 * probabilities[replayed]))


def test_buffered_densities_and_weights_agree_with_the_proposal(sampler_settings, graph_settings):
    sampler_settings["orchestrator"].update(training_steps=4, training_batch_size=16, training=buffered())
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 3, strata_dims=1),
                                mapping={"layer_cfgs": [{"kind": "ose"}]}, graph_properties=graph_settings,
                                **sampler_settings)
    orchestrator = sampler.orchestrator
    train_windows(sampler, 2)
    strategy = orchestrator.strategy
    batches = [sampler.generate(size) for size in (5, 7)]
    window = strategy.window
    assert len(window) == window.num_generated == 12 and strategy.plan["anchors"] is not None
    samples = window.samples
    q = orchestrator.module.prob(samples).detach()
    # Sample/probability agreement after parameter updates, fragment by fragment.
    torch.testing.assert_close(window.densities, strategy.mixture_density(orchestrator.proposal, samples, q))
    torch.testing.assert_close(window.proposal_densities, q)
    discrete, continuous = orchestrator.module.to_disc_cont(samples)
    mapped = sampler.mapping.forward(discrete[:, 1:], continuous)
    factors = mapped.jacobian * mapped.integration_weight
    weights = np.concatenate([batch.weights for batch in batches])
    np.testing.assert_allclose(weights, factors / window.densities.numpy())
    anchors_discrete, _ = orchestrator.module.split_tensor(strategy.plan["anchors"])
    perturbed_discrete = orchestrator.module.split_tensor(samples[strategy.plan["perturbed"]])[0]
    assert all((anchors_discrete == row).all(1).any() for row in perturbed_discrete)
    np.testing.assert_array_equal(window.strata[:, 0], discrete[:, 0])


def test_buffered_windows_count_evaluations_and_aggregate_optimizer_steps(sampler_settings):
    sampler_settings["orchestrator"].update(training_steps=3, training_batch_size=16, training=buffered())
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2, strata_dims=1), **sampler_settings)
    orchestrator = sampler.orchestrator
    steps = []
    original = orchestrator.optimization_step

    def counted(batch):
        steps.append((len(batch), batch.new_rows, batch.estimator_weights is not None))
        return original(batch)

    orchestrator.optimization_step = counted
    train_windows(sampler, 3)
    status = orchestrator.training_status
    # Every window, including the first, evaluates N - replays points.
    assert steps == [(16, 12, True), (16, 0, True)] * 3
    assert status.step == 3 and len(status.loss_history) == 3
    assert status.total_trained_samples == 3 * 12
    assert status.result.result.n_points == 3 * 12
    assert orchestrator.scheduler is None or orchestrator.scheduler.T_max == 6
    orchestrator.enter_inference()
    assert orchestrator.strategy.buffer.size == 0 and len(sampler.generate(4).weights) == 4


def test_buffered_exact_restore_with_outstanding_feedback(tmp_path, sampler_settings, graph_settings):
    sampler_settings["orchestrator"].update(training_steps=6, training_batch_size=16, training=buffered(max_age=2))
    domain = RectangularDomain((2,), 3, strata_dims=1)
    sampler = GammaBoardSampler(domain=domain, save_path=str(tmp_path / "buffered.pt"),
                                mapping={"layer_cfgs": [{"kind": "ose"}]}, graph_properties=graph_settings,
                                **sampler_settings)
    train_windows(sampler, 2)
    first = sampler.generate(5)
    sampler.feedback(mixed_feedback(first))
    pending = sampler.generate(4)
    metadata = json.loads(json.dumps(sampler.snapshot()))
    sampler.checkpoint_committed(snapshot=metadata)
    restored = GammaBoardSampler.from_snapshot(snapshot=metadata, domain=domain)
    # The window in flight is restored from the binary strategy state.
    window, original = restored.training_window, sampler.training_window
    assert (window.num_generated, window.num_ingested) == (original.num_generated, original.num_ingested) == (9, 5)
    for name in ("samples", "densities", "proposal_densities"):
        torch.testing.assert_close(getattr(window, name)[:9], getattr(original, name)[:9], rtol=0, atol=0)
    torch.testing.assert_close(window.values[:5], original.values[:5], rtol=0, atol=0)
    np.testing.assert_array_equal(window.strata[:9], original.strata[:9])
    rng = torch.get_rng_state()
    results = []
    for model in (sampler, restored):
        torch.set_rng_state(rng)
        model.feedback(mixed_feedback(pending))
        train_windows(model, 3)
        strategy = model.orchestrator.strategy
        results.append((torch.cat([p.detach().flatten() for p in model.orchestrator.module.parameters()]),
                        model.orchestrator.training_status.loss_history,
                        strategy.buffer.samples[:strategy.buffer.size].clone(), strategy.windows))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    assert results[0][1] == results[1][1]
    torch.testing.assert_close(results[0][2], results[1][2], rtol=0, atol=0)
    assert results[0][3] == results[1][3] == 5


def test_fresh_stage_resets_buffered_training(tmp_path, sampler_settings):
    sampler_settings["orchestrator"].update(training_steps=3, training_batch_size=16, training=buffered())
    domain = RectangularDomain((2,), 2)
    sampler = GammaBoardSampler(domain=domain, save_path=str(tmp_path / "source.pt"), **sampler_settings)
    train_windows(sampler, 2, feedback=lambda batch: Feedback(1 + batch.xs_continuous.sum(1)))
    assert sampler.orchestrator.strategy.buffer.size > 0
    metadata = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=metadata)
    stage = GammaBoardSampler.from_stage(source_state=metadata, source_args={}, init_args={}, domain=domain)
    strategy = stage.orchestrator.strategy
    assert isinstance(strategy, BufferedTraining)
    assert strategy.buffer.size == 0 and strategy.windows == 0
    assert strategy.plan is None and strategy.window is None
    assert stage.orchestrator.training_status.step == 0


def test_buffered_training_without_replay_matches_on_policy(sampler_settings):
    results = []
    for training in ({"kind": "on_policy"}, {"kind": "buffered", "capacity": 8}):
        settings = deepcopy(sampler_settings)
        settings["orchestrator"].update(training_steps=3, training_batch_size=8, seed=7, training=training)
        sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2, strata_dims=1), **settings)
        weights = []
        for _ in range(3):
            for size in (3, 5):
                batch = sampler.generate(size)
                weights.append(batch.weights)
                sampler.feedback(mixed_feedback(batch))
        results.append((np.concatenate(weights), sampler.orchestrator.training_status.loss_history,
                        [p.detach().clone() for p in sampler.orchestrator.module.parameters()]))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    assert results[0][1] == results[1][1]
    for left, right in zip(results[0][2], results[1][2]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize("settings, message", [
    ({"replay": {"count": 5}, "perturb": {"count": 3}}, "training_batch_size"),
    ({"replay": {"selection": "best"}}, "selection"),
    ({"replay": {"uniform_floor": 2}}, "uniform_floor"),
    ({"perturb": {"count": 1, "kernel": {"bandwidth": 0}}}, "bandwidth"),
    ({"perturb": {"kernel": {"kind": "missing"}}}, "Unknown kind"),
    ({"capacity": 0}, "capacity"),
    ({"eviction": "random"}, "eviction"),
])
def test_invalid_buffered_configuration(sampler_settings, settings, message):
    sampler_settings["orchestrator"].update(training_batch_size=8, training={"kind": "buffered", **settings})
    with pytest.raises(ValueError, match=message):
        GammaBoardSampler(domain=RectangularDomain((2,), 2), **sampler_settings)


def test_default_training_strategy_is_on_policy(sampler_settings):
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), **sampler_settings)
    assert type(sampler.orchestrator.strategy) is TrainingStrategy.subclass_for_kind("on_policy")


@pytest.mark.compile
def test_buffered_training_keeps_compiled_batch_shapes_static(sampler_settings):
    shapes, sizes = [], []
    sampler_settings["orchestrator"].update(training_steps=3, training_batch_size=16, max_batch_size=16,
                                            training=buffered(),
                                            execution={"kind": "torch_compile", "backend": "eager"})
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2, strata_dims=1), **sampler_settings)
    execution = sampler.orchestrator.execution
    compiled_prob, compiled_sample = execution.prob, execution.sample
    execution.prob = lambda samples: shapes.append(tuple(samples.shape)) or compiled_prob(samples)
    execution.sample = lambda size, **kwargs: sizes.append(size) or compiled_sample(size, **kwargs)
    strategy, mixed = sampler.orchestrator.strategy, []
    mixture_density = strategy.mixture_density
    strategy.mixture_density = lambda *args: mixed.append(1) or mixture_density(*args)
    train_windows(sampler, 3)
    assert set(shapes) == {(16, 3)} and len(shapes) == 6
    # Perturbed slots do not change the proposal's draw sizes: windows of 12
    # evaluations are requested in fragments of 5.
    assert len(mixed) == 6
    assert sizes == [5, 5, 2] * 3


def test_local_runner_records_unbiased_buffered_windows():
    from glnis.core.config import RunConfig

    config = {
        "sampler": {
            "orchestrator": {"use_gpu": False, "seed": 0, "training_steps": 12, "training_batch_size": 128,
                             "max_batch_size": 64,
                             "training": buffered(replay={"count": 32, "steps": 1},
                                                  perturb={"count": 32, "anchors": 8, "kernel": {"bandwidth": .05}})},
            "module": {"flow": {"subnet": {"layers": 2, "units": 8}, "spline": {"bins": 4}}},
        },
        # A moderate second bump keeps single-run error estimates reliable; the
        # unbiasedness of mixture densities is tested above with a fixed proposal.
        "integrand": {"kind": "ghostbumps", "centers": [[.3, .6], [.9, .05]], "sigma": [.2, .08],
                      "amplitude": [1., 6.]},
        "aggregator": {"mode": "train", "log_every": 0},
    }
    aggregator = RunConfig.from_dict(config).build()
    aggregator.run()
    records = aggregator.training_history
    # One record per evaluated window; replayed points are not re-counted.
    assert [record["step"] for record in records] == list(range(1, 13))
    assert [record["n_samples"] for record in records] == [96] * 12
    assert all(np.isfinite(record["loss"]) for record in records)
    counts = np.array([record["n_samples"] for record in records])
    means = np.array([record["observables"]["real_mean"] for record in records])
    errors = np.array([record["observables"]["real_error"] for record in records])
    estimate = counts @ means / counts.sum()
    error = np.sqrt(np.sum((counts * errors) ** 2)) / counts.sum()
    assert abs(estimate - aggregator.integrand.unit_cube_integral()) < 4 * error
    # The orchestrator's running statistics cover the same evaluated points.
    statistics = aggregator.sampler.orchestrator.training_status.result.result.result
    assert statistics._n == counts.sum() and statistics.mean == pytest.approx(estimate, rel=1e-10)
