from copy import deepcopy

import numpy as np
import pytest
import torch

from glnis.core.nn.losses import Loss, KLDivergence
from glnis.core.nn.optimizers import Optimizer
from glnis.core.nn.schedulers import Scheduler
from glnis.core.nn.orchestrator import RectangularOrchestrator
from glnis.core.nn.training import TrainingBatch, TrainingStatus, TrainingWindow
from glnis.utils.types import SinglePhaseResult, TrainingResult, StratifiedTrainingResult
from gammaboard_process import RectangularDomain
from gammaboard_sampler import GammaBoardSampler


@pytest.mark.parametrize("kind", ["kl_divergence", "rkl_divergence", "variance"])
def test_losses_and_gradients_match_exact_categorical_objective(kind):
    indices = torch.tensor([0, 1, 1, 1])
    target = torch.tensor([.4, .6])
    q_sample = torch.tensor([.25, .75])[indices]
    logits = torch.tensor([.1, -.2], requires_grad=True)
    probability = logits.softmax(0)
    batch = TrainingBatch(indices[:, None].to(torch.float64), target[indices], q_sample)
    statistics = StratifiedTrainingResult(result=TrainingResult(
        result=SinglePhaseResult(mean=1.), abs_result=SinglePhaseResult(mean=1.)))
    actual = Loss.from_kwargs(kind=kind, normalize_across_training_steps=True)(batch, probability[indices], statistics)
    if kind == "kl_divergence":
        expected = (target * (target.log() - probability.log())).sum()
    elif kind == "rkl_divergence":
        expected = (probability * (probability.log() - target.log())).sum()
    else:
        expected = (target.square() / probability).sum() - 1
    torch.testing.assert_close(actual, expected)
    actual_gradient = torch.autograd.grad(actual, logits, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("strategy", ["uniform", "mass", "variance"])
def test_stratified_kl_has_the_expected_categorical_mass_gradient(strategy):
    indices = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1])
    sampling_mass = torch.tensor([.25, .75])
    target = torch.tensor([.4, .6])
    status = TrainingStatus(strat_cardinalities=(2,))
    window = TrainingWindow.allocate(len(indices), 1, 1, torch.device("cpu"), torch.float64)
    window.add_generation(indices[:, None].to(torch.float64), sampling_mass[indices], indices[:, None].numpy())
    window.add_feedback(target[indices].numpy())
    status.result.add_values(window.estimates(), strata=window.strata)
    logits = torch.tensor([.1, -.2], requires_grad=True)
    probability = logits.softmax(0)
    batch = TrainingBatch(window.samples, window.values, window.densities, window.strata)
    loss = Loss.from_kwargs(kind="kl_divergence", stratified=True, stratum_weights=strategy)(
        batch, probability[indices], status.result)
    actual = torch.autograd.grad(loss, logits)[0]
    if strategy == "mass":
        # Absolute-mass weighting recovers the global categorical target.
        expected = probability.detach() - target
    elif strategy == "uniform":
        # Batch-fraction weighting preserves the generation allocation.
        expected = probability.detach() - sampling_mass
    else:
        # Constant contributions within each category have zero variance.
        expected = torch.zeros_like(probability)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("kind", ["kl_divergence", "rkl_divergence", "variance"])
def test_zero_losses_are_finite_and_differentiable(kind):
    batch = TrainingBatch(torch.zeros(4, 1), torch.zeros(4), torch.full((4,), .5))
    q = torch.full((4,), .5, requires_grad=True)
    loss = Loss.from_kind(kind)(batch, q, StratifiedTrainingResult())
    assert loss.item() == 0.
    loss.backward()
    torch.testing.assert_close(q.grad, torch.zeros(4))


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("kind", ["kl_divergence", "rkl_divergence", "variance"])
@pytest.mark.parametrize("stratified", [False, True])
@pytest.mark.parametrize("threshold", [None, .5])
def test_estimator_weights_match_duplicated_points(kind, normalize, stratified, threshold):
    # Repeating each point with half weight is the same estimator; unit
    # weights reproduce the unweighted loss.
    generator = torch.Generator().manual_seed(5)
    values = torch.rand(6, generator=generator, dtype=torch.float64) + .1
    densities = torch.rand(6, generator=generator, dtype=torch.float64) + .5
    strata = np.array([[0], [1], [0], [1], [1], [0]], dtype=np.uint64)
    statistics = StratifiedTrainingResult(strat_cardinalities=(2,))
    statistics.add_values((values / densities).numpy(), strata=strata)
    logits = torch.rand(6, generator=generator, dtype=torch.float64).requires_grad_()
    loss = Loss.from_kwargs(kind=kind, normalize_across_training_steps=normalize, stratified=stratified,
                            threshold=threshold)
    samples = torch.zeros(6, 1)

    def evaluate(batch, index):
        q = logits.exp()[index]
        result = loss(batch, q, statistics)
        return result, torch.autograd.grad(result, logits)[0]

    index = torch.arange(6)
    plain = evaluate(TrainingBatch(samples, values, densities, strata), index)
    unit = evaluate(TrainingBatch(samples, values, densities, strata, torch.ones(6)), index)
    twice = torch.cat((index, index))
    halves = evaluate(TrainingBatch(samples[twice], values[twice], densities[twice], strata[twice.numpy()],
                                    torch.full((12,), .5)), twice)
    for actual in (unit, halves):
        torch.testing.assert_close(actual[0], plain[0])
        torch.testing.assert_close(actual[1], plain[1])


@pytest.mark.parametrize("normalize", [False, True])
def test_variance_threshold_clips_fixed_sample_ratios(normalize):
    values = torch.tensor([1., -2., 3., 1e8], dtype=torch.float64)
    q_sample = torch.tensor([.5, 1., 2., 1.], dtype=torch.float64)
    statistics = StratifiedTrainingResult(result=TrainingResult(
        result=SinglePhaseResult(mean=.5), abs_result=SinglePhaseResult(mean=2.)))
    batch = TrainingBatch(torch.zeros(4, 1), values, q_sample)
    ratio = values / q_sample
    scale = 2. if normalize else ratio.abs().mean()

    def evaluate(threshold):
        # q_test equals q_sample at zero log offsets; gradients are taken with respect to log q.
        offsets = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        loss = Loss.from_kwargs(kind="variance", threshold=threshold, normalize_across_training_steps=normalize)
        result = loss(batch, q_sample * offsets.exp(), statistics)
        return result, torch.autograd.grad(result, offsets)[0]

    clipped_ratio = scale * 30 * torch.arcsinh(ratio / scale / 30)
    mean = .5 if normalize else clipped_ratio.mean()
    loss, gradient = evaluate(30.)
    torch.testing.assert_close(loss, ((clipped_ratio - mean) ** 2).mean() / scale ** 2, rtol=1e-12, atol=0)
    # Per sample, d/dlog q of (w / r - mean)^2 r at r = 1 is mean^2 - w^2.
    torch.testing.assert_close(gradient, (mean ** 2 - clipped_ratio ** 2) / (4 * scale ** 2), rtol=1e-12, atol=1e-15)
    unclipped_loss, unclipped_gradient = evaluate(None)
    if normalize:
        # A per-batch normalization includes the outlier, which caps its normalized
        # ratio at the batch size (4); only the accumulated scale lets the clip bite here.
        assert gradient[-1].abs() < 1e-3 * unclipped_gradient[-1].abs()
    nearly_unclipped = evaluate(1e30)
    torch.testing.assert_close(nearly_unclipped[0], unclipped_loss, rtol=1e-12, atol=0)
    torch.testing.assert_close(nearly_unclipped[1], unclipped_gradient, rtol=1e-12, atol=0)


class ExperimentLoss(KLDivergence):
    KIND = "test experiment loss"


class ExperimentOrchestrator(RectangularOrchestrator):
    KIND = "test experiment orchestrator"


def test_registered_components_are_used_by_the_public_constructor(sampler_settings):
    sampler_settings["orchestrator"].update(kind=ExperimentOrchestrator.KIND, loss={"kind": ExperimentLoss.KIND})
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 1), **sampler_settings)
    assert isinstance(sampler.orchestrator, ExperimentOrchestrator)
    assert isinstance(sampler.orchestrator.loss_function, ExperimentLoss)


@pytest.mark.parametrize("settings,expected", [
    ({"kind": "cosineannealing"}, [.1, .05, 0.]),
    ({"kind": "step", "step_size": 1, "gamma": .5}, [.1, .05, .025]),
    ({"kind": "exponential", "gamma": .5}, [.1, .05, .025]),
])
def test_scheduler_factories_and_state_roundtrip(settings, expected):
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.Adam([parameter], lr=.1)
    scheduler = Scheduler.from_kwargs(optimizer=optimizer, training_steps=2, **settings)
    values = [optimizer.param_groups[0]["lr"]]
    for _ in range(2):
        optimizer.step()
        scheduler.step()
        values.append(optimizer.param_groups[0]["lr"])
    assert values == pytest.approx(expected)
    copy = Scheduler.from_kwargs(optimizer=optimizer, training_steps=2, **settings)
    copy.load_state_dict(scheduler.state_dict())
    assert copy.state_dict() == scheduler.state_dict()


def test_invalid_component_kinds_fail_at_construction(sampler_settings):
    for field in ("optimizer", "loss", "scheduler", "training"):
        settings = {**sampler_settings, "orchestrator": {**sampler_settings["orchestrator"], field: {"kind": "missing"}}}
        with pytest.raises(ValueError, match="Unknown kind"):
            GammaBoardSampler(domain=RectangularDomain((2,), 1), **settings)


@pytest.mark.parametrize("settings, reference", [
    ({}, lambda params: torch.optim.Adam(params, lr=.1)),
    ({"kind": "adam", "betas": [.8, .9], "eps": 1e-6, "amsgrad": True},
     lambda params: torch.optim.Adam(params, lr=.1, betas=(.8, .9), eps=1e-6, amsgrad=True)),
    ({"kind": "adamw", "weight_decay": .1}, lambda params: torch.optim.AdamW(params, lr=.1, weight_decay=.1)),
    ({"kind": "sgd", "momentum": .9, "nesterov": True},
     lambda params: torch.optim.SGD(params, lr=.1, momentum=.9, nesterov=True)),
])
def test_optimizer_factories_match_pytorch_and_state_roundtrip(settings, reference):
    def run(optimizer, parameter, steps):
        for step in range(steps):
            optimizer.zero_grad()
            ((parameter - step) ** 2 * torch.arange(1., 4.)).sum().backward()
            optimizer.step()

    selected_parameter = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
    expected_parameter = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
    selected = Optimizer.from_kwargs(params=[selected_parameter], lr=.1, **settings)
    expected = reference([expected_parameter])
    assert isinstance(selected, type(expected))
    run(selected, selected_parameter, 3)
    run(expected, expected_parameter, 3)
    torch.testing.assert_close(selected_parameter, expected_parameter, rtol=0, atol=0)
    copy_parameter = torch.nn.Parameter(selected_parameter.detach().clone())
    copy = Optimizer.from_kwargs(params=[copy_parameter], lr=.1, **settings)
    # PyTorch reuses same-device state tensors on load; copy them so both runs are independent.
    copy.load_state_dict(deepcopy(selected.state_dict()))
    run(selected, selected_parameter, 2)
    run(copy, copy_parameter, 2)
    torch.testing.assert_close(copy_parameter, selected_parameter, rtol=0, atol=0)


@pytest.mark.parametrize("optimizer, error", [
    ({"kind": "adam", "momentum": .9}, "optimizer options"),
    ({"kind": "sgd", "lr": .1}, "learning_rate"),
    ({"kind": "adam", "betas": [.9]}, "betas"),
    ({"kind": "sgd", "momentum": -1.}, "momentum"),
    ("adam", "configuration tables"),
])
def test_invalid_optimizer_settings_fail_before_construction(sampler_settings, optimizer, error):
    sampler_settings["orchestrator"]["optimizer"] = optimizer
    with pytest.raises(ValueError, match=error):
        GammaBoardSampler(domain=RectangularDomain((2,), 1), **sampler_settings)


def test_selected_optimizer_is_used_and_restore_cannot_change_it(tmp_path, sampler_settings):
    sampler_settings["orchestrator"]["optimizer"] = {"kind": "sgd", "momentum": .9}
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 1), save_path=str(tmp_path / "sgd.pt"), **sampler_settings)
    assert isinstance(sampler.orchestrator.optimizer, torch.optim.SGD)
    assert sampler.orchestrator.optimizer.param_groups[0]["momentum"] == .9
    checkpoint = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=checkpoint)
    with pytest.raises(ValueError, match="from_stage"):
        GammaBoardSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain,
                                        init_args={"orchestrator": {"optimizer": {"kind": "adam"}}})
    stage = GammaBoardSampler.from_stage(source_state=checkpoint, source_args={},
                                         init_args={"orchestrator": {"optimizer": {"kind": "adamw"}}},
                                         domain=sampler.domain)
    assert isinstance(stage.orchestrator.optimizer, torch.optim.AdamW)
    assert stage.orchestrator.optimizer.state_dict()["state"] == {}


class ExperimentScheduler(torch.optim.lr_scheduler.StepLR, Scheduler):
    KIND = "test experiment scheduler"

    def __init__(self, optimizer, training_steps):
        super().__init__(optimizer, step_size=1, gamma=.5)


def test_custom_factories_survive_restore_and_stage_transfer(tmp_path, sampler_settings):
    sampler_settings["orchestrator"].update(kind=ExperimentOrchestrator.KIND, loss={"kind": ExperimentLoss.KIND},
                                            scheduler={"kind": ExperimentScheduler.KIND})
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 1), save_path=str(tmp_path / "custom.pt"), **sampler_settings)
    checkpoint = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=checkpoint)
    restored = GammaBoardSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain)
    stage = GammaBoardSampler.from_stage(source_state=checkpoint, source_args={}, init_args={}, domain=sampler.domain)
    for model in (restored, stage):
        assert isinstance(model.orchestrator, ExperimentOrchestrator)
        assert isinstance(model.orchestrator.loss_function, ExperimentLoss)
        assert isinstance(model.orchestrator.scheduler, ExperimentScheduler)
