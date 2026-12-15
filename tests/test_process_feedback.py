"""GammaBoard workers receive feedback already multiplied by each draw's outer weight."""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from gammaboard_process import Feedback, GenerationStatus, RectangularDomain, StratumAssignments
from gammaboard_process.protocol import PROTOCOL
from gammaboard_process.runners import _SamplerWorker
from gammaboard_sampler import GammaBoardProcessSampler, GammaBoardSampler
import run_sampler

ADAPTERS = [GammaBoardSampler, GammaBoardProcessSampler]


def evaluate(batch):
    """Signed values with exact zeros."""
    x = batch.xs_continuous
    values = np.sin(3 * x[:, 0] + 1) * (1 + x.sum(axis=1) ** 2) - 0.25 * batch.xs_discrete[:, -1]
    values[::4] = 0.
    return values


def strata(batch, values):
    """Requested stratum from the draw, actual stratum from the sign: mismatches are masked."""
    return StratumAssignments(((0,), (1,)), batch.xs_discrete[:, 0].astype(np.uint64),
                              (values > 0).astype(np.uint64))


def wire(cls, batch, values):
    """What each adapter receives: raw values, or GammaBoard's weighted values."""
    return values * batch.weights if cls.WEIGHTED_FEEDBACK else values.copy()


def parameters(sampler):
    return {name: tensor.detach().clone() for name, tensor in sampler.orchestrator.module.state_dict().items()}


def build(cls, sampler_settings, graph_settings, *, mapped, stratified=False, **kwargs):
    domain = RectangularDomain((2, 1), 3, strata_dims=1) if stratified else RectangularDomain((1, 2), 3)
    mapping = dict(mapping={"layer_cfgs": [{"kind": "ose"}]}, graph_properties=graph_settings) if mapped else {}
    torch.manual_seed(7)
    return cls(domain=domain, **deepcopy(sampler_settings), **mapping, **kwargs)


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("stratified", [False, True])
def test_weighted_worker_feedback_trains_like_raw_adapter(sampler_settings, graph_settings, mapped, stratified):
    # Cumulative normalization also exposes the convention of the running statistics.
    sampler_settings["orchestrator"]["loss"]["normalize_across_training_steps"] = True
    runs = []
    for cls in ADAPTERS:
        # Each sampler runs alone: both draw from the same global RNG stream.
        sampler = build(cls, sampler_settings, graph_settings, mapped=mapped, stratified=stratified)
        draws = []
        while (batch := sampler.generate(5)) is not GenerationStatus.FINISHED:
            values = evaluate(batch)
            sent = wire(cls, batch, values)
            original = sent.copy()
            sampler.feedback(Feedback(sent, strata(batch, values) if stratified else None))
            np.testing.assert_array_equal(sent, original)
            draws.append(batch)
        assert sampler.pending_mapping_weights == []
        runs.append((sampler, draws))
    (raw, raw_draws), (weighted, weighted_draws) = runs
    q = raw.orchestrator.training_status.generated_probs
    assert (q.max() - q.min()) / q.mean() > 1e-3, "the trained proposal must be nonuniform"
    assert len(raw_draws) == len(weighted_draws) == 4
    for expected, actual in zip(raw_draws, weighted_draws):
        np.testing.assert_array_equal(actual.xs_discrete, expected.xs_discrete)
        np.testing.assert_allclose(actual.xs_continuous, expected.xs_continuous, rtol=1e-10)
        np.testing.assert_allclose(actual.weights, expected.weights, rtol=1e-10)
    raw_status, weighted_status = raw.training_status, weighted.training_status
    np.testing.assert_allclose(weighted_status.loss_history, raw_status.loss_history, rtol=1e-10)
    np.testing.assert_allclose(weighted_status.result.result.abs_result.mean,
                               raw_status.result.result.abs_result.mean, rtol=1e-12)
    torch.testing.assert_close(weighted_status.ingested_weights, raw_status.ingested_weights, rtol=1e-12, atol=0)
    for name, tensor in parameters(raw).items():
        torch.testing.assert_close(parameters(weighted)[name], tensor, rtol=1e-9, atol=1e-12)


def test_worker_target_includes_outer_factors_without_dividing_by_them(sampler_settings, monkeypatch):
    # Keep the window open: only the conversion is checked, not statistics of extreme values.
    sampler_settings["orchestrator"]["training_batch_size"] = 16
    sampler = GammaBoardProcessSampler(domain=RectangularDomain((2,), 3, strata_dims=1), **sampler_settings)
    # Sampler weights are positive. Later factors and the values themselves
    # can carry zeros and signs.
    factors = np.array([1., 1., 2., 1e300, 2.5, .5, 3., 1e-300])

    def coordinate_factors(discrete, continuous, inverse=False):
        return discrete, continuous, factors[:len(continuous)].copy(), np.ones(len(continuous))

    monkeypatch.setattr(sampler, "_apply_mapping", coordinate_factors)
    batch = sampler.generate(8)
    q = sampler.orchestrator.training_status.generated_probs[:8].numpy().copy()
    np.testing.assert_allclose(batch.weights, factors / q, rtol=1e-15)
    values = np.array([3., -2., 5., -.5, 7., 0., 4., 1e10])
    outer = np.linspace(.5, 4., 8)
    outer[0], outer[4] = 0., -outer[4]
    requested = np.array([0, 1] * 4, dtype=np.uint64)
    actual = np.array([0, 0, 1, 1] * 2, dtype=np.uint64)
    sent = values * batch.weights * outer
    original = sent.copy()
    with np.errstate(all="raise"):
        sampler.feedback(Feedback(sent, StratumAssignments(((0,), (1,)), requested, actual)))
    np.testing.assert_array_equal(sent, original)
    ingested = sampler.orchestrator.training_status.ingested_weights[:8].numpy()
    expected = np.where(requested == actual, values * factors * outer, 0.)
    np.testing.assert_allclose(ingested, expected, rtol=1e-14, atol=0)
    assert ingested[0] == 0 and ingested[4] < 0 and 0 < ingested[7] < 1e-280
    assert sampler.pending_mapping_weights == []


@pytest.mark.parametrize("cls, failure", [
    (GammaBoardSampler, "exception"), (GammaBoardProcessSampler, "exception"),
    (GammaBoardProcessSampler, "zero"), (GammaBoardProcessSampler, "negative"),
    (GammaBoardProcessSampler, "infinite"), (GammaBoardProcessSampler, "coordinate"),
])
def test_failed_mapping_does_not_shift_feedback(sampler_settings, graph_settings, monkeypatch, cls, failure):
    sampler = build(cls, sampler_settings, graph_settings, mapped=True)
    first = sampler.generate(2)
    status = sampler.training_status
    recorded = status.num_generated, status.produced_batches, list(sampler.pending_mapping_weights)
    forward = sampler._apply_mapping

    def broken(discrete, continuous):
        if failure == "exception":
            raise ValueError("mapping failed")
        d, x, jac, weight = forward(discrete, continuous)
        if failure == "coordinate":
            x[-1, 0] = np.nan
        else:
            weight[-1] = {"zero": 0., "negative": -1., "infinite": np.inf}[failure]
        return d, x, jac, weight

    with monkeypatch.context() as patch:
        patch.setattr(sampler, "_apply_mapping", broken)
        with pytest.raises(ValueError, match="mapping failed|finite"):
            sampler.generate(5)  # spans two internal chunks
    assert (status.num_generated, status.produced_batches, sampler.pending_mapping_weights) == recorded
    sampler.feedback(Feedback(wire(cls, first, np.ones(2))))
    rest = sampler.generate(6)
    assert len(rest.weights) == 6
    sampler.feedback(Feedback(wire(cls, rest, np.ones(6))))
    np.testing.assert_allclose(status.ingested_weights.numpy(),
                               np.r_[first.weights, rest.weights] * status.generated_probs.numpy(), rtol=1e-13)
    assert status.step == 1 and not sampler.pending_mapping_weights


@pytest.mark.parametrize("cls", ADAPTERS)
def test_invalid_feedback_leaves_training_state_unchanged(sampler_settings, cls):
    sampler_settings["orchestrator"]["use_f64"] = False
    sampler = cls(domain=RectangularDomain((2,), 2), **sampler_settings)
    batch = sampler.generate(3)
    status = sampler.orchestrator.training_status
    buffer = status.ingested_weights.clone()
    # Too many values; targets that overflow the float32 training precision.
    for values in (np.ones(4), np.full(3, 1e300)):
        with pytest.raises(ValueError, match="exceeds|finite"):
            sampler.feedback(Feedback(values))
        assert status.num_ingested == 0
        assert torch.equal(status.ingested_weights.view(torch.int32), buffer.view(torch.int32))
    sampler.feedback(Feedback(wire(cls, batch, evaluate(batch))))
    assert status.num_ingested == 3


def test_full_window_feedback_does_not_retain_caller_memory(sampler_settings):
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), **sampler_settings)
    sampler.generate(8)
    values = np.linspace(1., 2., 8)
    sampler.feedback(Feedback(values))
    sampler.generate(3)
    sampler.feedback(Feedback(np.zeros(3)))
    np.testing.assert_array_equal(values, np.linspace(1., 2., 8))


@pytest.mark.parametrize("mapped", [False, True])
def test_worker_checkpoint_with_outstanding_feedback_resumes_exactly(tmp_path, sampler_settings, graph_settings, mapped):
    sampler_settings["orchestrator"]["training_steps"] = 3
    sampler = build(GammaBoardProcessSampler, sampler_settings, graph_settings, mapped=mapped, stratified=True,
                    save_path=str(tmp_path / "sampler.pt"))

    def send(target, batch):
        values = evaluate(batch)
        target.feedback(Feedback(values * batch.weights, strata(batch, values)))

    send(sampler, sampler.generate(8))
    send(sampler, sampler.generate(2))
    outstanding = sampler.generate(4)
    checkpoint = json.loads(json.dumps(sampler.snapshot()))
    assert checkpoint["weighted_feedback"] is True and checkpoint["pending_mapping_weights"] == []
    sampler.checkpoint_committed(snapshot=checkpoint)
    expected = sampler.generate(2)
    send(sampler, outstanding)
    send(sampler, expected)
    expected_parameters = parameters(sampler)

    restored = GammaBoardProcessSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain)
    assert restored.orchestrator.training_status.num_generated - restored.orchestrator.training_status.num_ingested == 4
    actual = restored.generate(2)
    np.testing.assert_array_equal(actual.weights, expected.weights)
    send(restored, outstanding)
    send(restored, actual)
    for name, tensor in expected_parameters.items():
        torch.testing.assert_close(parameters(restored)[name], tensor, rtol=0, atol=0)
    assert restored.orchestrator.training_status.step == 2


@pytest.mark.parametrize("source,target", [ADAPTERS, ADAPTERS[::-1]])
def test_pending_feedback_restores_only_with_its_convention(tmp_path, sampler_settings, graph_settings, source, target):
    sampler = source(domain=RectangularDomain((2,), 3), mapping={"layer_cfgs": [{"kind": "ose"}]},
                     graph_properties=graph_settings, save_path=str(tmp_path / "source.pt"), **sampler_settings)
    boundary = json.loads(json.dumps(sampler.snapshot()))
    sampler.checkpoint_committed(snapshot=boundary)
    sampler.generate(4)
    pending = json.loads(json.dumps(sampler.snapshot()))
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="4 draws awaiting"):
        target.from_snapshot(snapshot=pending, domain=sampler.domain)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    # Without outstanding draws, both adapters share the training state's convention.
    assert target.from_snapshot(snapshot=boundary, domain=sampler.domain).training_status.num_generated == 0
    stage = target.from_stage(source_state=pending, source_args={}, init_args={}, domain=sampler.domain)
    assert stage.pending_mapping_weights == [] and stage.training_status.num_generated == 0
    tampered = {**pending, "pending_mapping_weights": [1.] * (1 if source.WEIGHTED_FEEDBACK else 3)}
    with pytest.raises(ValueError, match="pending mapping weights"):
        source.from_snapshot(snapshot=tampered, domain=sampler.domain)
    with pytest.raises(TypeError):
        source.from_snapshot(snapshot={k: v for k, v in pending.items() if k != "weighted_feedback"},
                             domain=sampler.domain)


@pytest.mark.parametrize("cls", ADAPTERS)
def test_completed_training_keeps_no_inference_feedback_state(sampler_settings, graph_settings, cls):
    sampler = build(cls, sampler_settings, graph_settings, mapped=True)
    while (batch := sampler.generate(5)) is not GenerationStatus.FINISHED:
        sampler.feedback(Feedback(wire(cls, batch, evaluate(batch))))
    status = sampler.training_status
    assert status.step == 2 and all(np.isfinite(loss) for loss in status.loss_history)
    sampler.orchestrator.enter_inference()
    for _ in range(3):
        batch = sampler.generate(64)
        assert batch.training_remaining is None
        sampler.feedback(Feedback(np.ones(len(batch.weights))))
    assert sampler.pending_mapping_weights == [] and status.generated_probs is None and status.step == 2


def test_worker_entry_point_converts_sdk_feedback(monkeypatch, sampler_settings, graph_settings):
    targets = []
    monkeypatch.setattr(run_sampler, "run_sampler", targets.append)
    run_sampler.main()
    assert targets == [GammaBoardProcessSampler]

    class Dispatch(_SamplerWorker):
        def __init__(self, target):
            # The SDK's ProtocolIo would take over stdout; dispatch callbacks directly.
            self.target, self.sampler, self.codec = target, None, None
            self.sampler_args, self.evaluator_metadata = {}, {}

    worker = Dispatch(targets[0])
    domain = RectangularDomain((2,), 3, strata_dims=1)
    args = {**deepcopy(sampler_settings), "mapping": {"layer_cfgs": [{"kind": "ose"}]},
            "graph_properties": graph_settings}
    assert worker.handle("initialize", {"protocol": PROTOCOL, "role": "sampler", "domain": domain.to_dict(),
                                        "args": args, "initialization": {"kind": "fresh"}})["ok"]
    response = worker.handle("generate", {"max_samples": 8})
    count = response["nr_samples"]
    weights = np.frombuffer(response["__binary__"], dtype="<f8", offset=len(response["__binary__"]) - 8 * count)
    sampler = worker.sampler
    status = sampler.orchestrator.training_status
    discrete, continuous = sampler.orchestrator.module.to_disc_cont(status.generated_samples[:count])
    mapped = sampler.mapping.forward(discrete[:, 1:], continuous)
    factors = mapped.jacobian * mapped.integration_weight
    np.testing.assert_allclose(weights, factors / status.generated_probs[:count].numpy(), rtol=1e-14)
    values = np.linspace(-1., 2., count)
    outer = np.linspace(1., 3., count)
    requested, actual = np.arange(count) % 2, (np.arange(count) // 2) % 2
    binary = (values * weights * outer).astype("<f8").tobytes() + np.concatenate((requested, actual)).astype("<u8").tobytes()
    assert worker.handle("feedback", {"nr_values": count, "stratum_prefixes": [[0], [1]]}, binary) == {"ok": True}
    expected = np.where(requested == actual, values * factors * outer, 0.)
    np.testing.assert_allclose(status.ingested_weights[:count].numpy(), expected, rtol=1e-13, atol=0)
    # The completed window has optimized the proposal.
    assert sampler.pending_mapping_weights == [] and status.step == 1 and count == 8
