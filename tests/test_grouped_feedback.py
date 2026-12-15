"""GammaBoard ``group_mean`` observations and fail-closed feedback.

A ``group_mean`` evaluator packs ``n`` views of a child's ``d`` continuous
coordinates into one draw of ``n * d`` coordinates. The draw keeps a single
weight ``W``, and the worker receives ``W * mean(f_1, ..., f_n)``.
"""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from gammaboard_process import Feedback, GenerationStatus, RectangularDomain, StratumAssignments
from gammaboard_process.protocol import PROTOCOL
from gammaboard_process.runners import _SamplerWorker
from gammaboard_sampler import (GammaBoardProcessSampler, GammaBoardSampler, GammaLoopEvaluatorMetadata,
                                group_mean_views, parse_gammaloop_metadata)
from glnis.core.nn.orchestrator import checked_feedback_values
from glnis.core.parser import MetaDataParser
from glnis.utils.types import RectangularTrainingStatus

ADAPTERS = [GammaBoardSampler, GammaBoardProcessSampler]
VIEWS, VIEW_DIMS = 3, 2
CHILD = {"kind": "gammaloop", "state_folder": "/states/example", "process_id": 1, "integrand_name": "default",
         "momentum_space": False, "coordinate_space": "x_space", "domain_axes": ["x0", "x1"],
         "reject_flagged_rows": True}


def grouped(child=CHILD, views=VIEWS):
    """Metadata exactly as GammaBoard's group_mean evaluator reports it."""
    return {"kind": "group_mean", "views": views, "child": deepcopy(child)}


def view_values(batch, views=VIEWS):
    """A different signed child value per view, with exact zeros."""
    x = batch.xs_continuous.reshape(len(batch.weights), views, -1)
    values = np.sin(3 * x[..., 0] + 1) * (1 + x.sum(axis=-1) ** 2) - .3
    values[::4, 0] = 0.
    return values


def group_mean(batch, views=VIEWS):
    return view_values(batch, views).mean(axis=1)


def wire(cls, batch, values):
    return values * batch.weights if cls.WEIGHTED_FEEDBACK else values.copy()


def parameters(sampler):
    return {name: tensor.detach().clone() for name, tensor in sampler.orchestrator.module.state_dict().items()}


def build(cls, settings, *, views=VIEWS, **kwargs):
    torch.manual_seed(11)
    return cls(domain=RectangularDomain((), views * VIEW_DIMS), evaluator_metadata=grouped(views=views),
               **deepcopy(settings), **kwargs)


def _assert_nested_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual.keys()) == set(expected.keys())
        for k in expected:
            _assert_nested_equal(actual[k], expected[k])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _assert_nested_equal(a, e)
    else:
        assert actual == expected


def state(sampler):
    """Everything feedback may change, copied for exact comparison."""
    status = sampler.orchestrator.training_status
    optimizer = sampler.orchestrator.optimizer
    scheduler = sampler.orchestrator.scheduler
    return {
        "counters": (status.num_generated, status.num_ingested, status.step, status.total_trained_samples),
        "loss_history": list(status.loss_history),
        "ingested": None if status.ingested_weights is None else status.ingested_weights.clone(),
        "result": json.dumps(status.result.to_json_dict(), sort_keys=True),
        "pending": list(sampler.pending_mapping_weights),
        "parameters": parameters(sampler),
        "optimizer": None if optimizer is None else deepcopy(optimizer.state_dict()),
        "scheduler": None if scheduler is None else deepcopy(scheduler.state_dict()),
        "rng": torch.get_rng_state().clone(),
    }


def assert_same_state(actual, expected):
    for key in ("counters", "loss_history", "result", "pending"):
        assert actual[key] == expected[key], key
    if expected["ingested"] is None:
        assert actual["ingested"] is None
    else:
        assert torch.equal(actual["ingested"].view(torch.int64), expected["ingested"].view(torch.int64))
    for name, tensor in expected["parameters"].items():
        torch.testing.assert_close(actual["parameters"][name], tensor, rtol=0, atol=0)
    _assert_nested_equal(actual["optimizer"], expected["optimizer"])
    _assert_nested_equal(actual["scheduler"], expected["scheduler"])
    assert torch.equal(actual["rng"], expected["rng"])


# --- metadata ---------------------------------------------------------------------------------------------


def test_group_mean_wrapping_gammaloop_keeps_child_metadata_and_views():
    assert parse_gammaloop_metadata(CHILD) == GammaLoopEvaluatorMetadata(
        "/states/example", 1, "default", False, "x_space", ["x0", "x1"], views=1)
    metadata = grouped()
    original = deepcopy(metadata)
    parsed = parse_gammaloop_metadata(metadata)
    assert parsed == GammaLoopEvaluatorMetadata("/states/example", 1, "default", False, "x_space",
                                                ["x0", "x1"], views=VIEWS)
    assert metadata == original
    # A GammaBoard group of another child (including opaque default `{}`) is not GammaLoop metadata,
    # but its views are still known.
    for other_child in ({"kind": "unit", "continuous_dims": VIEW_DIMS}, {}, {"state_folder": "/states/example"}):
        wrapped = grouped(other_child)
        assert parse_gammaloop_metadata(wrapped) is None and group_mean_views(wrapped) == VIEWS
    for other in (None, {}, CHILD, {"kind": "unit"}):
        assert group_mean_views(other) is None
    # JSON round trips keep the integer view count.
    assert parse_gammaloop_metadata(json.loads(json.dumps(metadata))).views == VIEWS


@pytest.mark.parametrize("metadata, match", [
    ({"kind": "group_mean", "child": CHILD}, "views"),
    (grouped(views=0), "views"),
    (grouped(views=-2), "views"),
    (grouped(views=True), "views"),
    (grouped(views=2.0), "views"),
    (grouped(views="2"), "views"),
    ({"kind": "group_mean", "views": 2}, "child"),
    ({"kind": "group_mean", "views": 2, "child": "gammaloop"}, "child"),
    (grouped(grouped()), "nested"),
])
def test_malformed_group_mean_metadata_is_refused(metadata, match):
    with pytest.raises(ValueError, match=match):
        parse_gammaloop_metadata(metadata)
    with pytest.raises(ValueError, match=match):
        group_mean_views(metadata)


def test_grouped_gammaloop_graph_mapping_is_refused_before_loading_the_state():
    # The graph describes one view; the native backend is never consulted.
    with pytest.raises(ValueError, match="one view"):
        MetaDataParser(metadata=grouped()).get_graph_properties()
    # A single-view group has the child's coordinates, but its draw is still a group.
    with pytest.raises(ValueError, match="cannot be applied to group_mean"):
        GammaBoardProcessSampler(domain=RectangularDomain((), VIEW_DIMS), evaluator_metadata=grouped(views=1),
                                 mapping={"layer_cfgs": [{"kind": "ose"}]})


@pytest.mark.parametrize("cls", ADAPTERS)
def test_grouped_domain_must_be_the_packed_continuous_domain(sampler_settings, graph_settings, cls):
    sampler = build(cls, sampler_settings)
    assert sampler.views == VIEWS and sampler.mapping is None
    assert sampler.orchestrator_domain.continuous_dims == VIEWS * VIEW_DIMS
    assert not sampler.orchestrator_domain.discrete_cardinalities
    assert cls(domain=RectangularDomain((2,), 3), **deepcopy(sampler_settings)).views == 1
    for domain in (RectangularDomain((), VIEWS * VIEW_DIMS + 1), RectangularDomain((2,), VIEWS * VIEW_DIMS),
                   RectangularDomain((2,), VIEWS * VIEW_DIMS, strata_dims=1)):
        with pytest.raises(ValueError, match="purely continuous"):
            cls(domain=domain, evaluator_metadata=grouped(), **deepcopy(sampler_settings))
    # Explicit graph properties whose width happens to match the packed domain would
    # otherwise treat the three packed views of one loop momentum as one point.
    with pytest.raises(ValueError, match="cannot be applied to group_mean"):
        cls(domain=RectangularDomain((), 3), evaluator_metadata=grouped(views=1),
            mapping={"layer_cfgs": [{"kind": "ose"}]}, graph_properties=graph_settings,
            **deepcopy(sampler_settings))
    with pytest.raises(ValueError, match="views"):
        cls(domain=RectangularDomain((), 6), evaluator_metadata=grouped(views=0), **deepcopy(sampler_settings))


# --- grouped feedback -------------------------------------------------------------------------------------


def test_grouped_worker_feedback_trains_on_the_group_mean(sampler_settings):
    """W * mean(f) from GammaBoard trains exactly as the raw group mean does."""
    sampler_settings["orchestrator"]["loss"]["normalize_across_training_steps"] = True
    runs = []
    for cls in ADAPTERS:
        sampler = build(cls, sampler_settings)
        draws = []
        while (batch := sampler.generate(5)) is not GenerationStatus.FINISHED:
            assert batch.xs_continuous.shape == (len(batch.weights), VIEWS * VIEW_DIMS)
            assert batch.xs_discrete.shape == (len(batch.weights), 0)
            sent = wire(cls, batch, group_mean(batch))
            original = sent.copy()
            sampler.feedback(Feedback(sent))
            np.testing.assert_array_equal(sent, original)
            draws.append(batch)
        runs.append((sampler, draws))
    (raw, raw_draws), (weighted, weighted_draws) = runs
    q = raw.orchestrator.training_status.generated_probs
    assert (q.max() - q.min()) / q.mean() > 1e-3, "the trained proposal must be nonuniform"
    assert len(raw_draws) == len(weighted_draws) == 4
    for expected, actual in zip(raw_draws, weighted_draws):
        np.testing.assert_allclose(actual.xs_continuous, expected.xs_continuous, rtol=1e-10)
        np.testing.assert_allclose(actual.weights, expected.weights, rtol=1e-10)
    np.testing.assert_allclose(weighted.training_status.loss_history, raw.training_status.loss_history, rtol=1e-10)
    torch.testing.assert_close(weighted.training_status.ingested_weights, raw.training_status.ingested_weights,
                               rtol=1e-12, atol=0)
    for name, tensor in parameters(raw).items():
        torch.testing.assert_close(parameters(weighted)[name], tensor, rtol=1e-9, atol=1e-12)


def test_grouped_target_is_the_view_mean_times_outer_factors(sampler_settings):
    sampler_settings["orchestrator"]["training_batch_size"] = 16
    sampler = build(GammaBoardProcessSampler, sampler_settings)
    batch = sampler.generate(8)
    status = sampler.orchestrator.training_status
    q = status.generated_probs[:8].numpy().copy()
    np.testing.assert_allclose(batch.weights, 1 / q, rtol=1e-15)
    views = view_values(batch)
    outer = np.linspace(.5, 4., 8)
    outer[1], outer[5] = 0., -outer[5]
    # GammaBoard applies W once to the group mean, not once per view.
    sent = batch.weights * outer * views.mean(axis=1)
    with np.errstate(all="raise"):
        sampler.feedback(Feedback(sent))
    np.testing.assert_allclose(status.ingested_weights[:8].numpy(), outer * views.mean(axis=1), rtol=1e-13, atol=0)
    # The orchestrator never sees the views separately: one sample per draw.
    assert status.num_ingested == status.num_generated == 8


def test_grouped_worker_protocol_uses_packed_draws(sampler_settings):
    class Dispatch(_SamplerWorker):
        def __init__(self, target):
            # The SDK's ProtocolIo would take over stdout; dispatch callbacks directly.
            self.target, self.sampler, self.codec = target, None, None
            self.sampler_args, self.evaluator_metadata = {}, {}

    worker = Dispatch(GammaBoardProcessSampler)
    domain = RectangularDomain((), VIEWS * VIEW_DIMS)
    assert worker.handle("initialize", {"protocol": PROTOCOL, "role": "sampler", "domain": domain.to_dict(),
                                        "evaluator_metadata": grouped(), "args": deepcopy(sampler_settings),
                                        "initialization": {"kind": "fresh"}})["ok"]
    sampler = worker.sampler
    assert sampler.views == VIEWS
    response = worker.handle("generate", {"max_samples": 8})
    count = response["nr_samples"]
    binary = response["__binary__"]
    assert len(binary) == 8 * count * (VIEWS * VIEW_DIMS + 1)
    continuous = np.frombuffer(binary, dtype="<f8", count=count * VIEWS * VIEW_DIMS).reshape(count, -1)
    weights = np.frombuffer(binary, dtype="<f8", offset=len(binary) - 8 * count)
    status = sampler.orchestrator.training_status
    np.testing.assert_allclose(weights, 1 / status.generated_probs[:count].numpy(), rtol=1e-14)
    views = continuous.reshape(count, VIEWS, VIEW_DIMS)
    means = (views[..., 0] - views[..., 1]).mean(axis=1)
    assert worker.handle("feedback", {"nr_values": count, "stratum_prefixes": None},
                         (weights * means).astype("<f8").tobytes()) == {"ok": True}
    np.testing.assert_allclose(status.ingested_weights[:count].numpy(), means, rtol=1e-13, atol=1e-16)
    assert status.step == 1 and count == 8


def test_grouped_checkpoint_with_outstanding_feedback_resumes_exactly(tmp_path, sampler_settings):
    sampler_settings["orchestrator"]["training_steps"] = 3
    sampler = build(GammaBoardProcessSampler, sampler_settings, save_path=str(tmp_path / "sampler.pt"))

    def send(target, batch):
        target.feedback(Feedback(group_mean(batch) * batch.weights))

    send(sampler, sampler.generate(8))
    send(sampler, sampler.generate(2))
    outstanding = sampler.generate(4)
    checkpoint = json.loads(json.dumps(sampler.snapshot()))
    assert checkpoint["config"]["evaluator_metadata"] == grouped()
    assert checkpoint["weighted_feedback"] is True and checkpoint["pending_mapping_weights"] == []
    sampler.checkpoint_committed(snapshot=checkpoint)
    expected = sampler.generate(2)
    send(sampler, outstanding)
    send(sampler, expected)
    expected_parameters = parameters(sampler)

    # GammaBoard passes the current evaluator metadata to the restored worker.
    restored = GammaBoardProcessSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain,
                                                      evaluator_metadata=grouped())
    assert restored.views == VIEWS
    status = restored.orchestrator.training_status
    assert status.num_generated - status.num_ingested == 4
    actual = restored.generate(2)
    np.testing.assert_array_equal(actual.xs_continuous, expected.xs_continuous)
    np.testing.assert_array_equal(actual.weights, expected.weights)
    send(restored, outstanding)
    send(restored, actual)
    for name, tensor in expected_parameters.items():
        torch.testing.assert_close(parameters(restored)[name], tensor, rtol=0, atol=0)
    assert status.step == 2
    # Metadata that changes group_mean views is refused on exact restore.
    with pytest.raises(ValueError, match="group_mean views"):
        GammaBoardProcessSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain,
                                               evaluator_metadata=grouped(views=4))


def test_grouped_defensive_mixture_scores_whole_draws(sampler_settings):
    """Uniform draws of the packed cube keep W <= 1/e; feedback still trains on mean(f)."""
    fraction = .25
    sampler_settings["module"]["uniform_fraction"] = fraction
    sampler_settings["orchestrator"].update(training_steps=3, training_batch_size=64, max_batch_size=16,
                                            learning_rate=.05)
    sampler = build(GammaBoardProcessSampler, sampler_settings)
    status = sampler.orchestrator.training_status
    weights = []
    while (batch := sampler.generate(24)) is not GenerationStatus.FINISHED:
        start = status.num_generated - len(batch.weights)
        q = status.generated_probs[start:status.num_generated].numpy().copy()
        assert np.isfinite(batch.weights).all() and (batch.weights > 0).all()
        assert np.isfinite(batch.xs_continuous).all()
        assert ((batch.xs_continuous >= 0) & (batch.xs_continuous <= 1)).all()
        # The mixture density of the packed point has the floor e * u, with u = 1.
        assert (batch.weights <= 1 / fraction * (1 + 1e-12)).all()
        np.testing.assert_allclose(batch.weights, 1 / q, rtol=1e-14)
        density = sampler.pdf(batch.xs_discrete, batch.xs_continuous)
        np.testing.assert_allclose(density, q, rtol=1e-10)
        values = group_mean(batch)
        sampler.feedback(Feedback(values * batch.weights))
        if status.num_ingested:
            np.testing.assert_allclose(status.ingested_weights[start:status.num_ingested].numpy(), values,
                                       rtol=1e-13, atol=1e-16)
        weights.append(batch.weights)
    assert status.step == 3
    assert max(w.max() / w.min() for w in weights) > 1 + 1e-6, "the trained proposal must be nonuniform"
    # Outside the packed cube the uniform component does not contribute.
    outside = np.full((1, VIEWS * VIEW_DIMS), .5)
    outside[0, -1] = 1.5
    assert sampler.pdf(np.empty((1, 0), dtype=np.int64), outside)[0] < fraction


# --- fail-closed feedback ---------------------------------------------------------------------------------

BAD_VALUES = [np.nan, np.inf, -np.inf]


def tampered(values, row, bad, strata=None):
    """A feedback object the SDK accepted and that changed afterwards, as direct callers can do."""
    feedback = Feedback(values.copy(), strata)
    feedback.unmasked_values[row] = bad
    return feedback


def test_sdk_refuses_nonfinite_feedback_on_construction():
    for bad in BAD_VALUES:
        with pytest.raises(ValueError, match="finite"):
            Feedback(np.array([1., bad]))


@pytest.mark.parametrize("bad", BAD_VALUES)
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("cls", ADAPTERS)
@pytest.mark.parametrize("mapped", [False, True])
def test_nonfinite_feedback_fails_before_changing_training_state(sampler_settings, graph_settings,
                                                                cls, mapped, masked, bad):
    """The window-completing feedback is the dangerous one: it would start an optimizer step."""
    def make():
        mapping = dict(mapping={"layer_cfgs": [{"kind": "ose"}]}, graph_properties=graph_settings) if mapped else {}
        torch.manual_seed(5)
        return cls(domain=RectangularDomain((2, 1), 3, strata_dims=1), **deepcopy(sampler_settings), **mapping)

    def labels(batch):
        requested = batch.xs_discrete[:, 0].astype(np.uint64)
        # The first row is masked as belonging to another stratum.
        actual = requested.copy()
        actual[0] = 1 - actual[0]
        return StratumAssignments(((0,), (1,)), requested, actual)

    sampler, reference = make(), make()
    for target in (sampler, reference):
        torch.manual_seed(9)  # both draw from the global generator
        first = target.generate(5)
        target.feedback(Feedback(wire(cls, first, np.linspace(-1, 1, 5)), labels(first)))
        batch = target.generate(3)
    values = wire(cls, batch, np.array([.5, -2., 3.]))
    before = state(sampler)
    assert sampler.training_status.num_generated == 8
    with pytest.raises(ValueError, match="nonfinite"):
        sampler.feedback(tampered(values, 0 if masked else 1, bad, labels(batch)))
    assert_same_state(state(sampler), before)
    # The same draw then accepts its valid feedback, exactly as if nothing had happened.
    sampler.feedback(Feedback(values, labels(batch)))
    reference.feedback(Feedback(values, labels(batch)))
    assert sampler.training_status.step == 1
    assert_same_state(state(sampler), state(reference))


@pytest.mark.parametrize("cls", ADAPTERS)
def test_invalid_stratum_labels_and_lengths_fail_before_changing_training_state(sampler_settings, cls):
    sampler = cls(domain=RectangularDomain((2,), 2, strata_dims=1), **deepcopy(sampler_settings))
    batch = sampler.generate(4)
    values = wire(cls, batch, np.array([1., -1., 2., 0.]))
    requested = batch.xs_discrete[:, 0].astype(np.uint64)
    before = state(sampler)
    bad_feedback = []
    for name, labels in (("requested_labels", np.array([0, 1, 2, 0], dtype=np.uint64)),
                         ("actual_labels", np.array([0, 1, 0], dtype=np.uint64)),
                         ("actual_labels", np.array([0., 1., 0., 1.]))):
        feedback = Feedback(values.copy(), StratumAssignments(((0,), (1,)), requested.copy(), requested.copy()))
        setattr(feedback.strata, name, labels)
        bad_feedback.append((feedback, "stratum"))
    bad_feedback.append((Feedback(np.ones(5)), "exceeds"))
    matrix = Feedback(values.copy())
    matrix.unmasked_values = np.ones((2, 2))
    bad_feedback.append((matrix, "one-dimensional"))
    for feedback, match in bad_feedback:
        with pytest.raises(ValueError, match=match):
            sampler.feedback(feedback)
        assert_same_state(state(sampler), before)
    sampler.feedback(Feedback(values, StratumAssignments(((0,), (1,)), requested, requested)))
    assert sampler.training_status.num_ingested == 4


@pytest.mark.parametrize("cls", ADAPTERS)
def test_completed_training_still_refuses_nonfinite_feedback(sampler_settings, cls):
    sampler = cls(domain=RectangularDomain((2,), 2), **deepcopy(sampler_settings))
    while (batch := sampler.generate(8)) is not GenerationStatus.FINISHED:
        sampler.feedback(Feedback(wire(cls, batch, np.ones(len(batch.weights)))))
    before = state(sampler)
    for bad in BAD_VALUES:
        with pytest.raises(ValueError, match="nonfinite"):
            sampler.feedback(tampered(np.ones(3), 2, bad))
    assert_same_state(state(sampler), before)


def test_checked_feedback_values_masks_only_valid_rows():
    requested = np.array([0, 1, 1], dtype=np.uint64)
    actual = np.array([0, 0, 1], dtype=np.uint64)
    feedback = Feedback(np.array([1., 2., 3.]), StratumAssignments(((0,), (1,)), requested, actual))
    np.testing.assert_array_equal(checked_feedback_values(feedback), [1., 0., 3.])
    np.testing.assert_array_equal(checked_feedback_values(Feedback(np.array([-1., 0.]))), [-1., 0.])
    # Masking would hide this failed evaluation as a zero target.
    with pytest.raises(ValueError, match="nonfinite values, first at row 1"):
        checked_feedback_values(tampered(np.array([1., 2., 3.]), 1, np.nan,
                                         StratumAssignments(((0,), (1,)), requested, actual)))


@pytest.mark.parametrize("importance_weighted", [False, True])
@pytest.mark.parametrize("bad", BAD_VALUES)
def test_training_status_refuses_nonfinite_targets_without_changes(importance_weighted, bad):
    status = RectangularTrainingStatus(sample_dim=2, training_batch_size=4, strat_cardinalities=(2,))
    status.add_generation_data(torch.rand(4, 2), torch.full((4,), .5), np.array([[0], [1], [0], [1]]))
    status.add_feedback_data(np.array([1., 2.]), importance_weighted=importance_weighted)
    before = (status.num_ingested, status.ingested_weights.clone(), json.dumps(status.result.to_json_dict()))
    for values in (np.array([bad, 1.]), np.array([1., bad])):
        with pytest.raises(ValueError, match="finite"):
            status.add_feedback_data(values, importance_weighted=importance_weighted)
        assert status.num_ingested == before[0]
        assert torch.equal(status.ingested_weights, before[1])
        assert json.dumps(status.result.to_json_dict()) == before[2]
    status.add_feedback_data(np.array([3., 4.]), importance_weighted=importance_weighted)
    assert status.test_ready_for_training() and status.result.n_points == 4


def test_grouped_restore_rejects_regrouping_and_from_stage_inference_works(tmp_path, sampler_settings):
    settings = deepcopy(sampler_settings)
    settings["save_path"] = str(tmp_path / "train.pt")
    domain = RectangularDomain((), 6)
    sampler = GammaBoardProcessSampler(domain=domain, evaluator_metadata=grouped(views=3), **settings)
    batch = sampler.generate(4)
    snap = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=snap)
    # Same-width regrouping (3x2 -> 2x3) or removing grouping must fail on exact restore.
    for changed in (grouped(views=2), CHILD, {}):
        with pytest.raises(ValueError, match="group_mean views"):
            GammaBoardProcessSampler.from_snapshot(snapshot=snap, domain=domain, evaluator_metadata=changed)
    # Valid grouped from_stage -> fresh inference stage works.
    sampler.feedback(Feedback(wire(GammaBoardProcessSampler, batch, group_mean(batch, views=3))))
    while (b := sampler.generate(8)) is not GenerationStatus.FINISHED:
        sampler.feedback(Feedback(wire(GammaBoardProcessSampler, b, group_mean(b, views=3))))
    final_snap = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=final_snap)
    inf = GammaBoardProcessSampler.from_stage(
        source_state=final_snap, source_args={},
        init_args={"save_path": str(tmp_path / "inf.pt"), "orchestrator": {"training_steps": 0, "seed": 77}},
        domain=domain, evaluator_metadata=grouped(views=3))
    assert inf.views == 3 and inf.training_status.inference
    inf_batch = inf.generate(4)
    assert inf_batch.xs_continuous.shape == (4, 6) and np.isfinite(inf_batch.weights).all()


def test_checked_feedback_rejects_list_labels_and_invalid_prefixes():
    requested = np.array([0, 1], dtype=np.uint64)
    fb = Feedback(np.array([1., 2.]), StratumAssignments(((0,), (1,)), requested.copy(), requested.copy()))
    fb.strata.requested_labels = [0, 1]
    fb.strata.actual_labels = [0, 0]
    with pytest.raises(ValueError, match="numpy integer array"):
        checked_feedback_values(fb)
    for bad_prefixes in ((), ((),), ((-1,), (0,)), ((0,), (0,)), ((1,), (0,))):
        fb2 = Feedback(np.array([1., 2.]), StratumAssignments(((0,), (1,)), requested.copy(), requested.copy()))
        fb2.strata.prefixes = bad_prefixes
        with pytest.raises(ValueError, match="prefixes"):
            checked_feedback_values(fb2)
    if np.finfo(np.longdouble).maxexp > np.finfo(np.float64).maxexp:
        huge = np.array([np.longdouble("1e400"), np.longdouble("1.0")], dtype=np.longdouble)
        assert np.isfinite(huge).all()
        fb3 = Feedback(np.array([1., 2.]))
        fb3.unmasked_values = huge
        with pytest.raises(ValueError, match="nonfinite"):
            checked_feedback_values(fb3)


def test_loss_config_rejects_invalid_stratum_weights():
    from glnis.core.nn.losses import LossConfig
    for bad in (np.nan, "unknown", 42, None):
        with pytest.raises(ValueError, match="stratum weight"):
            LossConfig(stratum_weights=bad)


def test_worker_generate_rolls_back_on_float64_overflow_and_discrete_bounds(sampler_settings):
    sampler = GammaBoardProcessSampler(domain=RectangularDomain((2,), 2), **deepcopy(sampler_settings))
    before = (sampler.training_status.num_generated, sampler.training_status.produced_batches)
    orig = sampler._apply_mapping
    if np.finfo(np.longdouble).maxexp > np.finfo(np.float64).maxexp:
        huge = np.longdouble("1e400")
        assert np.isfinite(huge)
        def overflowing_map(xs_d, xs_c, inverse=False):
            xs_d, xs_c, jac, iw = orig(xs_d, xs_c, inverse=inverse)
            return xs_d, np.full(xs_c.shape, huge, dtype=np.longdouble), jac, iw
        sampler._apply_mapping = overflowing_map
        with pytest.raises(ValueError, match="finite"):
            sampler.generate(4)
        assert (sampler.training_status.num_generated, sampler.training_status.produced_batches) == before

    def bad_discrete_map(xs_d, xs_c, inverse=False):
        xs_d, xs_c, jac, iw = orig(xs_d, xs_c, inverse=inverse)
        return np.full_like(xs_d, 2), xs_c, jac, iw
    sampler._apply_mapping = bad_discrete_map
    with pytest.raises(ValueError, match="discrete"):
        sampler.generate(4)
    assert (sampler.training_status.num_generated, sampler.training_status.produced_batches) == before
