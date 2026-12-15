"""Strata declared by nested discrete domains train like the equivalent flat layout."""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from gammaboard_process import (DiscreteAxisRole, DiscreteDomain, Domain, DomainBranch, Feedback, GenerationStatus,
                                RectangularDomain, StratumAssignments)
from gammaboard_process.protocol import PROTOCOL
from gammaboard_process.runners import _SamplerWorker
from gammaboard_sampler import GammaBoardProcessSampler, GammaBoardSampler

ADAPTERS = [GammaBoardSampler, GammaBoardProcessSampler]
STRATUM, INTEGRAND = DiscreteAxisRole.STRATUM, DiscreteAxisRole.INTEGRAND


def nest(flat, levels):
    """The same layout with its first ``levels`` axes as discrete branches around a rectangular remainder."""
    if levels == 0:
        return flat
    cardinality, *rest = flat.discrete_cardinalities
    inner = nest(RectangularDomain(tuple(rest), flat.continuous_dims, max(flat.strata_dims - 1, 0)), levels - 1)
    return DiscreteDomain(tuple(DomainBranch(i, inner) for i in range(cardinality)),
                          STRATUM if flat.strata_dims else INTEGRAND)


def build(cls, domain, settings, graph_settings=None, **kwargs):
    mapping = {} if graph_settings is None else dict(mapping={"layer_cfgs": [{"kind": "ose"}]},
                                                     graph_properties=deepcopy(graph_settings))
    return cls(domain=domain, **deepcopy(settings), **mapping, **kwargs)


def send(sampler, batch, strata_dims):
    """Signed values with exact zeros; every third sample belongs to another stratum and is masked."""
    x = batch.xs_continuous
    values = np.sin(3 * x[:, 0] + 1) * (1 + x.sum(axis=1) ** 2) - .25 * batch.xs_discrete[:, 0]
    values[::5] = 0.
    cardinalities = sampler.discrete_cardinalities[:strata_dims]
    actual = batch.xs_discrete[:, :strata_dims].copy()
    actual[1::3, 0] = (actual[1::3, 0] + 1) % cardinalities[0]
    labels = [np.ravel_multi_index(rows.T, cardinalities).astype(np.uint64)
              for rows in (batch.xs_discrete[:, :strata_dims], actual)]
    wire = values * batch.weights if sampler.WEIGHTED_FEEDBACK else values
    sampler.feedback(Feedback(wire, StratumAssignments(tuple(np.ndindex(*cardinalities)), *labels)))


def finish_training(sampler, strata_dims):
    draws = []
    while (batch := sampler.generate(7)) is not GenerationStatus.FINISHED:
        send(sampler, batch, strata_dims)
        draws.append(batch)
    return draws


def assert_same_draws(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a.xs_discrete, b.xs_discrete)
        np.testing.assert_array_equal(a.xs_continuous, b.xs_continuous)
        np.testing.assert_array_equal(a.weights, b.weights)


def assert_same_proposal(actual, expected):
    expected = expected.orchestrator.module.state_dict()
    for name, tensor in actual.orchestrator.module.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)


@pytest.fixture
def settings(sampler_settings):
    sampler_settings["orchestrator"].update(seed=11, training_batch_size=24, max_batch_size=10, training_steps=3)
    return sampler_settings


@pytest.mark.parametrize("cardinalities, strata_dims, strata", [
    ((2, 1), 1, (2,)),           # a sign stratum around one graph
    ((1, 2, 3, 1), 3, (2, 3)),   # singletons before, between and after sampled axes
    ((2, 1, 3), 2, (2,)),        # the second stratum axis is a singleton, the next sampled axis is not a stratum
    ((1, 1, 2), 2, ()),          # only singleton strata
    ((2, 3), 0, ()),             # no strata
])
@pytest.mark.parametrize("mapped", [False, True])
def test_every_nesting_of_a_layout_has_the_same_internal_domain(
        sampler_settings, graph_settings, cardinalities, strata_dims, strata, mapped):
    flat = RectangularDomain(cardinalities, 3, strata_dims)
    internal = RectangularDomain(tuple(n for n in cardinalities if n > 1) + (2,) * mapped, 3, len(strata))
    for levels in range(len(cardinalities) + 1):
        domain = Domain.from_dict(json.loads(json.dumps(nest(flat, levels).to_dict())))
        assert domain.stratum_prefixes() == flat.stratum_prefixes()
        sampler = build(GammaBoardSampler, domain, sampler_settings, graph_settings if mapped else None)
        assert sampler.orchestrator_domain == internal
        assert sampler.training_status.strat_cardinalities == strata
        assert sampler.discrete_cardinalities == list(cardinalities)


@pytest.mark.parametrize("branches, message", [
    # The shapes agree in every case below; only the number of stratum axes can differ.
    ([(0, RectangularDomain((2,), 1, 1)), (1, RectangularDomain((2,), 1, 0))], r"same number.*\[0, 1\]"),
    ([(0, nest(RectangularDomain((2,), 1, 1), 1)), (1, nest(RectangularDomain((2,), 1, 0), 1))], "same number"),
    ([(0, nest(RectangularDomain((1,), 1, 1), 1)), (1, RectangularDomain((1,), 1, 0))], "same number"),
    ([(1, RectangularDomain((2,), 1, 1)), (2, RectangularDomain((2,), 1, 1))], "contiguous"),
    ([(0, RectangularDomain((2,), 1, 1)), (1, RectangularDomain((3,), 1, 1))], "inhomogeneous"),
])
def test_branches_without_a_common_layout_are_refused(sampler_settings, branches, message):
    domain = DiscreteDomain(tuple(DomainBranch(*branch) for branch in branches), STRATUM)
    domain.validate()
    with pytest.raises(ValueError, match=message):
        GammaBoardSampler(domain=domain, **sampler_settings)


@pytest.mark.parametrize("cls", ADAPTERS)
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("cardinalities, strata_dims, levels", [((2, 1), 1, 2), ((2, 1, 2), 3, 1)])
def test_nested_training_queries_and_stages_match_flat_layout(
        tmp_path, settings, graph_settings, cls, mapped, cardinalities, strata_dims, levels):
    flat = RectangularDomain(cardinalities, 3, strata_dims)
    prefixes = [dict(enumerate(prefix)) for prefix in flat.stratum_prefixes()]
    queries = [*prefixes, {}, {1: 0}, {0: 1}, {0: 2}, {1: 1}]
    losses = {}
    for stratified in (False, True):
        settings["orchestrator"]["loss"] = {"kind": "kl_divergence", "stratified": stratified,
                                            "stratum_weights": "mass"}
        runs = []
        # All samplers draw from one global generator: finish one layout before the other.
        for name, domain in (("flat", flat), ("nested", nest(flat, levels))):
            sampler = build(cls, domain, settings, graph_settings if mapped else None,
                            save_path=str(tmp_path / f"{name}-{stratified}.pt"))
            draws = finish_training(sampler, strata_dims)
            # Covers buffers, strata, per-stratum statistics and losses.
            statuses = [sampler.training_status.to_json_dict()]
            density = sampler.pdf(draws[-1].xs_discrete, draws[-1].xs_continuous)
            masses = sampler.discrete_mass(queries)
            stage = cls.from_stage(source_state=json.loads(json.dumps(sampler.snapshot())), source_args={},
                                   init_args={}, domain=domain)
            assert_same_proposal(stage, sampler)
            status = stage.training_status
            assert status.num_generated == status.step == status.result.n_points == 0
            assert not status.generated_strata.any() and not stage.pending_mapping_weights
            assert all(result.n_points == 0 for _, result in status.result.iter_strata())
            draws += finish_training(stage, strata_dims)
            statuses.append(status.to_json_dict())
            stage.orchestrator.enter_inference()
            assert status.generated_strata is None
            runs.append((sampler, stage, draws, statuses, density, masses))
        expected, actual = runs
        assert_same_proposal(actual[0], expected[0])
        assert_same_proposal(actual[1], expected[1])
        assert_same_draws(actual[2], expected[2])
        assert actual[3] == expected[3]
        np.testing.assert_array_equal(actual[4], expected[4])
        assert actual[5] == expected[5]
        np.testing.assert_allclose(sum(masses[:len(prefixes)]), 1, rtol=1e-12)
        assert masses[-2:] == [0., 0.]
        assert len(actual[3][0]["result"]["strata_results"]) == len(prefixes)
        losses[stratified] = actual[3][0]["loss_history"]
    assert losses[True][0] != losses[False][0], "the stratified objective must differ from the joint one"


@pytest.mark.parametrize("cls", ADAPTERS)
@pytest.mark.parametrize("mapped", [False, True])
def test_checkpoint_with_pending_nested_strata_resumes_exactly(tmp_path, settings, graph_settings, cls, mapped):
    settings["orchestrator"]["loss"].update(stratified=True, normalize_across_training_steps=True)
    sampler = build(cls, nest(RectangularDomain((2, 1), 3, 1), 2), settings, graph_settings if mapped else None,
                    save_path=str(tmp_path / "sampler.pt"))
    for size in (24, 7):
        while size:
            send(sampler, batch := sampler.generate(size), 1)
            size -= len(batch.weights)
    pending = sampler.generate(9)
    checkpoint = json.loads(json.dumps(sampler.snapshot()))
    sampler.checkpoint_committed(snapshot=checkpoint)
    restored = []
    for target in (sampler, None):
        # Restoring sets the global generator, so each run continues alone.
        target = target or cls.from_snapshot(snapshot=checkpoint, domain=sampler.domain)
        np.testing.assert_array_equal(target.training_status.generated_strata[7:16, 0], pending.xs_discrete[:, 0])
        send(target, pending, 1)
        restored.append((target, finish_training(target, 1)))
    (expected, expected_draws), (actual, draws) = restored
    assert actual.training_status.step == 3
    assert_same_draws(draws, expected_draws)
    assert_same_proposal(actual, expected)
    assert actual.training_status.to_json_dict() == expected.training_status.to_json_dict()


def without_strata(checkpoint):
    """The metadata written for nested domains before their strata reached the orchestrator."""
    checkpoint = json.loads(json.dumps(checkpoint))
    status = checkpoint["orchestrator_snapshot"]["training_status"]
    status.pop("generated_strata", None)
    status.update(strat_cardinalities=[], _strat_dim=0)
    status["result"].update(strat_cardinalities=[], strata_results={})
    return checkpoint


@pytest.mark.parametrize("cls", ADAPTERS)
@pytest.mark.parametrize("stratified", [False, True])
@pytest.mark.parametrize("draws", [0, 5, 29])
def test_training_checkpoint_without_its_strata_is_refused_but_hands_over_its_proposal(
        tmp_path, settings, cls, stratified, draws):
    settings["orchestrator"]["loss"]["stratified"] = stratified
    sampler = build(cls, nest(RectangularDomain((2, 1), 3, 1), 2), settings, save_path=str(tmp_path / "sampler.pt"))
    if draws > 24:
        send(sampler, sampler.generate(24), 1)
    if draws:
        sampler.generate(draws % 24)
    checkpoint = without_strata(sampler.snapshot())
    files = {path: path.read_bytes() for path in tmp_path.iterdir()}
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match=r"stratum cardinalities \[\].*\[2\].*from_stage"):
        cls.from_snapshot(snapshot=checkpoint, domain=sampler.domain)
    assert torch.equal(torch.get_rng_state(), rng)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == files

    stage = cls.from_stage(source_state=checkpoint, source_args={}, init_args={}, domain=sampler.domain)
    assert_same_proposal(stage, sampler)
    assert stage.training_status.strat_cardinalities == (2,)
    assert stage.training_status.num_generated == 0 and not stage.training_status.generated_strata.any()
    finish_training(stage, 1)
    assert len(stage.training_status.result._strat_dict) == 2


@pytest.mark.parametrize("training_steps", [3, 0])
def test_frozen_checkpoint_without_its_strata_still_resumes(tmp_path, settings, training_steps):
    """Completed training and inference cannot train on the missing strata."""
    settings["orchestrator"]["training_steps"] = training_steps
    sampler = build(GammaBoardProcessSampler, nest(RectangularDomain((2, 1), 3, 1), 2), settings,
                    save_path=str(tmp_path / "sampler.pt"))
    if training_steps:
        finish_training(sampler, 1)
    checkpoint = without_strata(sampler.snapshot())
    expected = sampler.generate(8)
    actual = GammaBoardProcessSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain).generate(8)
    if training_steps:
        assert actual is expected is GenerationStatus.FINISHED
    else:
        assert_same_draws([actual], [expected])


def test_worker_trains_nested_strata_without_listing_them_per_draw(monkeypatch, settings):
    class Dispatch(_SamplerWorker):
        def __init__(self):
            # The SDK's ProtocolIo would take over stdout; dispatch callbacks directly.
            self.target, self.sampler, self.codec = GammaBoardProcessSampler, None, None
            self.sampler_args, self.evaluator_metadata = {}, {}

    def unexpected(domain):
        raise AssertionError("stratum prefixes were listed")

    domain = nest(RectangularDomain((2, 1), 3, 1), 2)
    settings["orchestrator"]["loss"]["stratified"] = True
    monkeypatch.setattr(Domain, "stratum_prefixes", unexpected)
    worker = Dispatch()
    worker.handle("initialize", {"protocol": PROTOCOL, "role": "sampler", "domain": domain.to_dict(),
                                 "args": settings, "initialization": {"kind": "fresh"}})
    response = worker.handle("generate", {"max_samples": 24})
    count = response["nr_samples"]
    discrete = np.frombuffer(response["__binary__"], dtype="<i8", count=2 * count).reshape(count, 2)
    weights = np.frombuffer(response["__binary__"], dtype="<f8", offset=len(response["__binary__"]) - 8 * count)
    values = np.linspace(-1., 2., count)
    requested, actual = discrete[:, 0], (values > 0).astype(np.int64)
    binary = (values * weights).astype("<f8").tobytes() + np.r_[requested, actual].astype("<u8").tobytes()
    status = worker.sampler.training_status
    q = status.generated_probs.numpy().copy()
    worker.handle("feedback", {"nr_values": count, "stratum_prefixes": [[0], [1]]}, binary)
    assert count == 24 and status.step == 1
    np.testing.assert_allclose(status.ingested_weights.numpy(), np.where(requested == actual, values, 0.), rtol=1e-13)
    for stratum in (0, 1):
        selected = requested == stratum
        result = status.result._strat_dict[stratum,]
        assert result.n_points == selected.sum() > 1
        np.testing.assert_allclose(result.result.mean, np.mean((np.where(actual == stratum, values, 0.) / q)[selected]),
                                   rtol=1e-12)
    saved = {"fixed_dims": [{"dim": 0, "value": 0}]}, {"fixed_dims": [{"dim": 0, "value": 1}]}
    np.testing.assert_allclose(sum(worker.handle("discrete_mass", {"subspaces": list(saved)})["values"]), 1, rtol=1e-12)
