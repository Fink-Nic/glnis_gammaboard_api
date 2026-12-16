"""Training windows own their tensors and preserve exact stratified statistics."""
import json

import numpy as np
import pytest
import torch

from gammaboard_process import Feedback, GenerationStatus, RectangularDomain
from gammaboard_sampler import GammaBoardProcessSampler
from glnis.utils.types import RectangularTrainingStatus, SinglePhaseResult


@pytest.mark.parametrize("strat_cardinalities", [(), (2,), (2, 3)])
def test_training_statistics_and_numpy_strata_roundtrip_exactly(strat_cardinalities):
    status = RectangularTrainingStatus(3, 4, strat_cardinalities=strat_cardinalities)
    strata = np.array([[0] * len(strat_cardinalities), [card - 1 for card in strat_cardinalities]] * 2,
                      dtype=np.uint64) if strat_cardinalities else None
    expected = None if strata is None else strata.copy()
    status.add_generation_data(torch.ones(4, 3), torch.tensor([.5, .25, .5, .25]), strata)
    if strata is not None:
        strata.fill(0)
        np.testing.assert_array_equal(status.generated_strata, expected)
    status.add_feedback_data(np.array([1., -.3, 2., -.1]))
    snapshot = status.to_json_dict()
    restored = RectangularTrainingStatus.from_json_dict(json.loads(json.dumps(snapshot)))
    assert restored.to_json_dict() == snapshot
    assert restored.strat_cardinalities == strat_cardinalities
    if expected is not None:
        assert restored.generated_strata.dtype == np.uint64
        np.testing.assert_array_equal(restored.generated_strata, expected)


@pytest.mark.parametrize("sizes", [[4], [1, 3]])
def test_training_buffers_own_generated_tensors(sizes):
    status = RectangularTrainingStatus(2, 4)
    sample_storage, prob_storage = status.generated_samples.data_ptr(), status.generated_probs.data_ptr()
    for size in sizes:
        samples, probs = torch.ones(size, 2), torch.full((size,), 0.5)
        status.add_generation_data(samples, probs)
        samples.zero_()
        probs.zero_()
    torch.testing.assert_close(status.generated_samples, torch.ones(4, 2))
    torch.testing.assert_close(status.generated_probs, torch.full((4,), 0.5))
    assert status.generated_samples.data_ptr() == sample_storage
    assert status.generated_probs.data_ptr() == prob_storage


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_unfilled_training_rows_are_json_safe_and_resume(monkeypatch, dtype):
    """Allocations may recycle memory holding NaN; a snapshot contains complete buffers."""
    empty = torch.empty
    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", lambda *args, **kwargs: empty(*args, **kwargs).fill_(torch.nan))
        patch.setattr(np, "empty", lambda shape, dtype: np.full(shape, np.iinfo(dtype).max, dtype))
        status = RectangularTrainingStatus(2, 6, strat_cardinalities=(2,))
    status.to(torch.device("cpu"), dtype)

    def roundtrip():
        restored = RectangularTrainingStatus.from_json_dict(json.loads(json.dumps(status.to_json_dict(), allow_nan=False)))
        restored.to(torch.device("cpu"), dtype)
        for name in ("generated_samples", "generated_probs", "ingested_weights"):
            assert not getattr(restored, name)[status.num_generated:].any(), name
        assert not restored.generated_strata[status.num_generated:].any()
        return restored

    roundtrip()
    status.add_generation_data(torch.full((4, 2), .5), torch.tensor([.5, 1., 2., 4.]), np.array([[0], [1], [1], [0]]))
    status.add_feedback_data(np.array([1., 2.]))
    restored = roundtrip()
    for target in (status, restored):
        target.add_generation_data(torch.full((2, 2), .25), torch.tensor([1., 2.]), np.array([[1], [1]]))
        target.add_feedback_data(np.array([3., 4., 5., 6.]))
        assert target.test_ready_for_training()
    assert restored.to_json_dict() == status.to_json_dict()


@pytest.mark.parametrize("size", [8, 1000])
def test_activation_snapshot_survives_the_strict_sdk_encoder(tmp_path, sampler_settings, size):
    sampler_settings["orchestrator"]["training_batch_size"] = size
    poison = [torch.full(shape, torch.nan) for shape in ((size,), (size, 3)) for _ in range(256)]
    del poison
    sampler = GammaBoardProcessSampler(domain=RectangularDomain((2,), 2, strata_dims=1),
                                       save_path=str(tmp_path / "sampler.pt"), **sampler_settings)
    json.dumps(sampler.snapshot(), allow_nan=False)
    sampler.generate(3)
    json.dumps(sampler.snapshot(), allow_nan=False)


def window(dtype, probs, *, strata=None):
    status = RectangularTrainingStatus(1, len(probs), strat_cardinalities=() if strata is None else (2,))
    status.to(torch.device("cpu"), dtype)
    status.add_generation_data(torch.zeros((len(probs), 1), dtype=dtype), torch.tensor(probs, dtype=dtype),
                               None if strata is None else np.array(strata)[:, None])
    return status


def test_float32_window_statistics_hold_values_whose_squares_overflow():
    strata, probs = np.array([0, 0, 1, 1]), [.5, 1., 2., 4.]
    status = window(torch.float32, probs, strata=strata)
    values = np.array([3e19, -1.5, 2., -8.])
    with np.errstate(all="raise"):
        status.add_feedback_data(values)
    exact = values.astype(np.float32).astype(np.float64) / probs
    for result, rows in ((status.result.result, slice(None)), *((res, strata == key[0]) for key, res in status.result.iter_strata())):
        for actual, data in ((result.result, exact[rows]), (result.abs_result, np.abs(exact[rows]))):
            assert actual == SinglePhaseResult.from_values(data)
            assert np.isfinite(actual._m2) and actual.std == pytest.approx(np.std(data, ddof=1), rel=1e-12)
    assert status.result.result.abs_result._m2 > torch.finfo(torch.float32).max
    # The other stratum keeps its own small variance instead of inheriting the overflow.
    assert status.result._strat_dict[(1,)].abs_result.std == pytest.approx(np.std([1., 2.], ddof=1))


@pytest.mark.parametrize("dtype,target,prob", [
    (torch.float64, 1e170, 1e-10),    # finite, but its square is not: previously an OverflowError
    (torch.float64, -1e154, .5),
    (torch.float64, 1e300, 1e-20),    # the weighted value itself overflows
    (torch.float32, 1e30, 1e-20),     # finite only outside the training precision
])
@pytest.mark.parametrize("sizes", [[4], [1, 3], [3, 1]])
@pytest.mark.parametrize("importance_weighted", [False, True])
def test_window_with_unrepresentable_statistics_is_refused_atomically(dtype, target, prob, sizes, importance_weighted):
    status = window(dtype, [prob, .5, 1., 2.], strata=[0, 1, 0, 1])
    q = status.generated_probs.double().numpy()
    values = np.array([target, 1., 1., 1.])
    if importance_weighted:
        with np.errstate(over="ignore"):
            values = np.nan_to_num(values / q)    # the largest float64 stands in for an overflowing W * f
    # GammaBoard delivers whole draws: only the last one completes the window.
    consumed = 0
    for size in sizes[:-1]:
        status.add_feedback_data(values[consumed:consumed + size], importance_weighted=importance_weighted)
        consumed += size
    before = status.to_json_dict()
    for _ in range(2):
        with np.errstate(all="raise"), pytest.raises(ValueError, match="sample 0|finite"):
            status.add_feedback_data(values[consumed:], importance_weighted=importance_weighted)
        assert status.to_json_dict() == before
        assert status.num_ingested == consumed and not status.test_ready_for_training()
    if consumed == 0:
        status.add_feedback_data(np.ones(4))
        assert status.test_ready_for_training() and status.result.n_points == 4


def test_largest_accepted_values_cannot_break_later_windows():
    status = window(torch.float64, [1.] * 4)
    limit = 2. ** -40 * np.sqrt(np.finfo(float).max)
    with np.errstate(all="raise"):
        for values in ([limit, -limit, limit, -limit], [0.] * 4, [limit] * 4, [1.] * 4):
            # Stand in for a long run: the accumulated count multiplies squared differences.
            status.result.result.result._n = status.result.result.abs_result._n = 2 ** 50
            status.add_feedback_data(np.array(values))
            assert all(np.isfinite([r.mean, r._m2, r.std]).all()
                       for r in (status.result.result.result, status.result.result.abs_result))
            status.finish_step(0.)
            status.add_generation_data(torch.zeros(4, 1), torch.ones(4))
    with pytest.raises(ValueError, match="sample 2"):
        status.add_feedback_data(np.array([1., 1., 1.001 * limit, 1.]))


def test_refused_window_keeps_the_sampler_usable(sampler_settings):
    sampler = GammaBoardProcessSampler(domain=RectangularDomain((2,), 2), **sampler_settings)
    first, second = sampler.generate(5), sampler.generate(5)
    sampler.feedback(Feedback(first.weights))
    values = np.ones(3)
    values[1] = 1e160
    with pytest.raises(ValueError, match="sample 6"):
        sampler.feedback(Feedback(values))
    status = sampler.training_status
    assert (status.num_generated, status.num_ingested, status.step, status.loss_history) == (8, 5, 0, [])
    assert sampler.generate(1) is GenerationStatus.WAITING
    sampler.feedback(Feedback(second.weights))
    assert status.step == 1 and np.isfinite(status.last_loss)
    assert status.result.n_points == 8 and status.result.result.abs_result.mean == pytest.approx(
        np.concatenate([first.weights, second.weights]).mean())


@pytest.mark.parametrize("stratum_weights", ["variance", "mass", "uniform"])
def test_float32_outlier_does_not_stop_later_stratified_training(sampler_settings, stratum_weights):
    sampler_settings["orchestrator"].update(
        use_f64=False, training_steps=5, training_batch_size=16, learning_rate=.01, scheduler=None,
        loss={"kind": "kl_divergence", "stratified": True, "stratum_weights": stratum_weights})
    sampler = GammaBoardProcessSampler(domain=RectangularDomain((2,), 2, strata_dims=1), **sampler_settings)
    orchestrator = sampler.orchestrator

    def flat():
        return torch.cat([p.detach().flatten().clone() for p in orchestrator.module.parameters()])

    for step in range(4):
        before, batch = flat(), sampler.generate(16)
        values = 1 + batch.xs_continuous[:, 0] + batch.xs_discrete[:, 0]
        if step == 0:
            values[3] = 3e19
        sampler.feedback(Feedback(values * batch.weights))
        assert np.isfinite(sampler.training_status.last_loss)
        assert (flat() - before).abs().max() > 1e-3
        # A finite gradient whose square overflows would freeze its parameter for good.
        assert all(torch.isfinite(moments["exp_avg_sq"]).all() for moments in orchestrator.optimizer.state.values())
    assert sampler.training_status.result.result.abs_result.std > 1e18


def test_gradient_whose_square_overflows_skips_one_step_only(sampler_settings):
    sampler_settings["orchestrator"]["use_f64"] = False
    sampler = GammaBoardProcessSampler(domain=RectangularDomain((2,), 2), **sampler_settings)
    orchestrator = sampler.orchestrator
    loss = orchestrator.loss_function
    orchestrator.loss_function = lambda status, q: 1e25 * loss(status, q)
    batch = sampler.generate(8)
    with pytest.warns(RuntimeWarning, match="nonfinite batch gradients"):
        sampler.feedback(Feedback((1 + batch.xs_continuous[:, 0]) * batch.weights))
    assert orchestrator.training_status.loss_history == [None] and not orchestrator.optimizer.state
    orchestrator.loss_function = loss
    before = [p.detach().clone() for p in orchestrator.module.parameters()]
    batch = sampler.generate(8)
    sampler.feedback(Feedback((1 + batch.xs_continuous[:, 0]) * batch.weights))
    assert np.isfinite(sampler.training_status.last_loss)
    assert any(not torch.equal(p, old) for p, old in zip(orchestrator.module.parameters(), before))
