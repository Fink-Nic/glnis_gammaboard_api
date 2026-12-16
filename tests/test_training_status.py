"""Training windows own their tensors; the JSON status keeps progress and exact statistics."""
import json

import numpy as np
import pytest
import torch

from glnis.core.nn.training import Proposal, TrainingStatus, TrainingStrategy, TrainingWindow

CPU = torch.device("cpu")


def strategy(sample_dim, batch_size, strata_dims=0, dtype=torch.float64):
    status = TrainingStatus(strat_cardinalities=(2, 3)[:strata_dims])
    return TrainingStrategy.from_kwargs(status=status, batch_size=batch_size, sample_dim=sample_dim,
                                        strata_dims=strata_dims, device=CPU, dtype=dtype)


def fixed_proposal(samples, probs):
    """Return the next rows of fixed draws; the first ``strata_dims`` columns are discrete."""
    position = [0]

    def sample(count):
        start, position[0] = position[0], position[0] + count
        return samples[start:start + count], probs[start:start + count]
    return Proposal(sample=sample, prob=None, split=lambda x: (x.long(), x), join=None)


@pytest.mark.parametrize("strat_cardinalities", [(), (2,), (2, 3)])
def test_completed_windows_enter_exact_stratified_statistics(strat_cardinalities):
    dims = len(strat_cardinalities)
    training = strategy(max(dims, 1), 4, dims)
    status = training.status
    strata = np.array([[0] * dims, [card - 1 for card in strat_cardinalities]] * 2, dtype=np.float64)
    samples = torch.as_tensor(strata if dims else np.zeros((4, 1)))
    probs = torch.tensor([.5, .25, .5, .25], dtype=torch.float64)
    values = np.array([1., -.3, 2., -.1])
    proposal = fixed_proposal(samples, probs)
    assert training.remaining() == 4
    training.generate(proposal, 3)
    assert not training.add_feedback(values[:2])
    assert status.result.n_points == 0
    training.generate(proposal, 1)
    assert not training.add_feedback(values[2:2])
    assert training.add_feedback(values[2:])
    # Statistics are complete before the optimizer step and use f / g.
    np.testing.assert_array_equal(training.window.estimates(), values / probs.numpy())
    assert status.result.result.result.mean == pytest.approx(np.mean(values / probs.numpy()), rel=1e-15)
    for stratum, result in status.result.iter_strata():
        mask = np.all(strata == np.array(stratum), axis=1) if dims else np.ones(4, dtype=bool)
        assert result.n_points == (mask.sum() if dims else 0)
    training.finish_window(.5)
    assert training.window is None and status.step == 1 and status.total_trained_samples == 4
    snapshot = status.to_json_dict()
    assert set(snapshot) == {"strat_cardinalities", "step", "total_trained_samples", "last_loss",
                             "loss_history", "result", "inference"}
    restored = TrainingStatus.from_json_dict(json.loads(json.dumps(snapshot)))
    assert restored.to_json_dict() == snapshot
    assert restored.strat_cardinalities == strat_cardinalities


def test_training_status_rejects_window_fields():
    snapshot = TrainingStatus().to_json_dict()
    with pytest.raises(TypeError, match="num_generated"):
        TrainingStatus.from_json_dict({**snapshot, "num_generated": 3})


@pytest.mark.parametrize("sizes", [[4], [1, 3]])
def test_training_windows_own_generated_tensors(sizes):
    window = TrainingWindow.allocate(4, 2, 1, CPU, torch.float64)
    sample_storage, density_storage = window.samples.data_ptr(), window.densities.data_ptr()
    for size in sizes:
        samples, densities, strata = torch.ones(size, 2), torch.full((size,), 0.5), np.ones((size, 1), np.int64)
        window.add_generation(samples, densities, strata)
        samples.zero_()
        densities.zero_()
        strata.fill(0)
    torch.testing.assert_close(window.samples, torch.ones(4, 2, dtype=torch.float64))
    torch.testing.assert_close(window.densities, torch.full((4,), 0.5, dtype=torch.float64))
    np.testing.assert_array_equal(window.strata, np.ones((4, 1), np.uint64))
    assert window.samples.data_ptr() == sample_storage
    assert window.densities.data_ptr() == density_storage


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_partial_window_state_roundtrip(dtype):
    window = TrainingWindow.allocate(4, 2, 1, CPU, torch.float64, proposal_densities=True)
    window.add_generation(torch.rand(3, 2, dtype=torch.float64), torch.full((3,), .5, dtype=torch.float64),
                          np.array([[0], [1], [1]]), proposal_densities=torch.full((3,), .25, dtype=torch.float64))
    window.add_feedback(np.array([1., 2.]))
    restored = TrainingWindow.from_state_dict(window.state_dict(), CPU, dtype)
    assert (restored.num_generated, restored.num_ingested, len(restored)) == (3, 2, 4)
    assert restored.samples.dtype == restored.values.dtype == restored.proposal_densities.dtype == dtype
    assert restored.strata.dtype == np.uint64
    torch.testing.assert_close(restored.samples[:3], window.samples[:3].to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(restored.values[:2], window.values[:2].to(dtype), rtol=0, atol=0)
    np.testing.assert_array_equal(restored.strata[:3], window.strata[:3])


@pytest.mark.parametrize("call, message", [
    (lambda w: w.add_generation(torch.ones(5, 2), torch.ones(5), np.zeros((5, 1))), "exceeds"),
    (lambda w: w.add_generation(torch.ones(2, 3), torch.ones(2), np.zeros((2, 1))), "shapes"),
    (lambda w: w.add_generation(torch.ones(2, 2), torch.ones(2)), "strata"),
    (lambda w: w.add_generation(torch.ones(2, 2), torch.ones(2), np.zeros((2, 1)), torch.ones(2)), "proposal"),
    (lambda w: w.add_feedback(np.ones(1)), "feedback exceeds"),
])
def test_training_windows_reject_inconsistent_data(call, message):
    with pytest.raises(ValueError, match=message):
        call(TrainingWindow.allocate(4, 2, 1, CPU, torch.float64))


def test_feedback_without_generation_is_rejected():
    training = strategy(1, 4)
    assert not training.add_feedback(np.empty(0))
    with pytest.raises(ValueError, match="feedback exceeds"):
        training.add_feedback(np.ones(1))
