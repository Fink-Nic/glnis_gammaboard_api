"""Training windows own their tensors and preserve exact stratified statistics."""
import json

import numpy as np
import pytest
import torch

from glnis.utils.types import RectangularTrainingStatus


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
