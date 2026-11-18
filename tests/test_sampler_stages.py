"""Fresh stages reuse proposal parameters and reset training state."""
from copy import deepcopy

import pytest
import torch

from gammaboard_process import Feedback, RectangularDomain
from gammaboard_sampler import GammaBoardSampler


@pytest.mark.parametrize("trained", [False, True])
@pytest.mark.parametrize("new_training_steps", [0, 1])
def test_stage_keeps_proposal_and_resets_training(tmp_path, sampler_settings, graph_settings, trained, new_training_steps):
    sampler_settings.update(mapping={"layer_cfgs": [{"kind": "spherical"}]}, graph_properties=graph_settings)
    source = GammaBoardSampler(domain=RectangularDomain((2,), 3), save_path=str(tmp_path / "source.pt"), **sampler_settings)
    if trained:
        batch = source.generate(8)
        source.feedback(Feedback(1 + batch.xs_continuous.sum(axis=1) + batch.xs_discrete.sum(axis=1)))
    source.generate(3)
    snapshot = source.snapshot()
    source.checkpoint_committed(snapshot=snapshot)
    expected = deepcopy(source.orchestrator.module.state_dict())
    stage = GammaBoardSampler.from_stage(source_state=snapshot, source_args=sampler_settings,
                                         init_args={"save_path": str(tmp_path / "stage.pt"), "orchestrator": {
                                             "training_steps": new_training_steps, "training_batch_size": 6,
                                             "learning_rate": .02, "loss": {"kind": "variance"},
                                             "scheduler": {"kind": "step", "step_size": 1, "gamma": .5},
                                         }}, domain=source.domain)
    for name, tensor in expected.items():
        torch.testing.assert_close(stage.orchestrator.module.state_dict()[name], tensor, rtol=0, atol=0)
    status = stage.orchestrator.training_status
    assert status.step == status.num_generated == status.num_ingested == status.total_trained_samples == 0
    assert status.loss_history == []
    assert status.result.result.result._n == status.result.result.abs_result._n == 0
    assert stage.pending_mapping_weights == []
    assert stage.orchestrator.optimizer.state == {}
    assert stage.orchestrator.optimizer.param_groups[0]["lr"] == .02
    assert stage.orchestrator.scheduler.last_epoch == 0
    batch = stage.generate(6)
    assert batch.training_remaining == (6 if new_training_steps else None)
    if new_training_steps:
        stage.feedback(Feedback(1 + batch.xs_continuous.sum(axis=1) + batch.xs_discrete.sum(axis=1)))
        assert status.step == 1
        assert any(not torch.equal(stage.orchestrator.module.state_dict()[name], tensor) for name, tensor in expected.items())
    stage.checkpoint_committed(snapshot=stage.snapshot())
    assert (tmp_path / "stage.pt").exists()
    assert source.orchestrator.training_status.num_generated == 3


def test_stage_overrides_loss_and_disables_scheduler(tmp_path, sampler_settings):
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "sampler.pt"), **sampler_settings)
    stage = GammaBoardSampler.from_stage(source_state=sampler.snapshot(), source_args={}, domain=sampler.domain,
                                         init_args={"orchestrator": {"loss": {"kind": "variance"}, "scheduler": False}})
    assert stage.orchestrator.cfg.loss == {"kind": "variance"}
    assert stage.orchestrator.scheduler is None


@pytest.mark.parametrize("training_steps", [0, 1])
def test_top_level_load_path_handoff_keeps_only_proposal_state(tmp_path, sampler_settings, training_steps):
    source = GammaBoardSampler(domain=RectangularDomain((2,), 2),
                               save_path=str(tmp_path / "source.pt"), **sampler_settings)
    batch = source.generate(8)
    source.feedback(Feedback(1 + batch.xs_continuous.sum(axis=1)))
    source.checkpoint_committed(snapshot=source.snapshot())
    expected = deepcopy(source.orchestrator.module.state_dict())
    original_file = (tmp_path / "source.pt").read_bytes()
    settings = {**deepcopy(sampler_settings), "load_path": str(tmp_path / "source.pt"),
                "save_path": str(tmp_path / "stage.pt")}
    settings["orchestrator"].update(training_steps=training_steps, seed=123, learning_rate=.02)
    original_settings = deepcopy(settings)
    stage = GammaBoardSampler(domain=source.domain, **settings)
    assert settings == original_settings
    assert stage.cfg.load_path == stage.orchestrator.cfg.load_path == settings["load_path"]
    assert "load_path" not in stage.cfg.orchestrator
    for name, tensor in expected.items():
        torch.testing.assert_close(stage.orchestrator.module.state_dict()[name], tensor, rtol=0, atol=0)
    assert stage.training_status.step == 0
    assert stage.training_status.loss_history == []
    assert stage.training_status.inference is (training_steps == 0)
    assert stage.orchestrator.module.training is (training_steps != 0)
    assert stage.orchestrator.optimizer.state == {}
    assert stage.orchestrator.optimizer.param_groups[0]["lr"] == .02
    assert stage.orchestrator.scheduler.last_epoch == 0
    checkpoint = stage.snapshot()
    stage.checkpoint_committed(snapshot=checkpoint)
    assert (tmp_path / "source.pt").read_bytes() == original_file
    assert sorted(path.name for path in tmp_path.iterdir()) == ["source.pt", "stage.pt"]
    # Once published, the stage restores from its own checkpoint without
    # requiring the earlier proposal-only load_path to remain available.
    (tmp_path / "source.pt").unlink()
    restored = GammaBoardSampler.from_snapshot(snapshot=checkpoint, domain=stage.domain)
    for name, tensor in expected.items():
        torch.testing.assert_close(restored.orchestrator.module.state_dict()[name], tensor, rtol=0, atol=0)
