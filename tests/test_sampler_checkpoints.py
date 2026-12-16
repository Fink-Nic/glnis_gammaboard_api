"""Exact interrupted-run recovery and strict snapshot configuration."""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from gammaboard_process import Feedback, RectangularDomain
from gammaboard_sampler import GammaBoardSampler


def values(batch):
    return 1 + batch.xs_continuous.sum(axis=1) + batch.xs_discrete.sum(axis=1)


def parameters(sampler):
    return deepcopy(sampler.orchestrator.module.state_dict())


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compile)])
def test_interrupted_checkpoint_resumes_exactly(tmp_path, sampler_settings, graph_settings, mapped, compiled):
    # Keep the resumed optimization unfinished to compare live Adam state.
    sampler_settings["orchestrator"]["training_steps"] = 3
    if compiled:
        sampler_settings["orchestrator"]["execution"] = {"kind": "torch_compile", "backend": "eager"}
    if mapped:
        sampler_settings.update(mapping={"layer_cfgs": [{"kind": "ose"}]}, graph_properties=graph_settings)
    sampler = GammaBoardSampler(domain=RectangularDomain((1, 2), 3), save_path=str(tmp_path / "sampler.pt"), **sampler_settings)
    first = sampler.generate(8)
    sampler.feedback(Feedback(values(first)))
    consumed = sampler.generate(2)
    sampler.feedback(Feedback(values(consumed)))
    outstanding = sampler.generate(4)
    checkpoint = json.loads(json.dumps(sampler.snapshot()))
    sampler.checkpoint_committed(snapshot=checkpoint)
    expected = sampler.generate(2)
    sampler.feedback(Feedback(values(outstanding)))
    sampler.feedback(Feedback(values(expected)))
    expected_parameters = parameters(sampler)
    expected_optimizer = deepcopy(sampler.orchestrator.optimizer.state_dict())
    expected_scheduler = deepcopy(sampler.orchestrator.scheduler.state_dict())

    restored = GammaBoardSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain)
    assert restored.training_window.num_generated == 6
    assert restored.training_window.num_ingested == 2
    assert len(restored.pending_mapping_weights) == (4 if mapped else 0)
    actual = restored.generate(2)
    np.testing.assert_array_equal(actual.xs_discrete, expected.xs_discrete)
    np.testing.assert_array_equal(actual.xs_continuous, expected.xs_continuous)
    np.testing.assert_array_equal(actual.weights, expected.weights)
    restored.feedback(Feedback(values(outstanding)))
    restored.feedback(Feedback(values(actual)))
    for name, tensor in expected_parameters.items():
        torch.testing.assert_close(restored.orchestrator.module.state_dict()[name], tensor, rtol=0, atol=0)
    assert restored.orchestrator.scheduler.state_dict() == expected_scheduler
    for index, state in expected_optimizer["state"].items():
        for name, expected_value in state.items():
            torch.testing.assert_close(restored.orchestrator.optimizer.state_dict()["state"][index][name], expected_value, rtol=0, atol=0)
    assert restored.pending_mapping_weights == []
    assert restored.orchestrator.training_status.step == 2


def test_restore_without_acknowledgement_resumes_the_committed_snapshot(tmp_path, sampler_settings):
    sampler = GammaBoardSampler(domain=RectangularDomain((1, 2), 3), save_path=str(tmp_path / "sampler.pt"),
                                **sampler_settings)
    sampler.checkpoint_committed(snapshot=sampler.snapshot())
    first = sampler.generate(8)
    sampler.feedback(Feedback(values(first)))
    sampler.generate(3)
    # GammaBoard commits this metadata, but the worker exits before the acknowledgement.
    checkpoint = json.loads(json.dumps(sampler.snapshot()))
    expected_parameters = parameters(sampler)
    expected = sampler.generate(5)
    restored = GammaBoardSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain)
    for name, tensor in expected_parameters.items():
        torch.testing.assert_close(restored.orchestrator.module.state_dict()[name], tensor, rtol=0, atol=0)
    assert restored.training_status.step == 1 and restored.training_window.num_generated == 3
    actual = restored.generate(5)
    np.testing.assert_array_equal(actual.xs_discrete, expected.xs_discrete)
    np.testing.assert_array_equal(actual.xs_continuous, expected.xs_continuous)
    np.testing.assert_array_equal(actual.weights, expected.weights)


def test_selected_optimizer_and_activation_resume_exactly(tmp_path, sampler_settings):
    sampler_settings["orchestrator"].update(training_steps=3, optimizer={"kind": "sgd", "momentum": .9, "nesterov": True})
    for subnet in (sampler_settings["module"]["flow"]["subnet"], sampler_settings["module"]["discrete"]["subnet"]):
        subnet["activation"] = {"kind": "silu"}
    sampler = GammaBoardSampler(domain=RectangularDomain((1, 2), 3), save_path=str(tmp_path / "sampler.pt"), **sampler_settings)
    first = sampler.generate(8)
    sampler.feedback(Feedback(values(first)))
    checkpoint = json.loads(json.dumps(sampler.snapshot()))
    sampler.checkpoint_committed(snapshot=checkpoint)
    expected = sampler.generate(8)
    sampler.feedback(Feedback(values(expected)))
    expected_parameters = parameters(sampler)
    expected_state = deepcopy(sampler.orchestrator.optimizer.state_dict()["state"])
    assert expected_state and all("momentum_buffer" in state for state in expected_state.values())

    restored = GammaBoardSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain)
    assert any(isinstance(m, torch.nn.SiLU) for m in restored.orchestrator.module.modules())
    assert not any(isinstance(m, torch.nn.ReLU) for m in restored.orchestrator.module.modules())
    actual = restored.generate(8)
    np.testing.assert_array_equal(actual.xs_continuous, expected.xs_continuous)
    restored.feedback(Feedback(values(actual)))
    for name, tensor in expected_parameters.items():
        torch.testing.assert_close(restored.orchestrator.module.state_dict()[name], tensor, rtol=0, atol=0)
    for index, state in expected_state.items():
        torch.testing.assert_close(restored.orchestrator.optimizer.state_dict()["state"][index]["momentum_buffer"],
                                   state["momentum_buffer"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="cannot change module"):
        GammaBoardSampler.from_stage(source_state=checkpoint, source_args={}, domain=sampler.domain, init_args={
            "module": {**sampler_settings["module"], "flow": {**sampler_settings["module"]["flow"],
                       "subnet": {"kind": "mlp", "layers": 2, "units": 8, "activation": {"kind": "relu"}}}}})


def test_restore_runtime_overrides_read_original_checkpoint(tmp_path, sampler_settings):
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "source.pt"), **sampler_settings)
    first = sampler.generate(8)
    sampler.feedback(Feedback(values(first)))
    batch = sampler.generate(3)
    snapshot = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=snapshot)
    original = deepcopy(snapshot)
    restored = GammaBoardSampler.from_snapshot(snapshot=snapshot, domain=sampler.domain, init_args={
        "save_path": str(tmp_path / "destination.pt"), "orchestrator": {"use_f64": False, "use_gpu": False, "max_batch_size": 2},
    })
    assert snapshot == original
    assert restored.training_window.num_generated == 3
    assert restored.orchestrator.module.dummy.dtype == torch.float32
    restored.feedback(Feedback(values(batch)))
    restored.checkpoint_committed(snapshot=restored.snapshot())
    assert (tmp_path / "source.pt").is_file()
    assert (tmp_path / "destination.pt").is_file()
    assert restored.orchestrator.training_status.step == 1
    last = restored.generate(8)
    restored.feedback(Feedback(values(last)))
    assert restored.orchestrator.training_status.step == 2
    assert np.isfinite(restored.orchestrator.training_status.last_loss)
    with pytest.raises(ValueError, match="from_stage"):
        GammaBoardSampler.from_snapshot(snapshot=snapshot, domain=sampler.domain,
                                        init_args={"orchestrator": {"training_batch_size": 7}})
    with pytest.raises(ValueError, match="domain"):
        GammaBoardSampler.from_snapshot(snapshot=snapshot, domain=RectangularDomain((3,), 2))


def test_failed_snapshot_preserves_last_checkpoint(tmp_path, sampler_settings, monkeypatch):
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "sampler.pt"), **sampler_settings)
    sampler.checkpoint_committed(snapshot=sampler.snapshot())
    saved = (tmp_path / "sampler.pt").read_bytes()
    monkeypatch.setattr(torch, "save", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        sampler.snapshot()
    assert (tmp_path / "sampler.pt").read_bytes() == saved
    assert not list(tmp_path.glob("*.tmp"))


def test_restore_and_stage_require_snapshot_configuration(tmp_path, sampler_settings):
    settings = {**sampler_settings, "save_path": str(tmp_path / "sampler.pt")}
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), **settings)
    checkpoint = sampler.snapshot()
    checkpoint.pop("config")
    with pytest.raises(TypeError, match="config"):
        GammaBoardSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain, init_args=settings)
    with pytest.raises(TypeError, match="config"):
        GammaBoardSampler.from_stage(source_state=checkpoint, source_args=settings, domain=sampler.domain, init_args={})


@pytest.mark.parametrize("location", ["config", "orchestrator", "pending"])
def test_checkpoint_field_names_are_strict(tmp_path, sampler_settings, location):
    source = GammaBoardSampler(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "old.pt"), **sampler_settings)
    snapshot = source.snapshot()
    if location == "config":
        snapshot["config"]["sampler"] = snapshot["config"].pop("module")
    elif location == "orchestrator":
        saved = snapshot["orchestrator_snapshot"]["cfg_kwargs"]
        saved["sampler_kwargs"] = saved.pop("module_kwargs")
    else:
        snapshot["pending_mapping_jac"] = snapshot.pop("pending_mapping_weights")
    with pytest.raises(TypeError, match="sampler|pending_mapping_jac"):
        GammaBoardSampler.from_snapshot(snapshot=snapshot, domain=source.domain)
