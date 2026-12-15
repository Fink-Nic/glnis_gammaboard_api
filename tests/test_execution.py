"""Execution policy, owned buffers, and recovery across process boundaries."""
from copy import deepcopy
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from gammaboard_process import Feedback, GenerationStatus, RectangularDomain
from gammaboard_sampler import GammaBoardSampler
from glnis.core.nn.execution import SamplerExecution, TorchCompileConfig

pytestmark = pytest.mark.compile


def test_lazy_execution_keeps_compiler_state_outside_snapshots(tmp_path, sampler_settings, monkeypatch):
    construction, calls = [], []

    def compile_method(method, **options):
        construction.append((method.__name__, options))

        def run(*args, **kwargs):
            calls.append((method.__name__, torch.is_inference_mode_enabled(), method.__self__.training))
            return method(*args, **kwargs)
        return run

    monkeypatch.setattr(torch, "compile", compile_method)
    sampler_settings["orchestrator"].update(training_steps=1, max_batch_size=8,
                                            execution={"kind": "torch_compile", "sample": True, "prob": True})
    original = deepcopy(sampler_settings)
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "sampler.pt"), **sampler_settings)
    assert sampler_settings == original
    assert [name for name, _ in construction] == ["sample", "prob"]
    assert construction[0][1]["dynamic"] is True
    assert construction[1][1]["dynamic"] is False
    assert calls == []
    batch = sampler.generate(8)
    sampler.feedback(Feedback(1 + batch.xs_continuous.sum(1)))
    assert not sampler.orchestrator.module.training
    assert sampler.generate(8) is GenerationStatus.FINISHED
    sampler.checkpoint_committed(snapshot=sampler.snapshot())
    sampler.generate(8)
    assert calls == [("sample", False, True), ("prob", False, True), ("sample", True, False)]
    # Marginal queries remain eager, including their prefix scoring.
    sampler.discrete_mass([{0: 0}])
    assert len(calls) == 3
    rng = torch.get_rng_state()
    snapshot = sampler.snapshot()
    assert len(construction) == 2
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    loaded = torch.load(tmp_path / "sampler.pt", weights_only=False)
    assert b"TorchCompileExecution" not in loaded.module_snapshot
    assert snapshot["config"]["orchestrator"]["execution"]["kind"] == "torch_compile"
    stage = GammaBoardSampler.from_stage(source_state=snapshot, source_args={},
                                         init_args={"orchestrator": {"training_steps": 1}}, domain=sampler.domain)
    assert stage.orchestrator.module.training
    assert stage.orchestrator.training_status.step == 0
    assert stage.orchestrator.optimizer.state == {}
    assert len(construction) == 4
    restored = GammaBoardSampler.from_snapshot(snapshot=snapshot, domain=sampler.domain,
                                               init_args={"orchestrator": {"execution": {"kind": "eager"}}})
    assert type(restored.orchestrator.execution) is SamplerExecution
    assert not restored.orchestrator.module.training


@pytest.mark.parametrize("disabled", ["sample", "prob"])
def test_execution_can_compile_selected_method(sampler_settings, monkeypatch, disabled):
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda method, **kwargs: compiled.append(method.__name__) or method)
    sampler_settings["orchestrator"]["execution"] = {"kind": "torch_compile", "sample": True, "prob": True,
                                                     disabled: False}
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), **sampler_settings)
    assert compiled == [name for name in ("sample", "prob") if name != disabled]
    assert getattr(sampler.orchestrator.execution, disabled) == getattr(sampler.orchestrator.module, disabled)


def test_compiling_is_opt_in_per_method(sampler_settings, monkeypatch):
    def compile_method(method, **options):
        raise AssertionError(f"{method.__name__} was compiled without opting in")

    monkeypatch.setattr(torch, "compile", compile_method)
    config = TorchCompileConfig.from_kwargs()
    assert (config.backend, config.sample, config.prob) == ("inductor", False, False)
    sampler_settings["orchestrator"]["execution"] = {"kind": "torch_compile"}
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), **sampler_settings)
    execution, module = sampler.orchestrator.execution, sampler.orchestrator.module
    assert type(execution).KIND == "torch_compile"
    assert (execution.sample, execution.prob, execution.cuda_graphs) == (module.sample, module.prob, False)
    # An enabled method receives the documented defaults and random-number fallback.
    config = TorchCompileConfig.from_kwargs(sample=True, prob={"dynamic": True})
    assert config.sample == {"fullgraph": True, "dynamic": True, "options": {"fallback_random": True}}
    assert config.prob == {"fullgraph": True, "dynamic": True, "options": {"fallback_random": True}}


@pytest.mark.parametrize("options", [{"backend": ""}, {"sample": None}, {"prob": []},
                                     {"backend": "eager", "sample": {"mode": "reduce-overhead"}},
                                     {"prob": {"backend": "eager", "mode": "max-autotune"}},
                                     {"sample": {"mode": "fastest"}}])
def test_invalid_compile_configuration(options):
    with pytest.raises(ValueError, match="execution"):
        TorchCompileConfig.from_kwargs(**options)


@pytest.mark.parametrize("mode", ["default", "reduce-overhead", "max-autotune"])
def test_inductor_mode_resolves_to_its_preset_options(sampler_settings, monkeypatch, mode):
    from types import SimpleNamespace

    from torch._inductor import list_mode_options

    calls = []
    monkeypatch.setattr(torch, "compile", lambda method, **options: calls.append((method, options)) or method)
    preset = list_mode_options(mode, False)
    assert preset.get("triton.cudagraphs", False) == (mode != "default")
    sampler_settings["orchestrator"]["execution"] = {"kind": "torch_compile", "sample": {"dynamic": False, "mode": mode}}
    original = deepcopy(sampler_settings)
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), **sampler_settings)
    assert sampler_settings == original
    execution, module = sampler.orchestrator.execution, sampler.orchestrator.module
    # torch.compile rejects mode together with options, so it receives the preset as options.
    assert calls == [(module.sample, {"backend": "inductor", "fullgraph": True, "dynamic": False,
                                      "options": {**preset, "fallback_random": True}})]
    assert execution.prob == module.prob
    assert execution.cuda_graphs == (mode != "default")
    # Explicit options, including the random-number fallback, take precedence over the preset.
    explicit = {"triton.cudagraphs": False, "fallback_random": False}
    module = SimpleNamespace(sample=object(), prob=object())
    execution = SamplerExecution.from_kwargs(module=module, kind="torch_compile", prob={"mode": mode, "options": explicit})
    assert calls[1:] == [(module.prob, {"backend": "inductor", "fullgraph": True, "dynamic": False,
                                        "options": {**preset, **explicit}})]
    assert execution.sample is module.sample and not execution.cuda_graphs


def test_mode_follows_the_effective_backend(monkeypatch):
    from types import SimpleNamespace

    from torch._inductor import list_mode_options

    # "default" adds no preset, as in torch.compile, so every backend accepts it.
    config = TorchCompileConfig.from_kwargs(backend="eager", sample={"mode": "default"},
                                            prob={"backend": "inductor", "mode": "reduce-overhead"})
    assert config.sample == {"fullgraph": True, "dynamic": True, "options": {"fallback_random": True}}
    assert config.prob["options"] == {**list_mode_options("reduce-overhead", False), "fallback_random": True}
    assert config.prob["options"]["triton.cudagraphs"] is True
    # Real lazy Inductor wrappers validate the merged options without compiling. Keep
    # the environment variables that Inductor sets for CUDA graphs local to this test.
    for key in ("TRITON_DEFAULT_FP_FUSION", "DISABLE_CUPTI_LAZY_REINIT", "TEARDOWN_CUPTI"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    module = SimpleNamespace(sample=lambda: None, prob=lambda: None)
    execution = SamplerExecution.from_kwargs(module=module, kind="torch_compile",
                                             sample={"dynamic": False, "mode": "reduce-overhead"},
                                             prob={"mode": "max-autotune-no-cudagraphs"})
    assert execution.cuda_graphs
    assert execution.sample is not module.sample and execution.prob is not module.prob
    with pytest.raises(RuntimeError, match="Unexpected optimization option"):
        SamplerExecution.from_kwargs(module=module, kind="torch_compile",
                                     sample={"mode": "reduce-overhead", "options": {"triton.cudagraph": True}})


@pytest.mark.parametrize("override", [None, "0", "1"])
def test_compiler_sets_an_explicit_fusion_default_and_honors_overrides(monkeypatch, override):
    from types import SimpleNamespace

    if override is None:
        monkeypatch.delenv("TRITON_DEFAULT_FP_FUSION", raising=False)
    else:
        monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", override)
    monkeypatch.setattr(torch, "compile", lambda method, **kwargs: method)
    before = dict(os.environ)
    module = SimpleNamespace(sample=lambda: None, prob=lambda: None)
    SamplerExecution.from_kwargs(module=module, kind="torch_compile", sample=True, prob=True)
    assert os.environ["TRITON_DEFAULT_FP_FUSION"] == (override or "1")
    assert {key: value for key, value in os.environ.items() if key != "TRITON_DEFAULT_FP_FUSION"} == {
        key: value for key, value in before.items() if key != "TRITON_DEFAULT_FP_FUSION"}


@pytest.mark.process
def test_compiled_checkpoint_in_fresh_process(tmp_path, sampler_settings):
    # The default suite exercises capture. Run this same test with BACKEND=inductor
    # and DEVICE=cuda:0 / MODE=reduce-overhead to exercise actual code generation.
    backend = os.environ.get("GLNIS_TEST_COMPILE_BACKEND", "eager")
    device = os.environ.get("GLNIS_TEST_COMPILE_DEVICE", "cpu")
    mode = os.environ.get("GLNIS_TEST_COMPILE_MODE", "default")
    options = {"dynamic": False}
    if backend == "inductor":
        options["mode"] = mode
    sampler_settings["orchestrator"].update(use_gpu=device.startswith("cuda"), gpu_id=0,
                                            max_batch_size=8, execution={"kind": "torch_compile",
                                                "backend": backend, "sample": options, "prob": options})
    sampler = GammaBoardSampler(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "checkpoint.pt"), **sampler_settings)
    assert str(sampler.orchestrator.device) == device
    assert sampler.orchestrator.execution.cuda_graphs == (
        backend == "inductor" and mode in ("reduce-overhead", "max-autotune"))
    batch = sampler.generate(8)
    sampler.feedback(Feedback(1 + batch.xs_continuous.sum(1) + batch.xs_discrete.sum(1)))
    first = sampler.generate(2)
    sampler.feedback(Feedback(1 + first.xs_continuous.sum(1) + first.xs_discrete.sum(1)))
    pending = sampler.generate(3)
    metadata = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=metadata)
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    pending_values = 1 + pending.xs_continuous.sum(1) + pending.xs_discrete.sum(1)
    (tmp_path / "pending.json").write_text(json.dumps(pending_values.tolist()))
    expected = sampler.generate(3)
    sampler.feedback(Feedback(pending_values))
    sampler.feedback(Feedback(1 + expected.xs_continuous.sum(1) + expected.xs_discrete.sum(1)))
    assert sampler.generate(5) is GenerationStatus.FINISHED
    # Prepare the inference transition, preserving the interrupted recovery
    # artifact until the child has loaded it.
    finished = sampler.snapshot()
    inference = sampler.generate(5)
    completed = subprocess.run([sys.executable, "-c", '''
import json, sys, torch
import numpy as np
from pathlib import Path
from gammaboard_process import Feedback, GenerationStatus, RectangularDomain
from gammaboard_sampler import GammaBoardSampler
torch.set_num_threads(1)
torch.set_default_device("cpu")
torch.set_default_dtype(torch.float64)
root = Path(sys.argv[1])
sampler = GammaBoardSampler.from_snapshot(snapshot=json.loads((root / "metadata.json").read_text()),
                                          domain=RectangularDomain((2,), 2))
assert sampler.orchestrator.training_status.num_generated == 5
assert sampler.orchestrator.training_status.num_ingested == 2
batch = sampler.generate(3)
sampler.feedback(Feedback(np.array(json.loads((root / "pending.json").read_text()))))
sampler.feedback(Feedback(1 + batch.xs_continuous.sum(1) + batch.xs_discrete.sum(1)))
assert sampler.generate(5) is GenerationStatus.FINISHED
sampler.checkpoint_committed(snapshot=sampler.snapshot())
inference = sampler.generate(5)
torch.save({"batch": batch, "inference": inference, "module": sampler.orchestrator.module.state_dict(),
            "optimizer": None if sampler.orchestrator.optimizer is None else sampler.orchestrator.optimizer.state_dict(),
            "step_devices": [] if sampler.orchestrator.optimizer is None else [str(state["step"].device) for state in sampler.orchestrator.optimizer.state.values()],
            "scheduler": sampler.orchestrator.scheduler.state_dict(),
            "training": sampler.orchestrator.module.training}, root / "actual.pt")
''', str(tmp_path)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    sampler.checkpoint_committed(snapshot=finished)
    actual = torch.load(tmp_path / "actual.pt", weights_only=False, map_location="cpu")
    for name, expected_batch in (("batch", expected), ("inference", inference)):
        for field in ("xs_discrete", "xs_continuous", "weights"):
            np.testing.assert_array_equal(getattr(actual[name], field), getattr(expected_batch, field))
    for name, tensor in sampler.orchestrator.module.state_dict().items():
        torch.testing.assert_close(actual["module"][name], tensor.cpu(), rtol=0, atol=0)
    if sampler.orchestrator.optimizer is None:
        assert actual["optimizer"] is None
    else:
        for index, state in sampler.orchestrator.optimizer.state_dict()["state"].items():
            for name, tensor in state.items():
                torch.testing.assert_close(actual["optimizer"]["state"][index][name], tensor.cpu(), rtol=0, atol=0)
    assert actual["scheduler"] == sampler.orchestrator.scheduler.state_dict()
    assert actual["step_devices"] == ([] if sampler.orchestrator.optimizer is None else
                                      [str(state["step"].device) for state in sampler.orchestrator.optimizer.state.values()])
    assert actual["training"] is False
