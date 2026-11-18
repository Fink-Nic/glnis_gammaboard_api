"""The manual checker isolates artifacts and preserves reference outcomes."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from gammaboard_process import RectangularDomain, SampleBatch

import check_gammaboard_api as runner


def test_feedback_fixture_sends_raw_values_without_mutating_samples():
    batch = SampleBatch(np.empty((3, 0), dtype=np.int64), np.ones((3, 2)), np.array([0., .2, 100.]), 3)
    original = batch.weights.copy()

    def weighted_reference(domain, candidate, kind):
        assert domain.continuous_dims == 2
        assert kind == "signed"
        return {"nr_values": 3}, (np.array([.5, -.6, .7]) * candidate.weights).tobytes()

    params, binary = runner.raw_feedback_factory(weighted_reference)(RectangularDomain((), 2), batch, "signed")
    assert params == {"nr_values": 3}
    np.testing.assert_array_equal(np.frombuffer(binary, dtype=np.float64), [.5, -.6, .7])
    np.testing.assert_array_equal(batch.weights, original)


def test_reference_import_is_isolated_and_does_not_write_bytecode(tmp_path):
    before_path, before_bytecode = sys.path[:], sys.dont_write_bytecode
    original_common = SimpleNamespace(marker="original")
    previous = sys.modules.get("check_common")
    sys.modules["check_common"] = original_common
    try:
        for index in (1, 2):
            checkout = tmp_path / str(index)
            source = checkout / "process_api"
            source.mkdir(parents=True)
            (source / "check_common.py").write_text(f"MARKER = {index}\n")
            (source / "check_sampler.py").write_text(
                "import sys\nfrom pathlib import Path\n"
                "sys.path.insert(0, str(Path(__file__).parent))\n"
                "from check_common import MARKER\n"
                "sys.path.append('checker-import-sentinel')\n"
            )
            checker = runner.load_checker(checkout)
            assert checker.MARKER == index
            assert sys.path == before_path
            assert sys.dont_write_bytecode == before_bytecode
            assert sys.modules["check_common"] is original_common
            assert not list(source.rglob("*.pyc"))
    finally:
        if previous is None:
            sys.modules.pop("check_common", None)
        else:
            sys.modules["check_common"] = previous


def test_missing_reference_reports_setup_error(tmp_path, capsys):
    assert runner.main(["--gammaboard", str(tmp_path)]) == 2
    assert "SETUP ERROR" in capsys.readouterr().err


@pytest.mark.parametrize("grace", ["0", "-1", "nan", "inf"])
def test_shutdown_grace_is_bounded(grace):
    with pytest.raises(SystemExit) as exc:
        runner.main(["--shutdown-grace", grace])
    assert exc.value.code == 2


@pytest.mark.parametrize("outcome,code", [("PASS", 0), ("FAIL", 1), ("INCONCLUSIVE", 2), ("INTERRUPT", 130)])
@pytest.mark.parametrize("mode", ["process", "hybrid", "native"])
def test_reference_results_and_cleanup_are_preserved(monkeypatch, tmp_path, capsys, outcome, code, mode):
    unowned = tmp_path / "keep.pt"
    unowned.write_text("caller artifact")
    paths, settings, outcomes, forwarded, processes = [], [], [], [], []

    class ReferenceReport:
        def __init__(self):
            self.results = []

        def add(self, name, importance, status, detail):
            self.results.append((name, importance, status, detail))
            outcomes.append((name, status))
            print(status, name)

        def check(self, name, importance, fn):
            status = fn()
            if status not in ("PASS", "FAIL", "SKIP", "INCONCLUSIVE"):
                status = "PASS"
            self.add(name, importance, status, "fixture")
            return status == "PASS"

        def finish(self):
            print("Summary", len(self.results))
            if any(row[2] == "FAIL" for row in self.results):
                return 1
            return 2 if any(row[1] == "required" and row[2] != "PASS" for row in self.results) else 0

    class ReferenceSuite:
        def __init__(self, options, report):
            self.options, self.report = options, report

        def run(self):
            def check():
                args = self.options.init_args
                path = Path(args["save_path"])
                stage = Path(self.options.stage_init_args["save_path"])
                assert path != unowned and stage != unowned and path != stage
                assert path.parent == stage.parent == Path(self.options.cwd)
                path.write_text("disposable checkpoint")
                stage.write_text("disposable stage")
                paths.extend((path, stage))
                settings.append(deepcopy(args))
                if outcome == "INTERRUPT":
                    raise KeyboardInterrupt
                return outcome
            self.report.check("reference scenario", "required", check)

    def parse_args(arguments):
        forwarded.append(arguments)
        return SimpleNamespace(command=[sys.executable, "-m", "run_sampler"],
                               domain=RectangularDomain((), 2),
                               init_args={"save_path": str(unowned), "orchestrator": {"seed": 123}},
                               stage_init_args={"save_path": str(unowned)}, cwd=None,
                               rtol=0, atol=0, time_limit=600)

    class Worker:
        def __init__(self, options, args, domain, initialization):
            processes.append(args)
            self.process = SimpleNamespace(poll=lambda: 0)

        def snapshot(self):
            return {"fixture": "snapshot"}

        def acknowledge(self, state):
            assert state == {"fixture": "snapshot"}

        def close(self, force=False):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.close()

    reference = SimpleNamespace(Report=ReferenceReport, Suite=ReferenceSuite, Worker=Worker,
                                parse_args=parse_args, feedback_request=lambda *args: None,
                                drive=lambda *args, **kwargs: SimpleNamespace(samples=16))
    monkeypatch.setattr(runner, "load_checker", lambda directory: reference)
    monkeypatch.setattr(runner, "suite_factory", lambda checker: checker.Suite)
    monkeypatch.setattr(runner, "native_worker_factory", lambda checker: type("NativeWorker", (), {}))
    assert runner.main(["--mode", mode, "--feedback", "signed"]) == code
    assert len(processes) == int(mode == "hybrid"), "Hybrid mode must launch only one actual worker"
    assert "Summary" in capsys.readouterr().out
    assert paths and all(not path.exists() for path in paths)
    assert len(set(paths)) == len(paths)
    assert unowned.read_text() == "caller artifact"
    assert settings[0]["orchestrator"]["seed"] == 123
    assert settings[0]["orchestrator"]["training_steps"] == 32
    assert "--feedback" in forwarded[0] and "signed" in forwarded[0]
    prefix = [] if mode == "process" else [("process: Real worker entry point", "PASS" if mode == "hybrid" else "SKIP")]
    if outcome != "INTERRUPT":
        assert settings[1]["orchestrator"]["training_steps"] == 0
        assert outcomes == prefix + [("training: reference scenario", outcome), ("inference: reference scenario", outcome)]
    else:
        assert outcomes == prefix + [("training: Interrupted", "INCONCLUSIVE")]
    assert runner.DEFAULT_ARGS["orchestrator"]["seed"] == 42


def test_native_dispatch_preserves_serialization_rng_and_stdout(tmp_path, sampler_settings):
    import torch

    class CheckError(Exception):
        pass

    class Worker:
        def snapshot(self):
            state = self.call("snapshot", {})[0]["snapshot"]
            return state

        def acknowledge(self, state):
            self.call("checkpoint_committed", {"snapshot": state})

    checker = SimpleNamespace(Worker=Worker, CheckError=CheckError,
                              RemoteError=CheckError, Unexercised=CheckError)
    native = runner.native_worker_factory(checker)
    import time
    options = SimpleNamespace(metadata={}, deadline=time.monotonic() + 30, cwd=str(tmp_path))
    settings = {**sampler_settings, "save_path": str(tmp_path / "sampler.pt")}
    domain = RectangularDomain((2,), 2)
    stdout, rng, cwd = sys.stdout, torch.get_rng_state().clone(), Path.cwd()
    with native(options, settings, domain, {"kind": "fresh"}) as worker:
        state = worker.snapshot()
        worker.acknowledge(state)
        response, expected = worker.call("generate", {"max_samples": 3})
        original = deepcopy(state)
        worker.dispatch.sampler.cfg.module["mutated-for-check"] = True
        assert state == original, "callback response must be detached from live configuration"
        assert settings == {**sampler_settings, "save_path": str(tmp_path / "sampler.pt")}
        with pytest.raises(CheckError, match="positive integer"):
            worker.call("generate", {"max_samples": 0})
        assert Path.cwd() == cwd
    assert sys.stdout is stdout
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    with native(options, settings, domain, {"kind": "restore", "state": state}) as restored:
        actual_response, actual = restored.call("generate", {"max_samples": 3})
    assert actual_response == response
    assert actual == expected
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
