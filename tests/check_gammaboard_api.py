#!/usr/bin/env python3
"""Run GammaBoard's sampler checks, importing the neural runtime only once.

From the repository root:
    .venv/bin/python tests/check_gammaboard_api.py
    .venv/bin/python tests/check_gammaboard_api.py --profile training --feedback signed
    .venv/bin/python tests/check_gammaboard_api.py --mode process --time-limit 600

Default hybrid mode checks the real worker executable once, then reuses the
reference suite against fresh native GammaBoardSampler objects through the SDK's
normal callback dispatcher. Native mode omits the executable probe; process mode
keeps separate processes for every reference scenario. Native checks preserve
JSON/binary serialization, but do not prove process isolation or enforce per-call
RPC timeouts. Every scenario still constructs a separate sampler; no model state
is cached or shared. Imports are reused, and caller PyTorch RNG states restored.

The reference check_sampler.py and check_common.py are loaded from --gammaboard
(default ../gammaboard). Its checks and pass/fail reporting are reused. Raw
feedback replaces the reference's weighted toy feedback. Stage handoff receives
top-level load_path and a separate save_path, acknowledges its prepared snapshot,
then checks recovery and source preservation. Recovery-without-notice checks
still omit acknowledgement and retain any resulting failure.

Training and frozen sign-stratified inference profiles run by default. Extra
domains and statistics are enabled. All checkpoint paths are disposable and
cleaned up; no server/database is used. Upstream options such as --init-args,
--domain, --feedback, --timeout, --rtol and --atol are forwarded. --command controls
the actual process probe/full-process checks; native checks always use this
installation's GammaBoardSampler. Exit codes: 0 success, 1 failures, 2 setup or
inconclusive required checks, 130 interrupted. Optional skips remain explicit.
"""

from __future__ import annotations

import argparse
from contextlib import chdir, nullcontext
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


DEFAULT_ARGS = {
    "module": {
        "flow": {"subnet": {"layers": 2, "units": 16}, "spline": {"bins": 4}},
        "discrete": {"embedding_dim": 8, "feedforward_dim": 16, "heads": 2, "layers": 1,
                     "subnet": {"layers": 2, "units": 16}},
    },
    "orchestrator": {
        "seed": 42, "training_steps": 32, "training_batch_size": 16,
        "max_batch_size": 8, "use_gpu": False, "use_f64": True,
        "scheduler": False, "execution": {"kind": "eager"},
    },
}


def load_checker(directory: Path):
    source = directory / "process_api" / "check_sampler.py"
    if not source.is_file() or not source.with_name("check_common.py").is_file():
        raise ValueError(f"Expected process_api/check_sampler.py and check_common.py under {directory}")
    spec = importlib.util.spec_from_file_location("_glnis_reference_sampler_check", source)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load {source}")
    checker = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = checker
    original_path, bytecode = sys.path[:], sys.dont_write_bytecode
    common = sys.modules.pop("check_common", None)
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(checker)
    finally:
        sys.path[:] = original_path
        sys.dont_write_bytecode = bytecode
        sys.modules.pop("check_common", None)
        if common is not None:
            sys.modules["check_common"] = common
    return checker


def merge(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def raw_feedback_factory(reference):
    def feedback_request(domain, batch, kind):
        from gammaboard_process import SampleBatch

        # The reference helper multiplies its toy values by sampling weights.
        # This sampler's feedback contract requires raw evaluator values. Keep
        # all reference masking/sign/zero fixtures, using unit weights there.
        raw = SampleBatch(batch.xs_discrete, batch.xs_continuous,
                          np.ones(len(batch.weights)), None)
        return reference(domain, raw, kind)
    return feedback_request


def native_worker_factory(checker):
    """Use the installed SDK dispatcher without ProtocolIo's stdout redirection."""
    import torch
    from gammaboard_process.protocol import PROTOCOL
    from gammaboard_process.runners import _SamplerWorker
    from gammaboard_sampler import GammaBoardSampler

    class Dispatch(_SamplerWorker):
        def __init__(self):
            self.target = GammaBoardSampler
            self.sampler = self.codec = None
            self.sampler_args = {}
            self.evaluator_metadata = {}

    class NativeWorker:
        snapshot = checker.Worker.snapshot
        acknowledge = checker.Worker.acknowledge

        def __init__(self, options, init_args, domain, initialization):
            self.options = options
            self.dispatch = Dispatch()
            self.cpu_rng = torch.get_rng_state()
            self.cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
            try:
                self.initialized, binary = self.call("initialize", {
                    "protocol": PROTOCOL, "role": "sampler", "domain": domain.to_dict(),
                    "args": init_args, "evaluator_metadata": options.metadata,
                    "initialization": initialization,
                })
                if binary or self.initialized.get("ok") is not True:
                    raise checker.CheckError("native initialization must return ok=true")
                self.hooks = {"checkpoint_committed": True}
            except BaseException:
                self.close()
                raise

        def call(self, method, params, binary=b""):
            if time.monotonic() >= self.options.deadline:
                raise checker.Unexercised("overall time budget exhausted; increase --time-limit")
            # Serialize every call and response, so mutable state cannot leak
            # through the native adapter and hide a checkpoint/replay problem.
            try:
                cwd = getattr(self.options, "cwd", None)
                with chdir(cwd) if cwd is not None else nullcontext():
                    response = self.dispatch.handle(method, json.loads(json.dumps(params, allow_nan=False)), binary)
            except Exception as exc:
                raise checker.RemoteError(f"{type(exc).__name__}: {exc}") from exc
            data = response.pop("__binary__", b"")
            return json.loads(json.dumps(response, allow_nan=False)), data

        def close(self):
            self.dispatch.sampler = None
            torch.set_rng_state(self.cpu_rng)
            if self.cuda_rng is not None:
                torch.cuda.set_rng_state_all(self.cuda_rng)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.close()

    return NativeWorker


def suite_factory(checker):
    class Suite(checker.Suite):
        def stage(self, *, constructor=False):
            self.optional("from_stage")
            from gammaboard_process.batch_codec import BatchCodec

            with self.worker() as worker:
                trajectory = checker.drive(worker, self.domain, self.options)
                source = worker.snapshot()
                worker.acknowledge(source)
                source_path = Path(source["orchestrator_snapshot"]["destination"])
                source_digest = hashlib.sha256(source_path.read_bytes()).digest()
                event = next(event for event in trajectory.events
                             if event.method == "generate" and event.response.get("kind") == "batch")
                batch = checker.decode_draw(self.domain, event.params["max_samples"], event.response, event.output)
                query = BatchCodec(self.domain).encode(batch, len(batch.weights))
                query.pop("weights")
                query["nr_samples"] = len(batch.weights)
                expected_pdf = checker.probability_values(*worker.call("pdf", query), len(batch.weights), mass=False)
                source_continuation = checker.drive(worker, self.domain, self.options, allow_empty=True)
            destination = merge(self.options.init_args, self.options.stage_init_args)
            destination["load_path"] = str(source_path)
            print("Stage init_args:", json.dumps(destination, sort_keys=True), flush=True)
            initialization = {"kind": "fresh"} if constructor else {
                "kind": "from_stage", "source_state": source,
                "source_args": self.options.init_args,
            }
            with self.worker(args=destination, initialization=initialization) as target:
                actual_pdf = checker.probability_values(*target.call("pdf", query), len(batch.weights), mass=False)
                for expected, actual in zip(expected_pdf, actual_pdf):
                    if expected is not None and (actual is None or not np.isclose(
                            actual, expected, rtol=max(self.options.rtol, 1e-10), atol=max(self.options.atol, 1e-12))):
                        raise checker.CheckError("stage did not preserve the source proposal PDF")
                state = target.snapshot()
                # This sampler publishes its stage proposal on acknowledgement;
                # test unacknowledged recovery in the dedicated reference cases.
                target.acknowledge(state)
                continuation = checker.drive(target, self.domain, self.options)
            with self.restore(state, args=destination) as restored:
                checker.replay(restored, self.domain, self.options, continuation)
            if hashlib.sha256(source_path.read_bytes()).digest() != source_digest:
                raise checker.CheckError("stage modified the source artifact")
            with self.restore(source) as original:
                checker.replay(original, self.domain, self.options, source_continuation)
            return ("constructor" if constructor else "from_stage") + ": top-level load_path handoff/restoration passed; source artifact and continuation preserved"

        def run(self):
            super().run()
            self.report.check("Proposal-only load_path handoff", "required", lambda: self.stage(constructor=True))

    return Suite


def run(checker, options, profile, root, report):
    report.profile = profile
    report.options = options
    report.directory = root / profile
    report.defaults = merge(DEFAULT_ARGS, options.init_args)
    if profile == "inference":
        report.defaults["orchestrator"]["training_steps"] = 0
    report.stage_defaults = deepcopy(options.stage_init_args)
    report.worker_cwd = options.cwd
    print(f"\nProfile: {profile}")
    print("Command:", json.dumps(options.command))
    print("Domain:", json.dumps(options.domain.to_dict(), sort_keys=True))
    print("Constructor settings (save paths replaced per check):", json.dumps(report.defaults, sort_keys=True))
    print("Feedback: raw evaluator values; replay tolerances:", options.rtol, options.atol, flush=True)
    checker.Suite(options, report).run()


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gammaboard", type=Path,
                        default=Path(__file__).resolve().parents[2] / "gammaboard",
                        help="GammaBoard checkout containing process_api/check_sampler.py")
    parser.add_argument("--profile", choices=("all", "training", "inference"), default="all")
    parser.add_argument("--mode", choices=("hybrid", "native", "process"), default="hybrid",
                        help="hybrid: one real worker probe then native checks; process: fresh workers throughout")
    parser.add_argument("--shutdown-grace", type=float, default=30,
                        help="seconds allowed for clean worker exit (GammaBoard defaults to 30)")
    args, checker_args = parser.parse_known_args(argv)
    if not math.isfinite(args.shutdown_grace) or args.shutdown_grace <= 0:
        parser.error("--shutdown-grace must be finite and positive")
    try:
        checker = load_checker(args.gammaboard.expanduser().resolve())
    except (ImportError, OSError, ValueError) as exc:
        print(f"SETUP ERROR: {exc}\nSummary: no checks were run.", file=sys.stderr)
        return 2

    checker.feedback_request = raw_feedback_factory(checker.feedback_request)
    checker.NOTICE = (
        "No GammaBoard server or database is used. Each check uses disposable "
        "sampler/stage output paths; all test artifacts are removed on exit. "
        "Commit notices are simulated, not PostgreSQL transactions."
    )

    class Worker(checker.Worker):
        def close(self, force=False):
            if self.process.poll() is None and not force:
                self.process.stdin.close()
                try:
                    remaining = max(0., self.options.deadline - time.monotonic())
                    self.process.wait(timeout=min(args.shutdown_grace, remaining))
                except subprocess.TimeoutExpired:
                    force = True
            super().close(force=force)

        def __exit__(self, exc_type, *rest):
            try:
                return super().__exit__(exc_type, *rest)
            except checker.CheckError as exc:
                tail = "".join(self.stderr)[-2000:].strip()
                raise checker.CheckError(
                    f"{exc}; exit={self.process.returncode}, forced={self.forced_shutdown}"
                    + (f"; stderr: {tail}" if tail else "")
                ) from exc

    checker.Worker = Worker
    process_worker = Worker
    checker.Suite = suite_factory(checker)

    class Report(checker.Report):
        def check(self, name, importance, fn):
            # A fresh source artifact for every reference scenario prevents an
            # earlier scenario's committed file from affecting a later test.
            directory = self.directory / f"{len(self.results):03d}"
            directory.mkdir(parents=True)
            self.options.init_args = merge(self.defaults, {"save_path": str(directory / "sampler.pt")})
            self.options.stage_init_args = merge(self.stage_defaults, {"save_path": str(directory / "stage.pt")})
            self.options.cwd = self.worker_cwd or str(directory)
            return super().check(name, importance, fn)

        def add(self, name, importance, status, detail):
            if args.mode != "process" and self.profile != "process":
                detail = str(detail).replace("across a fresh process", "with a new native instance")
                detail = detail.replace("clean shutdown", "native instance released")
                detail = detail.replace("process sampler initialized via public protocol", "native sampler initialized via SDK dispatcher")
            super().add(f"{self.profile}: {name}", importance, status, detail)

    report = Report()
    report.profile = "setup"
    profiles = ("training", "inference") if args.profile == "all" else (args.profile,)
    prepared = []
    for profile in profiles:
        defaults = ["--command", json.dumps([sys.executable, "-u", "-m", "run_sampler"]),
                    "--extra-domains", "--statistics", "--max-calls", "128",
                    "--time-limit", "600"]
        if profile == "inference":
            defaults += ["--require-stratified", "--max-samples", "1024"]
        prepared.append((profile, checker.parse_args(defaults + checker_args)))
    # One overall deadline covers both profiles, rather than resetting the
    # user's time budget between suites.
    deadline = time.monotonic() + min(options.time_limit for _, options in prepared)
    for _, options in prepared:
        options.deadline = deadline
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    print("Reference checker:", args.gammaboard / "process_api/check_sampler.py")
    print(checker.NOTICE, flush=True)
    interrupted = False
    native_import_seconds = None
    with tempfile.TemporaryDirectory(prefix="glnis-gammaboard-api-") as directory:
        try:
            if args.mode == "hybrid":
                report.profile = "process"
                options = prepared[0][1]
                probe_directory = Path(directory) / "entrypoint"
                probe_directory.mkdir()

                def entrypoint():
                    options.cwd = options.cwd or str(probe_directory)
                    settings = merge(DEFAULT_ARGS, options.init_args)
                    settings.update(save_path=str(probe_directory / "sampler.pt"), load_path=None)
                    with process_worker(options, settings, options.domain, {"kind": "fresh"}) as worker:
                        trajectory = checker.drive(worker, options.domain, options, max_samples=16)
                        state = worker.snapshot()
                        worker.acknowledge(state)
                    return f"{trajectory.samples} valid samples; feedback, snapshot/commit and clean shutdown"

                checker.Report.check(report, "Real worker entry point", "required", entrypoint)
                options.cwd = None if options.cwd == str(probe_directory) else options.cwd
            elif args.mode == "native":
                report.profile = "process"
                report.add("Real worker entry point", "optional", "SKIP", "--mode native requested")
            if args.mode != "process":
                import_started = time.monotonic()
                checker.Worker = native_worker_factory(checker)
                import torch
                threads = torch.get_num_threads()
                torch.set_num_threads(1)
                native_import_seconds = time.monotonic() - import_started
                print(f"Native runtime imported once in {native_import_seconds:.2f}s. "
                      "Native suites test callback state/serialization; only the entrypoint probe tests process shutdown.", flush=True)
            for profile, options in prepared:
                run(checker, options, profile, Path(directory), report)
        except KeyboardInterrupt:
            interrupted = True
            report.add("Interrupted", "required", "INCONCLUSIVE", "sampler processes stopped")
        except Exception as exc:
            report.add("Test runner", "required", "FAIL", f"{type(exc).__name__}: {exc}")
        finally:
            if native_import_seconds is not None:
                torch.set_num_threads(threads)
        code = report.finish()
        print(f"Elapsed: {time.monotonic() - started:.2f}s; mode={args.mode}", flush=True)
    return 130 if interrupted else code


if __name__ == "__main__":
    raise SystemExit(main())
