#!/usr/bin/env python3
"""Run GammaBoard's sampler checks, importing the neural runtime only once.

From the repository root:
    .venv/bin/python tests/check_gammaboard_api.py
    .venv/bin/python tests/check_gammaboard_api.py --profile training --feedback signed
    .venv/bin/python tests/check_gammaboard_api.py --mode process --time-limit 600

Default hybrid mode checks the real worker executable once, then reuses the
reference suite against fresh native GammaBoardProcessSampler objects through the SDK's
normal callback dispatcher. Native mode omits the executable probe; process mode
keeps separate processes for every reference scenario. Native checks preserve
JSON/binary serialization, but do not prove process isolation or enforce per-call
RPC timeouts. Every worker still constructs a separate sampler; a simulated crash
drops it without further callbacks. Imports are reused, and caller PyTorch RNG
states restored.

The reference check_sampler.py and check_common.py are loaded from --gammaboard
(default ../gammaboard). Its checks, pass/fail reporting and weighted toy feedback
(values multiplied by the returned sample weights, as GammaBoard sends them) are
reused unchanged: one fresh source per profile, then restored checkpoints.
Recovery-without-notice checks still omit acknowledgement and retain any
resulting failure.

Training and frozen sign-stratified inference profiles run by default, with
numerical replay on a stratified domain, so feedback carries GammaBoard's stratum
labels. The training profile's reference stage check hands its proposal to a
frozen inference stage; the inference profile starts from the initial proposal.
A final row per profile reports whether any draw had nonuniform weights 1/q.
All checkpoint paths are disposable and cleaned up; no server/database is used.
Upstream options such as --init-args, --stage-init-args, --domain, --feedback,
--timeout, --rtol and --atol are forwarded after these defaults, so they take
precedence. --command controls the actual process probe/full-process checks; native checks always use this
installation's GammaBoardProcessSampler. Exit codes: 0 success, 1 failures, 2 setup or
inconclusive required checks, 130 interrupted. Optional skips remain explicit.
"""

from __future__ import annotations

import argparse
from contextlib import chdir, nullcontext
from copy import copy, deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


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
# Two strata and a further discrete axis: feedback carries stratum labels, and
# inference can require complete stratum masses.
DOMAIN = {"rectangular": {"discrete_cardinalities": [2, 3], "continuous_dims": 2, "strata_dims": 1}}
# Hand the trained proposal to frozen inference; restart a frozen source as is.
STAGE_ARGS = {"training": {"orchestrator": {"training_steps": 0}}, "inference": {}}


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


def weight_spread(checker):
    """Record the largest max/min ratio of positive weights per draw kind.

    Weighted feedback only differs from a constant multiple of raw feedback
    when the proposal density q varies within a draw.
    """
    decode, spread = checker.decode_draw, {}

    def decode_draw(domain, limit, result, binary):
        batch = decode(domain, limit, result, binary)
        weights = [] if batch is None else batch.weights[batch.weights > 0]
        if len(weights):
            kind = "inference" if result.get("training_remaining") is None else "training"
            spread[kind] = max(spread.get(kind, 1.0), float(weights.max() / weights.min()))
        return batch

    checker.decode_draw = decode_draw
    return spread


def native_worker_factory(checker):
    """Use the installed SDK dispatcher without ProtocolIo's stdout redirection."""
    import torch
    from gammaboard_process.protocol import PROTOCOL
    from gammaboard_process.runners import _SamplerWorker
    from gammaboard_sampler import GammaBoardProcessSampler

    class Dispatch(_SamplerWorker):
        def __init__(self):
            self.target = GammaBoardProcessSampler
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
                # As for executable workers, optional callbacks are probed
                # through the protocol rather than by inspecting overrides.
                self.hooks = {"checkpoint_committed": self.initialized.get("checkpoint_committed") is True}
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

        # A lost commit notice: release the sampler without any further callback.
        crash = close

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.close()

    return NativeWorker


def run(checker, options, profile, root, report, spread):
    report.profile = profile
    directory = root / profile
    directory.mkdir()
    # As in the reference, one source is restored throughout; only the output
    # paths are replaced, by disposable source and stage artifacts.
    options.init_args = merge(DEFAULT_ARGS, options.init_args)
    if profile == "inference":
        options.init_args["orchestrator"]["training_steps"] = 0
    options.init_args["save_path"] = str(directory / "sampler.pt")
    options.stage_init_args = merge(options.stage_init_args, {"save_path": str(directory / "stage.pt")})
    options.cwd = options.cwd or str(directory)
    print(f"\nProfile: {profile}")
    print("Command:", json.dumps(options.command))
    print("Domain:", json.dumps(options.domain.to_dict(), sort_keys=True))
    print("Constructor settings:", json.dumps(options.init_args, sort_keys=True))
    print("Stage settings:", json.dumps(options.stage_init_args, sort_keys=True))
    print(f"Feedback: weighted reference {options.feedback} values; numerical replay "
          f"{'enabled' if options.compare_replay else 'disabled'} (rtol={options.rtol}, atol={options.atol})", flush=True)
    spread.clear()
    checker.Suite(options, report).run()
    ratios = ", ".join(f"{kind} draws {ratio:.6g}" for kind, ratio in sorted(spread.items()))
    report.add("Nonuniform proposal weights", "conditional",
               "PASS" if any(ratio > 1 + 1e-6 for ratio in spread.values()) else "INCONCLUSIVE",
               f"largest per-draw max/min weight ratio: {ratios or 'no draws'}")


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
    spread = weight_spread(checker)

    class Report(checker.Report):
        def add(self, name, importance, status, detail):
            if args.mode != "process" and self.profile != "process":
                detail = str(detail).replace("clean shutdown", "native instance released")
            super().add(f"{self.profile}: {name}", importance, status, detail)

    report = Report()
    report.profile = "setup"
    profiles = ("training", "inference") if args.profile == "all" else (args.profile,)
    prepared = []
    for profile in profiles:
        defaults = ["--command", json.dumps([sys.executable, "-u", "-m", "run_sampler"]),
                    "--domain", json.dumps(DOMAIN), "--stage-init-args", json.dumps(STAGE_ARGS[profile]),
                    "--compare-replay", "--max-calls", "128", "--time-limit", "600"]
        if profile == "inference":
            defaults.append("--require-stratified")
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
                    probe = copy(options)
                    probe.cwd = options.cwd or str(probe_directory)
                    probe.max_samples = 16
                    settings = merge(DEFAULT_ARGS, options.init_args)
                    settings.update(save_path=str(probe_directory / "sampler.pt"), load_path=None)
                    with process_worker(probe, settings, options.domain, {"kind": "fresh"}) as worker:
                        trajectory = checker.drive(worker, options.domain, probe)
                        state = worker.snapshot()
                        worker.acknowledge(state)
                    return f"{trajectory.samples} valid samples; feedback, snapshot/commit and clean shutdown"

                report.check("Real worker entry point", "required", entrypoint)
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
                run(checker, options, profile, Path(directory), report, spread)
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
