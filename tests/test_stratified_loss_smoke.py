"""Compare sign-stratified 3D Sine training with only loss.stratified changed.

Run with pytest, or print a longer comparison from the repository root::

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
        .venv/bin/python tests/test_stratified_loss_smoke.py

Both proposals have one two-valued sign axis. The existing SineIntegrand
evaluates only the continuous coordinates; Feedback applies GammaBoard's sign
mask. This is not a comparison against removing the sign axis entirely.
The nonzero offset makes the positive/negative targets asymmetric. No assertion
assumes a short stochastic training run must improve the variance.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

import numpy as np
import pytest
import torch

from gammaboard_process import Feedback, GenerationStatus, RectangularDomain, StratumAssignments
from gammaboard_sampler import GammaBoardSampler
from glnis.core.integrand import SineIntegrand


def sign_feedback(integrand, batch):
    values = integrand(batch.xs_continuous)
    # 0 = positive, 1 = negative. Requested signs come from the proposal.
    requested = batch.xs_discrete[:, 0].copy()
    actual = (values < 0).astype(np.int64)
    return Feedback(values, StratumAssignments(((0,), (1,)), requested, actual))


def run_case(directory, *, stratified, normalize, seed, steps, window, evaluation_samples,
             offset, loss_kind="kl_divergence", stratum_weights="variance", flow_layers=2,
             flow_units=32, device="cpu", max_batch_size=128, generation_batch_size=137):
    requested_device = torch.device(device)
    if requested_device.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda:<index>")
    integrand = SineIntegrand(continuous_dims=3, omega=1, offset=offset)
    domain = RectangularDomain((2,), 3, strata_dims=1)
    settings = {
        "save_path": str(directory / f"stratified-{stratified}-{stratum_weights}.pt"),
        "module": {
            "kind": "mixed flow",
            "flow": {"spline": {"kind": "rqs", "bins": 6},
                     "subnet": {"kind": "mlp", "layers": flow_layers, "units": flow_units}},
            "discrete": {"kind": "transformer", "embedding_dim": 16, "feedforward_dim": 32,
                         "heads": 2, "layers": 1,
                         "subnet": {"kind": "mlp", "layers": 2, "units": 16}},
        },
        "orchestrator": {
            "seed": seed, "training_steps": steps, "training_batch_size": window,
            "max_batch_size": max_batch_size, "use_gpu": requested_device.type == "cuda", "use_f64": True,
            "gpu_id": requested_device.index or 0,
            "learning_rate": .001, "scheduler": False,
            "loss": {"kind": loss_kind, "stratified": stratified,
                     "stratum_weights": stratum_weights,
                     "normalize_across_training_steps": normalize},
        },
    }
    sampler = GammaBoardSampler(domain=domain, **settings)
    expected_device = torch.device(f"cuda:{requested_device.index or 0}") if requested_device.type == "cuda" else requested_device
    assert sampler.orchestrator.device == expected_device, "requested accelerator is unavailable"
    initial = deepcopy(sampler.orchestrator.module.state_dict())
    initial_digest = hashlib.sha256(b"".join(
        tensor.cpu().numpy().tobytes() for tensor in initial.values()
    )).hexdigest()
    training_counts = np.zeros(2, dtype=np.int64)
    if requested_device.type == "cuda":
        torch.cuda.synchronize(expected_device)
    started = perf_counter()
    for _ in range(steps):
        # Fragment both generation and feedback, preserving positional order.
        remaining = window
        while remaining:
            batch = sampler.generate(min(generation_batch_size, remaining))
            assert not isinstance(batch, GenerationStatus), "unexpected status during training"
            feedback = sign_feedback(integrand, batch)
            np.add.at(training_counts, batch.xs_discrete[:, 0], 1)
            split = max(1, len(batch.weights) // 3)
            for start, stop in ((0, split), (split, len(batch.weights))):
                if start == stop:
                    continue
                sampler.feedback(Feedback(
                    feedback.unmasked_values[start:stop],
                    StratumAssignments(((0,), (1,)),
                                       feedback.strata.requested_labels[start:stop],
                                       feedback.strata.actual_labels[start:stop]),
                ))
            remaining -= len(batch.weights)

    if requested_device.type == "cuda":
        torch.cuda.synchronize(expected_device)
    training_seconds = perf_counter() - started

    status = sampler.training_status
    assert status.step == steps
    assert len(status.loss_history) == steps
    assert all(loss is not None and np.isfinite(loss) for loss in status.loss_history)
    assert training_counts.min() > 0, "both requested signs must participate"
    assert any(not torch.equal(tensor, sampler.orchestrator.module.state_dict()[name])
               for name, tensor in initial.items()), "training did not update the proposal"

    # The current process lifecycle hands training to inference through snapshot.
    assert sampler.generate(1) is GenerationStatus.FINISHED
    snapshot = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=snapshot)
    assert Path(settings["save_path"]).is_file()
    assert status.inference

    contributions, requested_signs, matched_signs = [], [], []
    remaining = evaluation_samples
    while remaining:
        batch = sampler.generate(remaining)
        assert not isinstance(batch, GenerationStatus), "inference did not start after snapshot"
        assert batch.training_remaining is None
        density = sampler.pdf(batch.xs_discrete, batch.xs_continuous)
        assert density is not None
        np.testing.assert_allclose(density * batch.weights, 1., rtol=1e-9, atol=1e-9)
        feedback = sign_feedback(integrand, batch)
        contributions.append(feedback.values * batch.weights)
        requested_signs.append(feedback.strata.requested_labels)
        matched_signs.append(feedback.strata.requested_labels == feedback.strata.actual_labels)
        remaining -= len(batch.weights)
    weighted = np.concatenate(contributions)
    requested = np.concatenate(requested_signs)
    matched = np.concatenate(matched_signs)
    assert np.isfinite(weighted).all()
    counts = np.bincount(requested, minlength=2)
    assert counts.min() > 1
    estimates = np.bincount(requested, weights=weighted, minlength=2) / evaluation_samples
    assert estimates[0] > 0 and estimates[1] < 0
    mean = float(weighted.mean())
    variance = float(weighted.var(ddof=1))
    error = float(np.sqrt(variance / evaluation_samples))
    assert abs(mean - offset) < max(8 * error, .01), "integral disagrees with the analytic offset"
    mass = sampler.discrete_mass([{0: 0}, {0: 1}])
    np.testing.assert_allclose(sum(mass), 1., rtol=1e-12, atol=1e-12)
    conditional_means = np.array([weighted[requested == sign].mean() for sign in (0, 1)])
    conditional_variances = np.array([weighted[requested == sign].var(ddof=1) for sign in (0, 1)])
    stratum_integrals = np.array(mass) * conditional_means
    stratified_error = float(np.sqrt(np.sum(np.square(mass) * conditional_variances / counts)))
    stratified_mean = float(stratum_integrals.sum())
    assert abs(stratified_mean - offset) < max(8 * stratified_error, .01)
    return {
        "stratified": stratified, "normalize_across_training_steps": normalize,
        "stratum_weights": stratum_weights, "seed": seed, "settings": settings,
        "device": str(expected_device), "training_seconds": training_seconds,
        "parameters": sum(parameter.numel() for parameter in sampler.orchestrator.module.parameters()),
        "initial_parameters_sha256": initial_digest, "training_steps": status.step,
        "training_counts": training_counts.tolist(), "loss_history": status.loss_history,
        "evaluation_samples": evaluation_samples, "target_integral": offset,
        "integral": mean, "standard_error": error, "estimator_variance": variance,
        "sign_integrals": estimates.tolist(), "sign_masses": mass,
        "stratified_integral": stratified_mean, "stratified_standard_error": stratified_error,
        "stratified_estimator_variance": evaluation_samples * stratified_error**2,
        "conditional_sign_integrals": stratum_integrals.tolist(),
        "requested_counts": counts.tolist(), "sign_match_fraction": float(matched.mean()),
    }


def compare(directory, *, stratum_weights="variance", **kwargs):
    # Run both cases even if one fails, and report the failures without skipping.
    results = {}
    strategies = ("uniform", "mass", "variance") if stratum_weights == "all" else (stratum_weights,)
    cases = [(False, "unstratified_loss", "uniform")] + [
        (True, f"stratified_{strategy}" if len(strategies) > 1 else "stratified_loss", strategy)
        for strategy in strategies
    ]
    for stratified, name, strategy in cases:
        try:
            results[name] = run_case(directory, stratified=stratified, stratum_weights=strategy, **kwargs)
        except Exception as exc:
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}
        if str(kwargs.get("device", "cpu")).startswith("cuda"):
            result = results[name]
            print(f"seed={kwargs['seed']} {name}: " + (
                result["error"] if "error" in result else
                f"joint variance={result['estimator_variance']:.6g}, stratified variance={result['stratified_estimator_variance']:.6g}"
            ), file=sys.stderr, flush=True)
    if all("error" not in result for result in results.values()):
        baseline = results["unstratified_loss"]
        for result in results.values():
            assert baseline["initial_parameters_sha256"] == result["initial_parameters_sha256"]
            result["joint_variance_ratio"] = result["estimator_variance"] / baseline["estimator_variance"]
            result["stratified_variance_ratio"] = result["stratified_estimator_variance"] / baseline["stratified_estimator_variance"]
        if len(strategies) == 1:
            results["stratified_to_unstratified_variance_ratio"] = results["stratified_loss"]["joint_variance_ratio"]
    return results


def test_sign_masks_partition_the_existing_three_dimensional_integrand():
    from gammaboard_process import SampleBatch

    integrand = SineIntegrand(continuous_dims=3, omega=1, offset=.2)
    points = np.random.default_rng(42).uniform(size=(128, 3))
    batches = [SampleBatch(np.full((len(points), 1), sign, dtype=np.int64),
                           points.copy(), np.full(len(points), 2.), None) for sign in (0, 1)]
    feedback = [sign_feedback(integrand, batch) for batch in batches]
    # Summing the two counting-measure targets integrates f only once.
    np.testing.assert_array_equal(feedback[0].values + feedback[1].values, integrand(points))
    assert (feedback[0].values >= 0).all()
    assert (feedback[1].values <= 0).all()
    np.testing.assert_array_equal(batches[0].xs_continuous, points)


@pytest.mark.parametrize("normalize", [False, True])
def test_three_dimensional_sine_compares_stratified_and_unstratified_loss(tmp_path, normalize):
    results = compare(tmp_path, normalize=normalize, seed=42, steps=4, window=256,
                      evaluation_samples=2048, offset=.2)
    print(json.dumps(results, indent=2))
    assert all("error" not in results[name] for name in ("unstratified_loss", "stratified_loss")), results
    assert np.isfinite(results["stratified_to_unstratified_variance_ratio"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--evaluation-samples", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", help="repeat the comparison with each initialization seed")
    parser.add_argument("--offset", type=float, default=.2)
    parser.add_argument("--normalize-across-training-steps", action="store_true", dest="normalize")
    parser.add_argument("--loss-kind", choices=("kl_divergence", "rkl_divergence", "variance"), default="kl_divergence")
    parser.add_argument("--stratum-weights", choices=("variance", "mass", "uniform", "all"), default="variance")
    parser.add_argument("--flow-layers", type=int, default=2)
    parser.add_argument("--flow-units", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-batch-size", type=int, default=128)
    parser.add_argument("--generation-batch-size", type=int, default=137)
    parser.add_argument("--output", type=Path, help="also write the full JSON report to this path")
    args = parser.parse_args()
    if (args.steps < 1 or args.window < 4 or args.evaluation_samples < 128 or not 0 <= args.offset < 1
            or min(args.flow_layers, args.flow_units, args.max_batch_size, args.generation_batch_size) < 1):
        parser.error("need positive dimensions/batches, steps >= 1, window >= 4, evaluation-samples >= 128 and 0 <= offset < 1")
    torch.set_num_threads(1)
    settings = vars(args).copy()
    output = settings.pop("output")
    seeds = settings.pop("seeds")
    if seeds is None:
        with tempfile.TemporaryDirectory(prefix="glnis-sine-loss-") as directory:
            report = compare(Path(directory), **settings)
        cases = [report]
    else:
        cases = []
        for seed in seeds:
            settings["seed"] = seed
            with tempfile.TemporaryDirectory(prefix="glnis-sine-loss-") as directory:
                cases.append(compare(Path(directory), **settings))
            print(f"Finished seed {seed}", file=sys.stderr, flush=True)
        report = {"python": platform.python_version(), "torch": torch.__version__,
                  "cuda": torch.version.cuda, "cpu_threads": torch.get_num_threads(),
                  "gpu": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else None,
                  "seeds": seeds, "runs": cases}
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(int(any(isinstance(result, dict) and "error" in result
                            for case in cases for result in case.values())))
