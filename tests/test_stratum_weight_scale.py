"""Stratified objectives do not depend on the integrand's units.

The stratum multipliers carry those units (squared for ``variance``); their weights are
normalized to unit sum, so a global positive or negative scale of the feedback leaves
the loss, its gradients and Adam's trajectory unchanged: exactly for powers of two.
"""
import math

import numpy as np
import pytest
import torch

from gammaboard_process import Feedback, RectangularDomain, StratumAssignments
from gammaboard_sampler import GammaBoardSampler
from glnis.core.nn.losses import Loss
from glnis.utils.types import RectangularTrainingStatus, TrainingResult

STRATEGIES = ["variance", "mass", "uniform"]
EXACT_SCALES = [2. ** -17, 2. ** 20, -2. ** -17]
SCALES = EXACT_SCALES + [1e-5, 1e6, -1e-5]
DTYPES = [torch.float32, torch.float64]


def window(dtype, scale, strata=(0, 0, 0, 1, 1, 1, 1, 2, 2, 2), seed=3):
    """Three strata with signed and zero targets."""
    rng = np.random.default_rng(seed)
    n = len(strata)
    q = rng.uniform(.2, 2., n)
    values = rng.normal(size=n) * (1 + np.asarray(strata))
    values[[1, 5]] = 0.
    values[8:] = values[7]
    status = RectangularTrainingStatus(1, n, strat_cardinalities=(3,))
    status.to(torch.device("cpu"), dtype)
    status.add_generation_data(torch.as_tensor(rng.uniform(size=(n, 1)), dtype=dtype), torch.as_tensor(q, dtype=dtype),
                               np.asarray(strata)[:, None])
    status.add_feedback_data(scale * values)
    return status


def loss_and_gradient(status, strategy, **loss):
    logits = torch.zeros(status.training_batch_size, dtype=status.generated_probs.dtype, requires_grad=True)
    q_test = status.generated_probs * torch.exp(logits - logits.mean())
    value = Loss.from_kwargs(kind=loss.pop("kind", "kl_divergence"), stratified=True, stratum_weights=strategy,
                             **loss)(status, q_test)
    gradient, = torch.autograd.grad(value, logits)
    return value.detach(), gradient


def oracle(status, strategy, threshold=None):
    """Independent float64 NumPy KL objective: normalized multipliers times per-stratum KL."""
    f = np.abs(status.ingested_weights.double().numpy())
    q = status.generated_probs.double().numpy()
    labels = status.generated_strata[:, 0]
    weights, losses = [], []
    for s in np.unique(labels):
        select = labels == s
        w = f[select] / q[select]
        a = {"variance": np.var(w, ddof=1) if select.sum() > 1 else 0., "mass": w.mean(), "uniform": 1.}[strategy]
        weights.append(select.sum() * a)
        if select.sum() <= 1:
            losses.append(0.)
            continue
        w = w / max(w.mean(), np.finfo(np.float64).eps)
        if threshold is not None:
            w = threshold * np.arcsinh(w / threshold)
        losses.append(np.mean(w * (np.log(w * q[select] + np.finfo(np.float64).eps) - np.log(q[select]))))
    weights = np.asarray(weights)
    return float(weights @ losses / weights.sum()) if weights.sum() else 0.


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("threshold", [None, 30.])
def test_stratified_loss_matches_normalized_oracle(strategy, threshold):
    status = window(torch.float64, 1e-5)
    value, _ = loss_and_gradient(status, strategy, threshold=threshold)
    assert value.item() == pytest.approx(oracle(status, strategy, threshold), rel=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("kind", ["kl_divergence", "rkl_divergence"])
def test_global_feedback_scale_leaves_stratified_loss_and_gradient_unchanged(dtype, strategy, scale, kind):
    reference = loss_and_gradient(window(dtype, 1.), strategy, kind=kind)
    actual = loss_and_gradient(window(dtype, scale), strategy, kind=kind)
    assert all(torch.isfinite(t).all() for t in actual) and reference[1].abs().max() > 0
    if scale in EXACT_SCALES:
        assert all(torch.equal(a, r) for a, r in zip(actual, reference))
    else:
        tolerance = {torch.float32: 1e-5, torch.float64: 1e-12}[dtype]
        for a, r in zip(actual, reference):
            torch.testing.assert_close(a, r, rtol=tolerance, atol=tolerance * r.abs().max())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scale", [1., 1e-5, 1e6, -2. ** 20])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_categorical_mass_gradient_is_unit_normalized_at_any_scale(dtype, scale, strategy):
    indices = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1])
    sampling_mass = torch.tensor([.25, .75], dtype=dtype)
    target = torch.tensor([.4, .6], dtype=dtype)
    status = RectangularTrainingStatus(1, len(indices), strat_cardinalities=(2,))
    status.to(torch.device("cpu"), dtype)
    status.add_generation_data(indices[:, None].to(dtype), sampling_mass[indices], indices[:, None].numpy())
    status.add_feedback_data(scale * target[indices].double().numpy())
    logits = torch.tensor([.1, -.2], dtype=dtype, requires_grad=True)
    probability = logits.softmax(0)
    loss = Loss.from_kwargs(kind="kl_divergence", stratified=True, stratum_weights=strategy)(status, probability[indices])
    actual, = torch.autograd.grad(loss, logits)
    expected = {"mass": probability.detach() - target, "uniform": probability.detach() - sampling_mass,
                "variance": torch.zeros_like(probability)}[strategy]
    torch.testing.assert_close(actual, expected)
    if strategy == "variance":
        # Constant values in every stratum: exact zero, but still differentiable.
        assert loss.item() == 0. and torch.equal(actual, torch.zeros_like(actual))


def statistics(values):
    result = TrainingResult()
    result.add_values(np.asarray(values, dtype=np.float64))
    return result


@pytest.mark.parametrize("strategy,low,high", [
    # Statistics accept window values up to 2^-40 * sqrt(max), about 1.2e142, and keep
    # sums of squares, whose underflow below about 1e-154 is outside the loss.
    ("variance", 1e-150, 1e-140),   # unnormalized, about 1e-280: no Adam step
    ("variance", 1e130, 1e140),     # unnormalized, overflows float32 and Adam's squares
    ("variance", 1e-150, 1e140),    # the ratio of variances, 1e-580, underflows to zero
    ("mass", 1e-300, 1e-290),
    ("mass", 1e120, 1e140),
])
def test_weights_keep_the_multiplier_ratios_at_extreme_scales(strategy, low, high):
    loss = Loss.from_kwargs(kind="kl_divergence", stratified=True, stratum_weights=strategy)
    strata = [(statistics([low, 2 * low, 4 * low]), 3), (statistics([high, 3 * high]), 5),
              (statistics([1e141, -3e141]), 0), (statistics([7 * low]), 1)]   # absent; single value
    weights = loss._stratum_weights(strata)
    if strategy == "variance":
        ratio = (np.std([1., 2., 4.], ddof=1) * low / (np.std([1., 3.], ddof=1) * high)) ** 2
        n_a = [3 * ratio, 5., 0., 0.]
    else:
        n_a = [3 * np.mean([1, 2, 4]) * low / (2 * high), 5., 0., 1 * 7 * low / (2 * high)]
    expected = np.asarray(n_a) / sum(n_a)
    assert all(math.isfinite(w) and w >= 0 for w in weights) and sum(weights) == pytest.approx(1)
    np.testing.assert_allclose(weights, expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_absent_and_vanishing_strata(strategy):
    loss = Loss.from_kwargs(kind="kl_divergence", stratified=True, stratum_weights=strategy)
    zero = loss._stratum_weights([(statistics([0., 0.]), 2), (statistics([5., 5.]), 0)])
    if strategy == "uniform":
        assert zero == [1., 0.]
    else:
        assert zero == [0., 0.]
    assert loss._stratum_weights([(statistics([1., 3.]), 0)]) == [0.]


@pytest.mark.parametrize("strategy", ["variance", "mass"])
@pytest.mark.parametrize("bad", [math.inf, math.nan])
def test_nonfinite_multiplier_gives_a_nonfinite_loss(strategy, bad):
    status = window(torch.float64, 1.)
    stratum = status.result._strat_dict[(1,)].abs_result
    if strategy == "variance":
        stratum._m2 = bad
    else:
        stratum.mean = bad
    value, _ = loss_and_gradient(status, strategy)
    assert not math.isfinite(value.item())


def test_restricted_strata_are_partial_sums_of_the_full_loss():
    status = window(torch.float64, 1e-5)
    logits = torch.zeros(status.training_batch_size, requires_grad=True)
    q_test = status.generated_probs * torch.exp(logits)
    loss = Loss.from_kwargs(kind="kl_divergence", stratified=True)
    parts = [loss(status, q_test, restrict_to_strata=[(s,)]) for s in range(3)]
    torch.testing.assert_close(sum(parts), loss(status, q_test), rtol=1e-15, atol=0)


MODULE = {"kind": "mixed flow", "flow": {"kind": "coupling", "spline": {"kind": "rqs", "bins": 4},
                                         "subnet": {"kind": "mlp", "layers": 2, "units": 8}}}


def trajectory(scale, *, use_f64, stratified=True, strategy="variance", steps=3):
    """Parameters after each Adam step; signed feedback, masked where the sign differs from the request."""
    sampler = GammaBoardSampler(
        domain=RectangularDomain((2,), 2, strata_dims=1), module=MODULE,
        orchestrator={"seed": 5, "training_steps": steps, "training_batch_size": 64, "use_gpu": False,
                      "use_f64": use_f64, "scheduler": None, "learning_rate": 1e-3,
                      "loss": {"kind": "kl_divergence", "threshold": 30.0, "stratified": stratified,
                               "normalize_across_training_steps": True, "stratum_weights": strategy}})
    parameters = lambda: torch.cat([p.detach().ravel().clone() for p in sampler.orchestrator.module.parameters()])
    states = [parameters()]
    for _ in range(steps):
        batch = sampler.generate(64)
        values = np.sin(5 * batch.xs_continuous).sum(axis=1) + .3
        sampler.feedback(Feedback(scale * values, StratumAssignments(((0,), (1,)), batch.xs_discrete[:, 0],
                                                                     (values > 0).astype(int))))
        states.append(parameters())
    assert all(np.isfinite(sampler.training_status.loss_history))
    return torch.stack(states), sampler.training_status.loss_history


@pytest.mark.parametrize("use_f64", [False, True])
@pytest.mark.parametrize("scale", SCALES)
def test_adam_trajectory_does_not_depend_on_feedback_units(use_f64, scale):
    reference, reference_losses = trajectory(1., use_f64=use_f64)
    actual, losses = trajectory(scale, use_f64=use_f64)
    if scale in EXACT_SCALES:
        assert torch.equal(actual, reference) and losses == reference_losses
    else:
        # In float32, Adam normalizes near-zero gradients whose rounding differs.
        tolerance = 1e-3 if not use_f64 else 1e-9
        torch.testing.assert_close(actual, reference, rtol=0, atol=tolerance * 1e-3)   # times the learning rate
        np.testing.assert_allclose(losses, reference_losses, rtol=tolerance / 10)
    # Steps are comparable to the joint objective's, whose weights were always normalized.
    joint, _ = trajectory(scale, use_f64=use_f64, stratified=False)
    step, joint_step = (float((s[1] - s[0]).square().mean().sqrt()) for s in (actual, joint))
    assert .3 < step / joint_step < 3
