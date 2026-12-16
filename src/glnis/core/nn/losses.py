"""Importance-sampling objectives, selected by configuration ``kind``."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal
import math

import torch

from glnis.utils.types import BuildFromKind, Config, RectangularTrainingStatus, TrainingResult, StratifiedTrainingResult


@dataclass
class LossConfig(Config):
    threshold: float | None = None
    normalize_across_training_steps: bool = False
    stratified: bool = False
    stratum_weights: Literal["variance", "mass", "uniform"] = "variance"

    def __post_init__(self):
        if self.threshold is not None and (not math.isfinite(self.threshold) or self.threshold <= 0):
            raise ValueError("loss.threshold must be positive and finite")
        if type(self.normalize_across_training_steps) is not bool:
            raise ValueError("loss.normalize_across_training_steps must be bool")
        if type(self.stratified) is not bool:
            raise ValueError("loss.stratified must be bool")
        if self.stratum_weights not in ("variance", "mass", "uniform"):
            raise ValueError(f"Unknown stratum weight type: {self.stratum_weights!r}")


class Loss(BuildFromKind, ABC):
    KIND = "loss base"
    DEFAULT_KIND = "kl_divergence"

    def __init__(self, **kwargs):
        self.cfg: LossConfig = LossConfig.from_kwargs(**kwargs)

    def __call__(self, status: RectangularTrainingStatus, q_test: torch.Tensor, restrict_to_strata: list[tuple[int, ...]] | None = None) -> torch.Tensor:
        """Compute the loss given the training status and test distribution.

        Args:
            status: The current training status containing ingested weights and generated probabilities.
            q_test: The test distribution tensor.

        Returns:
            The computed loss.
        """
        assert status.training_batch_size == q_test.shape[0], "Mismatch between training batch size and q_test size."
        
        if not self.cfg.stratified or status._strat_dim == 0:
            f_true = status.ingested_weights.detach()
            q_sample = status.generated_probs.detach()
            return self._compute_loss(f_true, q_sample, q_test, status.result.result)

        strata = list(status.iter_strata(q_test))
        weights = self._stratum_weights([(res, f_true.shape[0]) for _, res, f_true, _, _ in strata])
        total_loss: torch.Tensor | None = None
        for (strat, res, f_true, q_sample, q_test), stratum_wgt in zip(strata, weights):
            if restrict_to_strata is not None and strat not in restrict_to_strata:
                continue
            loss = self._compute_loss(f_true, q_sample, q_test, res)
            if not torch.isfinite(loss):
                return loss # Orchestrator is responsible for skipping optimization step.
            loss *= stratum_wgt
            if total_loss is None:
                total_loss = loss
            else:
                total_loss += loss

        if total_loss is None:
            raise ValueError("No strata were processed. Check restrict_to_strata and the generated strata.")
        return total_loss

    def _stratum_weights(self, strata: list[tuple[TrainingResult, int]]) -> list[float]:
        """Weights ``n_s * a_s / sum_t n_t * a_t`` of all strata in the window, from ``(statistics, n_s)``.

        Only the ratios of the multipliers ``a_s`` define the objective. Their scale, the
        integrand's units (squared for ``variance``), would set Adam's steps against its
        ``eps`` and could overflow its squared gradients. Dividing by the largest base
        before ``variance`` squares it keeps every intermediate within ``[0, n]``. If all
        multipliers vanish, so do the weights and the gradient; nonfinite ones give NaN.
        """
        match self.cfg.stratum_weights:
            case "variance":
                bases, power = [res.abs_result.std for res, _ in strata], 2
            case "mass":
                bases, power = [res.abs_result.mean for res, _ in strata], 1
            case "uniform":
                bases, power = [1.0] * len(strata), 1
            case _:
                raise ValueError(f"Unknown stratum weight type: {self.cfg.stratum_weights}")
        present = [base for base, (_, count) in zip(bases, strata) if count > 0]
        if not all(math.isfinite(base) for base in present):
            return [math.nan] * len(strata)
        largest = max(present, default=0.0)
        if largest == 0:
            return [0.0] * len(strata)
        scaled = [count * (base / largest) ** power if count > 0 else 0.0 for base, (_, count) in zip(bases, strata)]
        total = sum(scaled)
        return [value / total for value in scaled]

    @abstractmethod
    def _compute_loss(self, f_true, q_sample, q_test, training_result: TrainingResult) -> torch.Tensor:
        pass

    @staticmethod
    def _softclip(x: torch.Tensor, threshold: float = 30.0) -> torch.Tensor:
        return threshold * torch.arcsinh(x / threshold)

    @staticmethod
    def _dtype_epsilon(tensor: torch.Tensor) -> float:
        return torch.finfo(tensor.dtype).eps

    @staticmethod
    def _normalized_weight(training_result: TrainingResult, f_true, q_sample, normalize_across_training_steps) -> torch.Tensor:
        weight = f_true / q_sample
        norm = training_result.abs_result.mean if normalize_across_training_steps else weight.mean()
        return weight / max(float(norm), Loss._dtype_epsilon(f_true))


class KLDivergence(Loss):
    KIND = "kl_divergence"

    def _compute_loss(self, f_true, q_sample, q_test, training_result: TrainingResult) -> torch.Tensor:
        if f_true.shape[0] <= 1:
            return torch.tensor(0.0, device=f_true.device, dtype=f_true.dtype)
        f_true = f_true.abs()
        weight = Loss._normalized_weight(training_result, f_true, q_sample, self.cfg.normalize_across_training_steps)
        if self.cfg.threshold is not None:
            weight = Loss._softclip(weight, self.cfg.threshold)
        log_q = torch.log(q_test.clamp_min(torch.finfo(q_test.dtype).tiny))
        log_f = torch.log(weight * q_sample + Loss._dtype_epsilon(f_true))
        return torch.mean(weight * (log_f - log_q))


class ReverseKLDivergence(Loss):
    KIND = "rkl_divergence"

    def _compute_loss(self, f_true, q_sample, q_test, training_result: TrainingResult) -> torch.Tensor:
        if f_true.shape[0] <= 1:
            return torch.tensor(0.0, device=f_true.device, dtype=f_true.dtype)
        f_true = f_true.abs()
        if not torch.any(f_true):
            return q_test.sum() * 0
        weight = Loss._normalized_weight(training_result, f_true, q_sample, self.cfg.normalize_across_training_steps)
        if self.cfg.threshold is not None:
            weight = Loss._softclip(weight, self.cfg.threshold)
        ratio = q_test / q_sample
        log_q = torch.log(q_test.clamp_min(torch.finfo(q_test.dtype).tiny))
        log_f = torch.log((weight * q_sample).clamp_min(Loss._dtype_epsilon(weight)))
        return torch.mean(ratio * (log_q - log_f))


class Variance(Loss):
    KIND = "variance"

    def _compute_loss(self, f_true, q_sample, q_test, training_result: TrainingResult) -> torch.Tensor:
        if f_true.shape[0] <= 1:
            return torch.tensor(0.0, device=f_true.device, dtype=f_true.dtype)
        if self.cfg.normalize_across_training_steps:
            mean = training_result.result.mean
            abs_integral = training_result.abs_result.mean + Loss._dtype_epsilon(f_true)
        else:
            weight = f_true / q_sample
            mean = weight.mean()
            abs_integral = weight.abs().mean() + Loss._dtype_epsilon(f_true)
        # TODO: Think about how to interact with thresholding.

        ratio = q_test / q_sample
        sq = (f_true / q_test - mean) ** 2
        return (
            torch.mean(sq * ratio)
            if len(f_true) > 0
            else torch.tensor(0.0, device=f_true.device, dtype=f_true.dtype)
        ) / abs_integral**2
