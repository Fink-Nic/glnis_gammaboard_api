"""Importance-sampling objectives, selected by configuration ``kind``."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
import math

import torch
from torch._tensor import Tensor

from glnis.utils.types import BuildFromKind, Config, TrainingResult, StratifiedTrainingResult

if TYPE_CHECKING:
    from glnis.core.nn.training import TrainingBatch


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


class Loss(BuildFromKind, ABC):
    KIND = "loss base"
    DEFAULT_KIND = "kl_divergence"

    def __init__(self, **kwargs):
        self.cfg: LossConfig = LossConfig.from_kwargs(**kwargs)

    def __call__(self, batch: "TrainingBatch", q_test: Tensor, statistics: StratifiedTrainingResult,
                 restrict_to_strata: list[tuple[int, ...]] | None = None) -> Tensor:
        """Compute the loss of a training batch under the current proposal.

        Args:
            batch: Feedback values, the densities the points were drawn from,
                strata and optional per-point estimator weights.
            q_test: Current proposal density at the batch points.
            statistics: Running training statistics of evaluated points.

        Returns:
            The computed loss.
        """
        assert len(batch) == q_test.shape[0], "Mismatch between training batch size and q_test size."
        weights = batch.estimator_weights

        if not self.cfg.stratified or len(statistics.strat_cardinalities) == 0:
            f_true = batch.values.detach()
            q_sample = batch.densities.detach()
            return self._compute_loss(f_true, q_sample, q_test, statistics.result, weights)

        n_points = q_test.shape[0]
        total_loss: Tensor | None = None
        for strat, res, f_true, q_sample, q_test, stratum_weights in batch.iter_strata(q_test, statistics):
            if restrict_to_strata is not None and strat not in restrict_to_strata:
                continue
            loss = self._compute_loss(f_true, q_sample, q_test, res, stratum_weights)
            if not torch.isfinite(loss):
                return loss # Orchestrator is responsible for skipping optimization step.
            if weights is None or stratum_weights is None:
                stratum_wgt = f_true.shape[0] / n_points
            else:
                stratum_wgt = float(stratum_weights.sum() / weights.sum())
            
            match self.cfg.stratum_weights:
                case "variance":
                    stratum_wgt *= res.abs_result.std**2
                case "mass":
                    stratum_wgt *= res.abs_result.mean
                case "uniform":
                    pass
                case _:
                    raise ValueError(f"Unknown stratum weight type: {self.cfg.stratum_weights}")
            loss *= stratum_wgt
            if total_loss is None:
                total_loss = loss
            else:
                total_loss += loss

        if total_loss is None:
            raise ValueError("No strata were processed. Check restrict_to_strata and the generated strata.")
        return total_loss
        

    @abstractmethod
    def _compute_loss(self, f_true: Tensor, q_sample: Tensor, q_test: Tensor, training_result: TrainingResult,
                      weights: Tensor | None = None) -> Tensor:
        """Per-point objective; ``weights`` are estimator weights (``None`` = uniform)."""
        pass

    @staticmethod
    def _mean(values: Tensor, weights: Tensor | None) -> Tensor:
        return torch.mean(values) if weights is None else (weights * values).sum() / weights.sum()

    @staticmethod
    def _softclip(x: Tensor, threshold: float = 30.0) -> Tensor:
        return threshold * torch.arcsinh(x / threshold)

    @staticmethod
    def _dtype_epsilon(tensor: Tensor) -> float:
        return torch.finfo(tensor.dtype).eps

    @staticmethod
    def _normalized_weight(training_result: TrainingResult, f_true, q_sample, normalize_across_training_steps,
                           weights: Tensor | None = None) -> Tensor:
        weight = f_true / q_sample
        norm = training_result.abs_result.mean if normalize_across_training_steps else Loss._mean(weight, weights)
        return weight / max(float(norm), Loss._dtype_epsilon(f_true))


class KLDivergence(Loss):
    KIND = "kl_divergence"

    def _compute_loss(self, f_true: Tensor, q_sample: Tensor, q_test: Tensor, training_result: TrainingResult, weights=None) -> Tensor:
        if f_true.shape[0] <= 1:
            return torch.tensor(0.0, device=f_true.device, dtype=f_true.dtype)
        f_true = f_true.abs()
        weight = Loss._normalized_weight(training_result, f_true, q_sample,
                                         self.cfg.normalize_across_training_steps, weights)
        if self.cfg.threshold is not None:
            weight = Loss._softclip(weight, self.cfg.threshold)
        log_q = torch.log(q_test.clamp_min(torch.finfo(q_test.dtype).tiny))
        log_f = torch.log(weight * q_sample + Loss._dtype_epsilon(f_true))
        return Loss._mean(weight * (log_f - log_q), weights)


class ReverseKLDivergence(Loss):
    KIND = "rkl_divergence"

    def _compute_loss(self, f_true: Tensor, q_sample: Tensor, q_test: Tensor, training_result: TrainingResult, weights=None) -> Tensor:
        if f_true.shape[0] <= 1:
            return torch.tensor(0.0, device=f_true.device, dtype=f_true.dtype)
        f_true = f_true.abs()
        if not torch.any(f_true):
            return q_test.sum() * 0
        weight = Loss._normalized_weight(training_result, f_true, q_sample,
                                         self.cfg.normalize_across_training_steps, weights)
        if self.cfg.threshold is not None:
            weight = Loss._softclip(weight, self.cfg.threshold)
        ratio = q_test / q_sample
        log_q = torch.log(q_test.clamp_min(torch.finfo(q_test.dtype).tiny))
        log_f = torch.log((weight * q_sample).clamp_min(Loss._dtype_epsilon(weight)))
        return Loss._mean(ratio * (log_q - log_f), weights)


class Variance(Loss):
    KIND = "variance"

    def _compute_loss(self, f_true: Tensor, q_sample: Tensor, q_test: Tensor, training_result: TrainingResult, weights=None) -> Tensor:
        if f_true.shape[0] <= 1:
            return torch.tensor(0.0, device=f_true.device, dtype=f_true.dtype)
        if self.cfg.normalize_across_training_steps:
            abs_integral = training_result.abs_result.mean + Loss._dtype_epsilon(f_true)
        else:
            abs_integral = Loss._mean((f_true / q_sample).abs(), weights) + Loss._dtype_epsilon(f_true)
        values = f_true
        if self.cfg.threshold is not None:
            # Clip each sample's normalized ratio f / (q_sample A), as the KL losses do.
            # It is fixed per sample, so the objective stays a variance and its
            # minimizer still drives q toward |f|; only the tail's pull is compressed.
            values = abs_integral * Loss._softclip(f_true / q_sample / abs_integral, self.cfg.threshold) * q_sample
        # The mean only acts as a control variate for the gradient. Per batch it is
        # the mean of the (clipped) ratios the objective uses.
        mean = (training_result.result.mean if self.cfg.normalize_across_training_steps
                else Loss._mean(values / q_sample, weights))

        ratio = q_test / q_sample
        sq = (values / q_test - mean) ** 2
        return (
            Loss._mean(sq * ratio, weights)
            if len(f_true) > 0
            else torch.tensor(0.0, device=f_true.device, dtype=f_true.dtype)
        ) / abs_integral**2
