# type: ignore
"""Training strategies: window composition, training data and replay buffers.

A strategy decides which points are drawn for a training window, with which
sampling density, and which batches the orchestrator optimizes on. It owns the
window in flight and any replay state; the orchestrator owns the optimizer step.
The training status keeps progress and running statistics only. Every training
point carries the density of the distribution it was drawn from, so losses,
running statistics and the returned integration weights remain unbiased for any
window composition.
"""
from __future__ import annotations

from abc import ABC
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor

from glnis.utils.types import BuildFromKind, Config, StratifiedTrainingResult


@dataclass
class TrainingStatus:
    """Training progress and running statistics, persisted as JSON metadata.

    ``result`` accumulates ``f / g`` over the evaluated points of completed
    windows, with ``g`` the density each point was drawn from. The points of
    the window in flight belong to the training strategy.
    """
    strat_cardinalities: tuple[int, ...] = ()
    step: int = 0
    total_trained_samples: int = 0
    last_loss: float | None = None
    loss_history: list[float | None] = field(default_factory=list)
    result: StratifiedTrainingResult | None = None
    inference: bool = False

    def __post_init__(self) -> None:
        self.strat_cardinalities = tuple(self.strat_cardinalities)
        if self.result is None:
            self.result = StratifiedTrainingResult(strat_cardinalities=self.strat_cardinalities)

    def finish_step(self, loss: float | None, evaluated: int) -> None:
        """Record a completed window of ``evaluated`` points and its mean loss."""
        self.loss_history.append(loss)
        self.last_loss = loss
        self.step += 1
        self.total_trained_samples += evaluated

    def set_inference(self) -> None:
        self.inference = True

    def to_json_dict(self) -> dict[str, Any]:
        return {"strat_cardinalities": list(self.strat_cardinalities), "step": self.step,
                "total_trained_samples": self.total_trained_samples, "last_loss": self.last_loss,
                "loss_history": list(self.loss_history), "result": self.result.to_json_dict(),
                "inference": self.inference}

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> TrainingStatus:
        data = dict(data)
        result = StratifiedTrainingResult.from_json_dict(data.pop("result"))
        return cls(**data, result=result)


@dataclass
class TrainingWindow:
    """Evaluated points of the window in flight, in generation order.

    ``densities`` are the densities the points were drawn from and ``values``
    their raw feedback. ``proposal_densities``, if allocated, holds the
    proposal density of each point at generation. The window owns copies of
    every retained tensor: compiled outputs may be reused by the next call.
    """
    samples: Tensor
    densities: Tensor
    values: Tensor
    strata: NDArray | None = None
    proposal_densities: Tensor | None = None
    num_generated: int = 0
    num_ingested: int = 0

    TENSORS = ("samples", "densities", "values", "proposal_densities")

    @classmethod
    def allocate(cls, size: int, sample_dim: int, strata_dims: int, device: torch.device,
                 dtype: torch.dtype, *, proposal_densities: bool = False) -> TrainingWindow:
        def empty(*shape):
            return torch.empty(shape, device=device, dtype=dtype)
        return cls(empty(size, sample_dim), empty(size), empty(size),
                   np.empty((size, strata_dims), dtype=np.uint64) if strata_dims else None,
                   empty(size) if proposal_densities else None)

    def __len__(self) -> int:
        return self.samples.shape[0]

    @property
    def remaining(self) -> int:
        """Ungenerated slots."""
        return len(self) - self.num_generated

    @property
    def complete(self) -> bool:
        return self.num_ingested == len(self)

    def add_generation(self, samples: Tensor, densities: Tensor, strata: NDArray | None = None,
                       proposal_densities: Tensor | None = None) -> None:
        count = samples.shape[0]
        if samples.shape != (len(densities), self.samples.shape[1]):
            raise ValueError("generated samples and densities have incompatible shapes")
        if count > self.remaining:
            raise ValueError("generation exceeds the training window")
        if (strata is None) != (self.strata is None) or (
                strata is not None and strata.shape != (count, self.strata.shape[1])):
            raise ValueError("generated strata do not match the training window")
        if (proposal_densities is None) != (self.proposal_densities is None):
            raise ValueError("proposal densities do not match the training window")
        rows = slice(self.num_generated, self.num_generated + count)
        self.samples[rows].copy_(samples)
        self.densities[rows].copy_(densities)
        if proposal_densities is not None:
            self.proposal_densities[rows].copy_(proposal_densities)
        if strata is not None:
            self.strata[rows] = strata
        self.num_generated += count

    def add_feedback(self, values: NDArray) -> None:
        values = torch.as_tensor(values, dtype=self.values.dtype, device=self.values.device)
        if values.ndim != 1 or self.num_ingested + values.shape[0] > self.num_generated:
            raise ValueError("feedback exceeds the generated training samples")
        self.values[self.num_ingested:self.num_ingested + values.shape[0]] = values
        self.num_ingested += values.shape[0]

    def estimates(self) -> NDArray:
        """Return ``f / g`` for every point of a complete window."""
        return self.values.numpy(force=True) / self.densities.numpy(force=True)

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {name: None if getattr(self, name) is None else getattr(self, name).cpu()
                                 for name in self.TENSORS}
        return {**state, "strata": None if self.strata is None else self.strata.copy(),
                "num_generated": self.num_generated, "num_ingested": self.num_ingested}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any], device: torch.device, dtype: torch.dtype) -> TrainingWindow:
        state = dict(state)
        for name in cls.TENSORS:
            if state[name] is not None:
                state[name] = state[name].to(device, dtype=dtype)
        if state["strata"] is not None:
            state["strata"] = np.array(state["strata"], dtype=np.uint64)
        return cls(**state)


@dataclass
class TrainingBatch:
    """Points for one optimizer step.

    ``densities`` is the density each point was drawn from, which is not
    necessarily the current proposal. ``estimator_weights`` multiply per-point
    loss terms (``None`` means uniform). The first ``new_rows`` rows were
    evaluated in the current window; the remaining rows are replays.
    ``buffer_index`` gives each row's replay-buffer slot (``-1`` if not stored).
    """
    samples: Tensor
    values: Tensor
    densities: Tensor
    strata: NDArray | None = None
    estimator_weights: Tensor | None = None
    new_rows: int = 0
    buffer_index: Tensor | None = None

    def __len__(self) -> int:
        return self.samples.shape[0]

    def iter_strata(self, q_test: Tensor, statistics: StratifiedTrainingResult):
        """Yield ``(stratum, statistics, values, densities, q_test, estimator_weights)`` per stratum."""
        if self.strata is None:
            raise ValueError("No stratum data set on instantiation, but requested during training.")
        for stratum, result in statistics.iter_strata():
            mask = torch.as_tensor(np.all(self.strata == stratum, axis=1), dtype=torch.bool, device=q_test.device)
            weights = None if self.estimator_weights is None else torch.masked_select(self.estimator_weights, mask)
            yield (stratum, result, torch.masked_select(self.values, mask),
                   torch.masked_select(self.densities, mask), torch.masked_select(q_test, mask), weights)


@dataclass(frozen=True)
class Proposal:
    """Orchestrator-owned access to the proposal for a training strategy.

    ``sample`` draws under the orchestrator's gradient and compilation policy
    and returns ``(samples, prob)``; ``prob`` scores complete internal points
    without gradients. Both reject nonpositive or nonfinite densities.
    """
    sample: Callable[[int], tuple[Tensor, Tensor]]
    prob: Callable[[Tensor], Tensor]
    split: Callable[[Tensor], tuple[Tensor, Tensor]]
    join: Callable[[Tensor, Tensor], Tensor]


class TrainingStrategy(BuildFromKind, ABC):
    """Window composition and training data, without optimizer ownership.

    The strategy owns the window in flight. A window opens when generation
    first asks for it and closes after its optimizer steps; a completed
    window's estimates enter ``status.result`` before training on it.
    """
    KIND = "training strategy base"
    DEFAULT_KIND = "on_policy"

    def __init__(self, *, status: TrainingStatus, batch_size: int, sample_dim: int, strata_dims: int,
                 device: torch.device, dtype: torch.dtype) -> None:
        self.status = status
        self.batch_size = batch_size
        self.sample_dim = sample_dim
        self.strata_dims = strata_dims
        self.device = device
        self.dtype = dtype
        self.window: TrainingWindow | None = None

    @property
    def batches_per_window(self) -> int:
        """Optimizer steps taken per evaluated window."""
        return 1

    @property
    def window_size(self) -> int:
        """Evaluated points per window."""
        return self.batch_size

    def _new_window(self) -> TrainingWindow:
        return TrainingWindow.allocate(self.window_size, self.sample_dim, self.strata_dims, self.device, self.dtype)

    def _open_window(self) -> TrainingWindow:
        if self.window is None:
            self.window = self._new_window()
        return self.window

    def remaining(self) -> int:
        """Ungenerated evaluated slots in the current window, opening one if needed."""
        return self._open_window().remaining

    def generate(self, proposal: Proposal, count: int) -> tuple[Tensor, Tensor]:
        """Draw the next ``count`` slots and retain them; return ``(samples, sampling density)``."""
        window = self._open_window()
        samples, prob = proposal.sample(count)
        window.add_generation(samples, prob, self._strata(proposal, samples))
        return samples, prob

    def add_feedback(self, values: NDArray) -> bool:
        """Retain feedback in generation order; return whether the window is complete."""
        if self.window is None:
            if np.size(values):
                raise ValueError("feedback exceeds the generated training samples")
            return False
        self.window.add_feedback(values)
        if not self.window.complete or not np.size(values):
            return False
        # Running statistics use evaluated points only, with the density each
        # point was drawn from, so they remain unbiased estimates.
        self.status.result.add_values(self.window.estimates(), strata=self.window.strata)
        return True

    def batches(self) -> Iterator[TrainingBatch]:
        window = self.window
        yield TrainingBatch(window.samples, window.values, window.densities, window.strata,
                            new_rows=len(window))

    def observe(self, batch: TrainingBatch, q_test: Tensor | None) -> None:
        """Receive the scored batch after its optimizer step (``q_test`` is ``None`` if unscored)."""

    def finish_window(self, loss: float | None) -> None:
        self.status.finish_step(loss, len(self.window))
        self.window = None

    def set_inference(self) -> None:
        self.window = None

    def state_dict(self) -> dict[str, Any]:
        """Binary-checkpoint state: the window in flight and any strategy state."""
        return {"window": None if self.window is None else self.window.state_dict()}

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if state is None:
            raise ValueError("training checkpoint has no training-strategy state")
        window = state["window"]
        self.window = None if window is None else TrainingWindow.from_state_dict(window, self.device, self.dtype)
        if self.window is not None and (
                len(self.window) != self.window_size or self.window.samples.shape[1] != self.sample_dim
                or (0 if self.window.strata is None else self.window.strata.shape[1]) != self.strata_dims):
            raise ValueError("checkpoint training window does not match the training configuration")

    def diagnostics(self) -> dict[str, Any]:
        return {}

    def _strata(self, proposal: Proposal, samples: Tensor) -> NDArray | None:
        if self.strata_dims == 0:
            return None
        discrete, _ = proposal.split(samples)
        return discrete[:, :self.strata_dims].numpy(force=True).astype(np.int64)


class OnPolicyTraining(TrainingStrategy):
    """One optimizer step per window of proposal draws."""
    KIND = "on_policy"


class PerturbationKernel(BuildFromKind, ABC):
    """Normalized kernel on the internal continuous unit cube."""
    KIND = "perturbation kernel base"
    DEFAULT_KIND = "truncated_normal"

    def sample(self, centers: Tensor) -> Tensor:
        """Draw one point around each row of ``centers``; float64 in [0, 1)."""
        raise NotImplementedError

    def log_density(self, points: Tensor, centers: Tensor) -> Tensor:
        """Return log kernel densities with shape ``(len(points), len(centers))``."""
        raise NotImplementedError


class TruncatedNormalKernel(PerturbationKernel):
    """Product of normal kernels truncated to [0, 1] in each continuous dimension."""
    KIND = "truncated_normal"

    def __init__(self, bandwidth: float = 0.02) -> None:
        if isinstance(bandwidth, bool) or not isinstance(bandwidth, (int, float)) or not (
                math.isfinite(bandwidth) and bandwidth > 0):
            raise ValueError("training.perturb.kernel.bandwidth must be positive and finite")
        self.bandwidth = float(bandwidth)

    def _bounds(self, centers: Tensor) -> tuple[Tensor, Tensor]:
        h = self.bandwidth
        return torch.special.ndtr(-centers / h), torch.special.ndtr((1 - centers) / h)

    def sample(self, centers: Tensor) -> Tensor:
        centers = centers.to(torch.float64)
        lower, upper = self._bounds(centers)
        uniform = torch.rand(centers.shape, device=centers.device, dtype=torch.float64)
        quantile = (lower + uniform * (upper - lower)).clamp(torch.finfo(torch.float64).tiny, 1 - 2 ** -53)
        points = centers + self.bandwidth * torch.special.ndtri(quantile)
        return points.clamp(0, 1 - 2 ** -53)

    def log_density(self, points: Tensor, centers: Tensor) -> Tensor:
        points, centers = points.to(torch.float64), centers.to(torch.float64)
        h = self.bandwidth
        lower, upper = self._bounds(centers)
        dims = centers.shape[1]
        # Per-centre normalization, including truncation at the cube faces.
        constant = -(torch.log(upper - lower).sum(1) + dims * math.log(h * math.sqrt(2 * math.pi)))
        result = torch.empty((points.shape[0], centers.shape[0]), device=points.device, dtype=torch.float64)
        chunk = max(1, 2 ** 22 // max(1, centers.shape[0] * dims))
        for start in range(0, points.shape[0], chunk):
            z = (points[start:start + chunk, None, :] - centers[None, :, :]) / h
            result[start:start + chunk] = constant - 0.5 * z.square().sum(-1)
        return result


@dataclass
class ReplayConfig(Config):
    count: int = 0
    selection: Literal["prioritized", "top"] = "prioritized"
    priority_exponent: float = 1.0
    uniform_floor: float = 0.05
    steps: int = 0

    def __post_init__(self):
        for name in ("count", "steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"training.replay.{name} must be an integer >= 0")
        if self.selection not in ("prioritized", "top"):
            raise ValueError('training.replay.selection must be "prioritized" or "top"')
        exponent = self.priority_exponent
        if isinstance(exponent, bool) or not isinstance(exponent, (int, float)) or not (
                math.isfinite(exponent) and exponent >= 0):
            raise ValueError("training.replay.priority_exponent must be finite and >= 0")
        floor = self.uniform_floor
        if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0 <= floor <= 1:
            raise ValueError("training.replay.uniform_floor must be in [0, 1]")


@dataclass
class PerturbationConfig(Config):
    count: int = 0
    anchors: int = 64
    kernel: dict = field(default_factory=lambda: {"kind": "truncated_normal"})

    def __post_init__(self):
        if type(self.count) is not int or self.count < 0:
            raise ValueError("training.perturb.count must be an integer >= 0")
        if type(self.anchors) is not int or self.anchors <= 0:
            raise ValueError("training.perturb.anchors must be a positive integer")
        if not isinstance(self.kernel, dict):
            raise ValueError("training.perturb.kernel must be a configuration table")
        PerturbationKernel.subclass_for_kind(self.kernel.get("kind", PerturbationKernel.DEFAULT_KIND))


@dataclass
class BufferedTrainingConfig(Config):
    capacity: int = 65536
    max_age: int | None = None
    eviction: Literal["fifo", "priority"] = "fifo"
    replay: dict = field(default_factory=dict)
    perturb: dict = field(default_factory=dict)

    def __post_init__(self):
        if type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("training.capacity must be a positive integer")
        if self.max_age is not None and (type(self.max_age) is not int or self.max_age <= 0):
            raise ValueError("training.max_age must be a positive integer or None")
        if self.eviction not in ("fifo", "priority"):
            raise ValueError('training.eviction must be "fifo" or "priority"')
        for name in ("replay", "perturb"):
            if not isinstance(getattr(self, name), dict):
                raise ValueError(f"training.{name} must be a configuration table")
        self.replay_cfg = ReplayConfig.from_kwargs(**self.replay)
        self.perturb_cfg = PerturbationConfig.from_kwargs(**self.perturb)


class ReplayBuffer:
    """Fixed-capacity store of evaluated training points on the training device.

    Each entry keeps its internal sample, feedback value, the density it was
    drawn from, its stratum, the window it was evaluated in, and the log of its
    current priority ratio ``|f| / q``. Tensors are allocated on first insert.
    """

    FIELDS = ("samples", "values", "densities", "log_ratio", "window", "strata")

    def __init__(self, capacity: int, sample_dim: int, strata_dims: int,
                 device: torch.device, dtype: torch.dtype) -> None:
        self.capacity = capacity
        self.sample_dim = sample_dim
        self.strata_dims = strata_dims
        self.device = device
        self.dtype = dtype
        self.size = 0
        self.cursor = 0
        self.samples = self.values = self.densities = self.log_ratio = self.window = self.strata = None

    def _allocate(self) -> None:
        capacity, device = self.capacity, self.device
        self.samples = torch.empty((capacity, self.sample_dim), device=device, dtype=self.dtype)
        self.values = torch.empty(capacity, device=device, dtype=self.dtype)
        self.densities = torch.empty(capacity, device=device, dtype=self.dtype)
        self.log_ratio = torch.empty(capacity, device=device, dtype=torch.float64)
        self.window = torch.empty(capacity, device=device, dtype=torch.int64)
        self.strata = (torch.empty((capacity, self.strata_dims), device=device, dtype=torch.int64)
                       if self.strata_dims else None)

    def valid(self, window: int, max_age: int | None) -> Tensor:
        filled = torch.arange(self.capacity, device=self.device) < self.size
        if max_age is None or self.window is None:
            return filled
        return filled & (window - self.window <= max_age)

    def insert(self, samples: Tensor, values: Tensor, densities: Tensor, strata: Tensor | None,
               log_ratio: Tensor, window: int, *, eviction: str, valid: Tensor) -> Tensor:
        """Store points; return each point's slot, or ``-1`` if it was not kept."""
        if self.samples is None:
            self._allocate()
        new = {"samples": samples.to(self.dtype), "values": values.to(self.dtype),
               "densities": densities.to(self.dtype), "log_ratio": log_ratio.to(torch.float64),
               "window": torch.full((samples.shape[0],), window, device=self.device, dtype=torch.int64),
               "strata": strata}
        count = samples.shape[0]
        slots = torch.full((count,), -1, device=self.device, dtype=torch.int64)
        if eviction == "priority" and self.size + count > self.capacity:
            # Keep the highest priorities among current entries and new points.
            kept = torch.nonzero(valid).squeeze(1)
            combined = {name: (None if new[name] is None else
                               torch.cat((getattr(self, name)[kept], new[name])))
                        for name in self.FIELDS}
            order = torch.sort(combined["log_ratio"], descending=True, stable=True).indices[:self.capacity]
            self.size = order.shape[0]
            for name in self.FIELDS:
                if combined[name] is not None:
                    getattr(self, name)[:self.size] = combined[name][order]
            self.cursor = self.size % self.capacity
            is_new = order >= kept.shape[0]
            slots[order[is_new] - kept.shape[0]] = torch.nonzero(is_new).squeeze(1)
            return slots
        if count >= self.capacity:
            positions = torch.arange(self.capacity, device=self.device)
            new = {name: None if value is None else value[-self.capacity:] for name, value in new.items()}
            slots[-self.capacity:] = positions
            self.cursor = 0
        else:
            positions = (self.cursor + torch.arange(count, device=self.device)) % self.capacity
            slots[:] = positions
            self.cursor = (self.cursor + count) % self.capacity
        for name in self.FIELDS:
            if new[name] is not None:
                getattr(self, name)[positions] = new[name]
        self.size = min(self.size + count, self.capacity)
        return slots

    def selection_probabilities(self, valid: Tensor, exponent: float, floor: float) -> Tensor:
        """Prioritized selection probabilities over all slots (zero for invalid entries)."""
        count = int(valid.sum())
        if count == 0:
            raise ValueError("replay selection requires a nonempty buffer")
        uniform = valid.to(torch.float64) / count
        if exponent == 0:
            return uniform
        logits = torch.where(valid, exponent * self.log_ratio, -torch.inf)
        if not torch.isfinite(logits).any():
            return uniform
        return (1 - floor) * torch.softmax(logits, 0) + floor * uniform

    def gather(self, index: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        strata = None if self.strata is None else self.strata[index]
        return self.samples[index], self.values[index], self.densities[index], strata

    def clear(self) -> None:
        self.size = self.cursor = 0
        self.samples = self.values = self.densities = self.log_ratio = self.window = self.strata = None

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {"size": self.size, "cursor": self.cursor}
        for name in self.FIELDS:
            value = getattr(self, name)
            state[name] = None if value is None else value[:self.size].cpu()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.clear()
        if state["samples"] is None:
            return
        self._allocate()
        self.size, self.cursor = state["size"], state["cursor"]
        for name in self.FIELDS:
            if state[name] is not None:
                target = getattr(self, name)
                target[:self.size] = state[name].to(self.device, dtype=target.dtype)


class BufferedTraining(TrainingStrategy):
    """Windows that combine proposal draws, perturbed draws and exact replays.

    With ``N = training_batch_size``, every window evaluates ``E = N - R``
    points and trains on them together with ``R`` replayed points. ``P`` of
    the ``E`` evaluated points are drawn from a kernel mixture around
    high-priority buffer points; all evaluated points receive the
    balance-heuristic density ``(F q + P r) / E``. The evaluated points enter
    the buffer before replays are selected, so the first window replays its
    own points and a new high-priority point can be replayed at once. Replayed
    points keep the density they were drawn from and are selected with
    probability ``P(i)`` and estimator weight ``1 / (M P(i))`` (or
    deterministically with ``selection="top"``, which is biased).
    ``replay.steps`` adds replay-only optimizer steps per window.
    """
    KIND = "buffered"

    def __init__(self, *, status: TrainingStatus, batch_size: int, sample_dim: int, strata_dims: int,
                 device: torch.device, dtype: torch.dtype, **kwargs) -> None:
        super().__init__(status=status, batch_size=batch_size, sample_dim=sample_dim, strata_dims=strata_dims,
                         device=device, dtype=dtype)
        self.cfg = BufferedTrainingConfig.from_kwargs(**kwargs)
        replay, perturb = self.cfg.replay_cfg, self.cfg.perturb_cfg
        if replay.count + perturb.count >= batch_size:
            raise ValueError("training.replay.count + training.perturb.count must be < training_batch_size")
        self.kernel = PerturbationKernel.from_kwargs(**perturb.kernel)
        self.buffer = ReplayBuffer(self.cfg.capacity, sample_dim, strata_dims, device, dtype)
        self.windows = 0
        # Perturbation anchors and slots of the window in flight.
        self.plan: dict[str, Tensor | None] | None = None

    @property
    def batches_per_window(self) -> int:
        return 1 + self.cfg.replay_cfg.steps

    @property
    def window_size(self) -> int:
        return self.batch_size - self.cfg.replay_cfg.count

    def _valid(self) -> Tensor:
        return self.buffer.valid(self.windows, self.cfg.max_age)

    def _new_window(self) -> TrainingWindow:
        perturb, evaluated = self.cfg.perturb_cfg, self.window_size
        anchors, perturbed = None, None
        if perturb.count and self.buffer.samples is not None:
            candidates = self._valid() & torch.isfinite(self.buffer.log_ratio)
            count = min(perturb.anchors, int(candidates.sum()))
            if count:
                scores = torch.where(candidates, self.buffer.log_ratio, -torch.inf)
                index = torch.sort(scores, descending=True, stable=True).indices[:count]
                anchors = self.buffer.samples[index].clone()
        if anchors is not None:
            # A random slot assignment makes every prefix of the window a draw
            # from the full mixture, including fragmented generation.
            perturbed = torch.zeros(evaluated, dtype=torch.bool, device=self.device)
            perturbed[torch.randperm(evaluated, device=self.device)[:perturb.count]] = True
        self.plan = {"anchors": anchors, "perturbed": perturbed}
        # Proposal densities of the evaluated points give their initial priorities.
        return TrainingWindow.allocate(evaluated, self.sample_dim, self.strata_dims, self.device, self.dtype,
                                       proposal_densities=True)

    def generate(self, proposal: Proposal, count: int) -> tuple[Tensor, Tensor]:
        window = self._open_window()
        start = window.num_generated
        if count > window.remaining:
            raise ValueError("generation exceeds the training window")
        if self.plan["perturbed"] is None:
            samples, prob = proposal.sample(count)
            window.add_generation(samples, prob, self._strata(proposal, samples), proposal_densities=prob)
            return samples, prob
        anchors, mask = self.plan["anchors"], self.plan["perturbed"]
        slots = mask[start:start + count]
        n_perturbed = int(slots.sum())
        # Draw the whole chunk from the proposal so compiled sampling sees the
        # same sizes as on-policy training; perturbed slots replace their draws.
        # Copies keep that in-place replacement away from compiler-owned outputs.
        drawn, drawn_prob = proposal.sample(count)
        samples = drawn.to(self.dtype, copy=True)
        prob = drawn_prob.to(self.dtype, copy=True)
        if n_perturbed:
            anchor_discrete, anchor_continuous = proposal.split(anchors)
            choice = torch.randint(anchors.shape[0], (n_perturbed,), device=self.device)
            continuous = self.kernel.sample(anchor_continuous[choice]).to(self.dtype)
            perturbed = proposal.join(anchor_discrete[choice], continuous)
            samples[slots], prob[slots] = perturbed, proposal.prob(perturbed)
        density = self.mixture_density(proposal, samples, prob)
        if not torch.isfinite(density).all() or torch.any(density <= 0):
            raise ValueError("buffered training produced nonpositive or nonfinite sampling densities")
        window.add_generation(samples, density, self._strata(proposal, samples), proposal_densities=prob)
        return samples, density

    def mixture_density(self, proposal: Proposal, samples: Tensor, prob: Tensor) -> Tensor:
        """Balance-heuristic density of the current window's draws at ``samples``."""
        anchors, mask = self.plan["anchors"], self.plan["perturbed"]
        perturbed, evaluated = int(mask.sum()), mask.shape[0]
        discrete, continuous = proposal.split(samples)
        anchor_discrete, anchor_continuous = proposal.split(anchors)
        log_kernel = self.kernel.log_density(continuous, anchor_continuous)
        same = (discrete[:, None, :] == anchor_discrete[None, :, :]).all(-1)
        log_kernel = log_kernel.masked_fill(~same, -torch.inf)
        kernel = torch.exp(torch.logsumexp(log_kernel, 1) - math.log(anchors.shape[0]))
        mixture = ((evaluated - perturbed) * prob.to(torch.float64) + perturbed * kernel) / evaluated
        return mixture.to(self.dtype)

    def batches(self) -> Iterator[TrainingBatch]:
        replay = self.cfg.replay_cfg
        new = next(super().batches())
        window = new.new_rows
        slots = self._store(new)
        if replay.count:
            index, weights = self._select(replay.count)
            samples, values, densities, strata = self.buffer.gather(index)
            yield TrainingBatch(
                torch.cat((new.samples, samples)), torch.cat((new.values, values)),
                torch.cat((new.densities, densities)),
                None if strata is None else np.concatenate((new.strata, strata.numpy(force=True).astype(np.uint64))),
                torch.cat((torch.ones(window, device=self.device, dtype=self.dtype), weights)),
                new_rows=window, buffer_index=torch.cat((slots, index)))
        else:
            yield TrainingBatch(new.samples, new.values, new.densities, new.strata,
                                new_rows=window, buffer_index=slots)
        for _ in range(replay.steps):
            index, weights = self._select(self.batch_size)
            samples, values, densities, strata = self.buffer.gather(index)
            yield TrainingBatch(samples, values, densities,
                                None if strata is None else strata.numpy(force=True).astype(np.uint64),
                                weights, new_rows=0, buffer_index=index)

    def _select(self, count: int) -> tuple[Tensor, Tensor]:
        replay = self.cfg.replay_cfg
        valid = self._valid()
        stored = int(valid.sum())
        if replay.selection == "top":
            scores = torch.where(valid, self.buffer.log_ratio, -torch.inf)
            order = torch.sort(scores, descending=True, stable=True).indices[:min(count, stored)]
            index = order.repeat(math.ceil(count / order.shape[0]))[:count]
            return index, torch.ones(count, device=self.device, dtype=self.dtype)
        probabilities = self.buffer.selection_probabilities(valid, replay.priority_exponent, replay.uniform_floor)
        index = torch.multinomial(probabilities, count, replacement=True)
        return index, (1 / (stored * probabilities[index])).to(self.dtype)

    def _store(self, new: TrainingBatch) -> Tensor:
        """Insert the window's evaluated points with priority ``|f| / q`` at generation."""
        strata = None if new.strata is None else torch.as_tensor(new.strata.astype(np.int64), device=self.device)
        log_ratio = self._log_ratio(new.values, self.window.proposal_densities)
        return self.buffer.insert(new.samples, new.values, new.densities, strata, log_ratio, self.windows,
                                  eviction=self.cfg.eviction, valid=self._valid())

    @staticmethod
    def _log_ratio(values: Tensor, q: Tensor) -> Tensor:
        with torch.no_grad():
            q = q.detach().to(torch.float64).clamp_min(torch.finfo(torch.float64).tiny)
            log_ratio = torch.log(values.detach().to(torch.float64).abs()) - torch.log(q)
        return torch.where(torch.isfinite(log_ratio), log_ratio, -torch.inf)

    def observe(self, batch: TrainingBatch, q_test: Tensor | None) -> None:
        if batch.buffer_index is None:
            return
        if q_test is None:
            log_ratio = torch.full((len(batch),), -torch.inf, device=self.device, dtype=torch.float64)
        else:
            log_ratio = self._log_ratio(batch.values, q_test)
        # Refresh priorities with the densities scored at this step. Duplicate
        # rows share a sample, so taking their maximum keeps the update deterministic.
        stored = batch.buffer_index >= 0
        self.buffer.log_ratio.scatter_reduce_(0, batch.buffer_index[stored], log_ratio[stored],
                                              reduce="amax", include_self=False)

    def finish_window(self, loss: float | None) -> None:
        super().finish_window(loss)
        self.windows += 1
        self.plan = None

    def set_inference(self) -> None:
        super().set_inference()
        self.buffer.clear()
        self.plan = None

    def state_dict(self) -> dict[str, Any]:
        plan = None if self.plan is None else {
            name: None if value is None else value.cpu() for name, value in self.plan.items()}
        return {**super().state_dict(), "windows": self.windows, "plan": plan, "buffer": self.buffer.state_dict()}

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        super().load_state_dict(state)
        self.windows = state["windows"]
        plan = state["plan"]
        if (plan is None) != (self.window is None):
            raise ValueError("checkpoint training window and buffered-training plan do not match")
        if plan is not None:
            anchors, perturbed = plan["anchors"], plan["perturbed"]
            plan = {"anchors": None if anchors is None else anchors.to(self.device, dtype=self.dtype),
                    "perturbed": None if perturbed is None else perturbed.to(self.device)}
        self.plan = plan
        self.buffer.load_state_dict(state["buffer"])

    def diagnostics(self) -> dict[str, Any]:
        plan = self.plan or {}
        perturbed = plan.get("perturbed")
        return {"replay_buffer": int(self._valid().sum()) if self.buffer.samples is not None else 0,
                "window_replays": self.cfg.replay_cfg.count if self.plan is not None else 0,
                "window_perturbed": 0 if perturbed is None else int(perturbed.sum())}
