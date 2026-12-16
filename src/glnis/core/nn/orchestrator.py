"""Generation, training, and recovery for rectangular sampler modules."""
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
import tempfile
import subprocess
from typing import Any, Literal
import warnings
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray
import torch

from gammaboard_process import Domain, RectangularDomain, Feedback, SampleBatch, GenerationStatus
from glnis.core.nn.execution import SamplerExecution
from glnis.core.nn.losses import Loss
from glnis.core.nn.optimizers import Optimizer
from glnis.core.nn.sampler_module import RectangularSamplerModule
from glnis.core.nn.schedulers import Scheduler
from glnis.core.nn.training import Proposal, TrainingBatch, TrainingStatus, TrainingStrategy
from glnis.utils.types import BuildFromKind, Config


@dataclass
class OrchestratorConfig(Config):
    save_path: str | None = None
    load_path: str | None = None
    module_kwargs: dict = field(default_factory=dict)


@dataclass
class OrchestratorSnapshot:
    kind: str
    cfg_kwargs: dict
    destination: str
    temporary: str | None = None
    training_status: dict | None = None
    torch_cpu_rng_state: list | None = None
    torch_gpu_rng_state: list | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RectangularOrchestratorConfig(OrchestratorConfig):
    seed: int | None = None
    training_steps: int = 0
    training_batch_size: int = 1000
    max_batch_size: int = 100_000
    use_gpu: bool = True
    use_f64: bool = True
    gpu_id: int | Literal["auto"] = "auto"
    learning_rate: float = 1e-3
    optimizer: dict = field(default_factory=lambda: {"kind": "adam"})
    loss: dict = field(default_factory=lambda: {"kind": "kl_divergence"})
    scheduler: dict | None = field(default_factory=lambda: {"kind": "cosineannealing"})
    execution: dict = field(default_factory=lambda: {"kind": "eager"})
    training: dict = field(default_factory=lambda: {"kind": "on_policy"})

    def __post_init__(self):
        for name in ("training_steps", "training_batch_size", "max_batch_size"):
            value = getattr(self, name)
            minimum = 0 if name == "training_steps" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"orchestrator.{name} must be an integer >= {minimum}")
        for name in ("use_gpu", "use_f64"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"orchestrator.{name} must be bool")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("orchestrator.seed must be a nonnegative integer or None")
        if self.gpu_id != "auto" and (type(self.gpu_id) is not int or self.gpu_id < 0):
            raise ValueError('orchestrator.gpu_id must be "auto" or a nonnegative integer')
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("orchestrator.learning_rate must be positive and finite")
        tables = (self.module_kwargs, self.optimizer, self.loss, self.execution, self.training)
        if not all(isinstance(table, dict) for table in tables):
            raise ValueError("module_kwargs, optimizer, loss, execution and training must be configuration tables")
        if {"params", "lr"} & set(self.optimizer):
            raise ValueError("optimizer cannot set params or lr; use orchestrator.learning_rate")
        if self.scheduler is False:
            self.scheduler = None
        if self.scheduler is not None and not isinstance(self.scheduler, dict):
            raise ValueError("scheduler must be a configuration table, false, or None")
        self.module_kwargs = deepcopy(self.module_kwargs)
        self.optimizer = deepcopy(self.optimizer)
        self.loss = deepcopy(self.loss)
        self.scheduler = deepcopy(self.scheduler)
        self.execution = deepcopy(self.execution)
        self.training = deepcopy(self.training)
        try:
            # Validate options before any module is built; the probe parameter is discarded.
            Optimizer.from_kwargs(params=[torch.zeros(1, requires_grad=True)], lr=self.learning_rate, **self.optimizer)
        except TypeError as error:
            raise ValueError(f"invalid optimizer options: {error}") from error
        SamplerExecution.subclass_for_kind(self.execution.get("kind", SamplerExecution.DEFAULT_KIND))
        TrainingStrategy.subclass_for_kind(self.training.get("kind", TrainingStrategy.DEFAULT_KIND))


@dataclass
class RectangularOrchestratorSnapshotData:
    module_snapshot: bytes
    optimizer_state: dict | None
    scheduler_state: dict | None = None
    strategy_state: dict | None = None

    def __setstate__(self, state):
        state.pop("training_status", None)  # type: ignore
        state.pop("torch_cpu_rng_state", None)  # type: ignore
        state.pop("torch_gpu_rng_state", None)  # type: ignore
        self.__dict__.update(state)


class Orchestrator(ABC, BuildFromKind):
    KIND = "ABCOrchestrator"
    DEFAULT_KIND = "rectangular"

    @abstractmethod
    def generate(self, max_samples: int) -> SampleBatch | GenerationStatus:
        pass

    @abstractmethod
    def feedback(self, feedback: Feedback) -> None:
        pass

    @abstractmethod
    def snapshot(self) -> OrchestratorSnapshot:
        pass

    @classmethod
    def from_snapshot(cls, *, snapshot: Any, domain: Domain, **kwargs):
        snapshot = OrchestratorSnapshot(**snapshot) if isinstance(snapshot, dict) else snapshot
        _publish_prepared(snapshot, unless_destination_newer=True)
        return cls.subclass_for_kind(snapshot.kind)._from_snapshot(domain, snapshot, **kwargs)

    @classmethod
    @abstractmethod
    def _from_snapshot(cls, domain: Domain, snapshot: Any, **kwargs):
        pass

    @classmethod
    def from_stage(cls, *, snapshot: Any, domain: Domain, **kwargs):
        snapshot = OrchestratorSnapshot(**snapshot) if isinstance(snapshot, dict) else snapshot
        source_path = Path(snapshot.destination)
        stage_path = kwargs.get("save_path", getattr(kwargs.get("cfg"), "save_path", None))
        if stage_path is not None:
            stage_path = Path(stage_path)
            if source_path.resolve() == stage_path.resolve() or (
                    source_path.is_file() and stage_path.is_file() and source_path.samefile(stage_path)):
                raise ValueError("stage handoff save_path must differ from source snapshot destination, if provided")
        _publish_prepared(snapshot, unless_destination_newer=True)
        return cls.subclass_for_kind(snapshot.kind)._from_stage(domain, snapshot, **kwargs)

    @classmethod
    def _from_stage(cls, domain: Domain, snapshot: Any, **kwargs):
        raise NotImplementedError(f"{cls.__name__} does not support stage handoff")

    def pdf(self, xs_discrete: NDArray, xs_continuous: NDArray) -> NDArray | None:
        return None

    def discrete_mass(self, subspace: NDArray) -> float | None:
        return None

    def diagnostics(self):
        return {}

    def checkpoint_committed(self, *, snapshot: Any) -> None:
        if not isinstance(snapshot, dict):
            raise ValueError("Orchestrator checkpoint snapshot must be a dict")
        _publish_prepared(OrchestratorSnapshot(**snapshot))


def _publish_prepared(snapshot: OrchestratorSnapshot, *, unless_destination_newer: bool = False) -> None:
    """Move a snapshot's prepared binary to its destination; idempotent.

    GammaBoard may miss an acknowledgement when a worker exits, so restores
    publish the prepared binary of committed metadata as well. They skip a
    prepared file older than the destination: older metadata must not replace
    the binary of a newer, acknowledged checkpoint.
    """
    if snapshot.temporary is None:
        return
    temporary, destination = Path(snapshot.temporary), Path(snapshot.destination)
    try:
        if unless_destination_newer and destination.is_file() and (
                temporary.stat().st_mtime_ns < destination.stat().st_mtime_ns):
            return
        temporary.replace(destination)
    except FileNotFoundError:
        # Already published by an earlier acknowledgement or restore.
        pass


class RectangularOrchestrator(Orchestrator):
    KIND = "rectangular"
    DEFAULT_KIND = "rectangular"
    RESTORE_OVERRIDES = {"save_path", "use_gpu", "use_f64", "gpu_id", "max_batch_size", "execution"}

    def __init__(self, domain: RectangularDomain, dims_c: int = 0,
                 cfg: RectangularOrchestratorConfig | None = None,
                 snapshot: OrchestratorSnapshot | None = None,
                 fresh_training: bool = False, **kwargs):
        domain.validate()
        self.domain = domain
        self.num_discrete_dims = len(domain.discrete_cardinalities)
        self.dims_c = dims_c
        self.cfg = cfg if cfg is not None else RectangularOrchestratorConfig.from_kwargs(**kwargs)
        # Loading only a proposal starts a fresh stage; optimizer/scheduler and
        # draw state belong to exact snapshot recovery, not load_path handoff.
        fresh_training = fresh_training or (snapshot is None and self.cfg.load_path is not None)
        self.device = self._get_device()
        self.dtype = torch.float64 if self.cfg.use_f64 else torch.float32
        self.loss_function = Loss.from_kwargs(**self.cfg.loss)
        snapshot_data = self._read_snapshot(snapshot)
        # Only respect model restore on init, not on checkpoint/stage handoff
        if snapshot is None and self.cfg.load_path is not None:
            snapshot_data = self._read_snapshot(OrchestratorSnapshot(
                kind=self.KIND, destination=self.cfg.load_path, cfg_kwargs=self.cfg.to_dict()))

        if snapshot_data is None or fresh_training:
            if self.cfg.seed is not None:
                torch.manual_seed(self.cfg.seed)

        # Module initialization
        if snapshot_data is None:
            self.module = RectangularSamplerModule.from_kwargs(
                domain=domain, dims_c=dims_c, **self.cfg.module_kwargs)
        else:
            self.module = RectangularSamplerModule.from_snapshot(snapshot_data.module_snapshot)
            if self.module.domain.require_rectangular_shape() != domain.require_rectangular_shape():
                raise ValueError("checkpoint module domain does not match requested domain")
            if self.module.dims_c != dims_c:
                raise ValueError("checkpoint conditioning dimensions do not match requested dimensions")
        self.module.to(device=self.device, dtype=self.dtype)
        # Inference may reuse this stage's existing binary. A fresh stage must
        # materialize its own proposal even when it starts in inference mode.
        self._proposal_checkpoint = ((snapshot.destination, snapshot.temporary)
                                    if snapshot is not None and snapshot_data is not None and not fresh_training else None)

        # Training status (JSON progress and statistics) and strategy (window in flight)
        if snapshot is not None and snapshot.training_status is not None and not fresh_training:
            self.training_status = TrainingStatus.from_json_dict(snapshot.training_status)
        else:
            self.training_status = TrainingStatus(
                strat_cardinalities=self.domain.discrete_cardinalities[:self.domain.strata_dims],
                inference=self.cfg.training_steps == 0)
        self.strategy = TrainingStrategy.from_kwargs(
            status=self.training_status, batch_size=self.cfg.training_batch_size,
            sample_dim=self.domain.continuous_dims + self.num_discrete_dims, strata_dims=self.domain.strata_dims,
            device=self.device, dtype=self.dtype, **self.cfg.training)

        # Optimizer and scheduler initialization
        parameters = [p for p in self.module.parameters() if p.requires_grad]
        self.optimizer = (Optimizer.from_kwargs(params=parameters, lr=self.cfg.learning_rate, **self.cfg.optimizer)
                          if parameters else None)
        if self.cfg.training_steps and self.optimizer is None:
            raise ValueError("training requires a sampler module with trainable parameters")
        # training_steps counts evaluated windows; the scheduler counts optimizer steps.
        self.scheduler = (Scheduler.from_kwargs(
            optimizer=self.optimizer, training_steps=self.cfg.training_steps * self.strategy.batches_per_window,
            **self.cfg.scheduler) if self.cfg.scheduler is not None and self.optimizer is not None else None)
        self.module.train(self.training_status.step < self.cfg.training_steps)
        self.execution = SamplerExecution.from_kwargs(module=self.module, **self.cfg.execution)
        self.proposal = Proposal(sample=self._sample, prob=self._score,
                                 split=self.module.split_tensor, join=self.module.join_tensor)
        if snapshot_data is not None and not fresh_training:
            if snapshot_data.optimizer_state is not None and self.optimizer is not None:
                self.optimizer.load_state_dict(snapshot_data.optimizer_state)
            if snapshot_data.scheduler_state is not None and self.scheduler is not None:
                self.scheduler.load_state_dict(snapshot_data.scheduler_state)
            if not self.training_status.inference:
                self.strategy.load_state_dict(snapshot_data.strategy_state)

        # Restore last, after all reconstruction that might consume random numbers.
        if snapshot is not None and not fresh_training:
            if snapshot.torch_cpu_rng_state is not None:
                torch.set_rng_state(torch.ByteTensor(snapshot.torch_cpu_rng_state, device="cpu"))
            if snapshot.torch_gpu_rng_state is not None and self.device.type == "cuda":
                torch.cuda.set_rng_state(torch.ByteTensor(snapshot.torch_gpu_rng_state, device="cpu"), self.device)

    def _read_snapshot(self, snapshot: OrchestratorSnapshot | None):
        if snapshot is None:
            return None
        source_path = Path(snapshot.destination)
        if not source_path.is_file():
            # No commited checkpoint: re-initialize module, optimizer and scheduler from config.
            return None
        with source_path.open("rb") as stream:
            # Let module/buffer placement and optimizer loading move their own
            # tensors, preserving optimizer step counters kept on the CPU.
            data = torch.load(stream, weights_only=False, map_location="cpu")
        if not isinstance(data, RectangularOrchestratorSnapshotData):
            raise ValueError("snapshot data must be RectangularOrchestratorSnapshotData")
        return data

    def snapshot(self) -> OrchestratorSnapshot:
        if self.cfg.save_path is None:
            raise ValueError("save_path must be specified to save a snapshot")
        destination = Path(self.cfg.save_path)
        snapshot = OrchestratorSnapshot(
            kind=self.KIND, destination=str(destination),
            cfg_kwargs=self.cfg.to_dict(),
            training_status=self.training_status.to_json_dict(),
            torch_cpu_rng_state=torch.get_rng_state().tolist(),
            torch_gpu_rng_state=torch.cuda.get_rng_state(self.device).tolist() if self.device.type == "cuda" else None,
        )
        previous = self._proposal_checkpoint
        if self.training_status.inference and previous is not None:
            previous_destination, previous_temporary = previous
            if Path(previous_destination).resolve() == destination.resolve():
                if previous_temporary is not None and Path(previous_temporary).is_file():
                    # Repeated snapshots before acknowledgement share the prepared
                    # binary, so any subsequent acknowledgement can publish it.
                    snapshot.temporary = previous_temporary
                    return snapshot
                if destination.is_file():
                    return snapshot
        finish_training = not self.training_status.inference and self.training_status.step >= self.cfg.training_steps
        if finish_training:
            # Prepare inference metadata without changing live state. A failed
            # write must leave the final training save retryable.
            snapshot.training_status["inference"] = True # type: ignore
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = RectangularOrchestratorSnapshotData(
            module_snapshot=self.module.snapshot(),
            optimizer_state=self.optimizer.state_dict() if self.optimizer is not None else None,
            scheduler_state=self.scheduler.state_dict() if self.scheduler is not None else None,
            strategy_state=(None if finish_training or self.training_status.inference
                            else self.strategy.state_dict()),
        )
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name + ".",
                                             suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                torch.save(data, stream)
        except BaseException:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            raise
        snapshot.temporary = str(temporary)
        if finish_training:
            self.enter_inference()
        self._proposal_checkpoint = (str(destination), snapshot.temporary)
        return snapshot

    @classmethod
    def _from_snapshot(cls, domain, snapshot, cfg=None, **kwargs):
        if snapshot.kind != cls.KIND:
            raise ValueError("checkpoint orchestrator kind does not match requested kind")
        saved = RectangularOrchestratorConfig.from_kwargs(**snapshot.cfg_kwargs)
        effective = cfg or RectangularOrchestratorConfig.from_kwargs(**{**saved.to_dict(), **kwargs})
        for name, value in saved.to_dict().items():
            if name not in cls.RESTORE_OVERRIDES and effective.to_dict()[name] != value:
                raise ValueError(f"cannot override {name} during restore; use from_stage for a fresh training run")
        return cls(domain=domain, cfg=effective, snapshot=snapshot)

    @classmethod
    def _from_stage(cls, domain, snapshot, cfg=None, **kwargs):
        saved = RectangularOrchestratorConfig.from_kwargs(**snapshot.cfg_kwargs)
        effective = cfg or RectangularOrchestratorConfig.from_kwargs(**{
            **saved.to_dict(), "save_path": None, **kwargs,
        })
        if effective.module_kwargs != saved.module_kwargs:
            raise ValueError("stage handoff cannot change the sampler module architecture")
        return cls(domain=domain, cfg=effective, snapshot=snapshot, fresh_training=True)

    def generate(self, max_samples: int) -> SampleBatch | GenerationStatus:
        if type(max_samples) is not int or max_samples <= 0:
            raise ValueError("max_samples must be a positive integer")
        remaining = self.training_samples_remaining()
        if isinstance(remaining, GenerationStatus):
            return remaining
        count = min(max_samples, remaining)
        continuous = np.empty((count, self.domain.continuous_dims), dtype=np.float64)
        discrete = np.empty((count, self.num_discrete_dims), dtype=np.int64)
        weights = np.empty(count, dtype=np.float64)
        for start in range(0, count, self.cfg.max_batch_size):
            size = min(self.cfg.max_batch_size, count - start)
            if self.training_status.inference:
                samples, density = self._sample(size)
            else:
                # The strategy retains training draws and returns the density
                # each point was actually drawn from.
                samples, density = self.strategy.generate(self.proposal, size)
            discrete[start:start + size], continuous[start:start + size] = self.module.to_disc_cont(samples)
            weights[start:start + size] = 1 / density.numpy(force=True)
        return SampleBatch(xs_continuous=continuous, xs_discrete=discrete, weights=weights,
                           training_remaining=None if self.training_status.inference else remaining)

    def _sample(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.execution.cuda_graphs and self.device.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        with torch.inference_mode() if self.training_status.inference else torch.no_grad():
            samples, prob = self.execution.sample(size, return_prob=True)
        if not torch.isfinite(prob).all() or torch.any(prob <= 0):
            raise ValueError("sampler returned nonpositive or nonfinite probabilities")
        return samples, prob

    def _score(self, samples: torch.Tensor) -> torch.Tensor:
        # Evaluated in eager because the perturbed replays differ in batch size for fragmented generation windows, 
        # which triggers recompilation for `dynamic=False`.
        with torch.no_grad():
            prob = self.module.prob(samples)
        if not torch.isfinite(prob).all() or torch.any(prob <= 0):
            raise ValueError("sampler returned nonpositive or nonfinite probabilities")
        return prob

    def optimization_step(self, batch: TrainingBatch) -> tuple[float | None, torch.Tensor | None]:
        """Take one optimizer step on a batch; return its loss and the scored densities."""
        if self.optimizer is None:
            raise ValueError("optimization requires a sampler module with trainable parameters")
        self.optimizer.zero_grad()
        last_loss, q_test = None, None
        if not torch.any(batch.values):
            last_loss = 0.0
        else:
            if self.execution.cuda_graphs and self.device.type == "cuda":
                torch.compiler.cudagraph_mark_step_begin()
            q_test = self.execution.prob(batch.samples)
            loss = self.loss_function(batch, q_test, self.training_status.result) # type: ignore
            if not torch.isfinite(loss).item():
                warnings.warn("nonfinite batch loss: skipping optimization", RuntimeWarning)
            else:
                loss.backward()
                if all(p.grad is None or torch.isfinite(p.grad).all() for p in self.module.parameters()):
                    self.optimizer.step()
                    last_loss = loss.item()
                    if self.scheduler is not None:
                        self.scheduler.step()
                else:
                    warnings.warn("nonfinite batch gradients: skipping optimization", RuntimeWarning)
        return last_loss, None if q_test is None else q_test.detach()

    def _train_window(self) -> None:
        losses = []
        for batch in self.strategy.batches():
            loss, q_test = self.optimization_step(batch)
            losses.append(loss)
            self.strategy.observe(batch, q_test)
        # A window records the mean loss of its completed optimizer steps.
        completed = [loss for loss in losses if loss is not None]
        self.strategy.finish_window(sum(completed) / len(completed) if completed else None)
        if self.training_status.step >= self.cfg.training_steps:
            self.module.eval()
            if self.optimizer is not None:
                self.optimizer.zero_grad(set_to_none=True)
            del self.optimizer
            self.optimizer = None

    def feedback(self, feedback: Feedback) -> None:
        if self.training_status.step >= self.cfg.training_steps:
            return
        if self.strategy.add_feedback(np.asarray(feedback.values)):
            self._train_window()

    def pdf(self, xs_discrete: NDArray, xs_continuous: NDArray, c: NDArray | None = None):
        result = self.module.pdf(xs_discrete, xs_continuous, c)
        return None if result is None else np.asarray(result).reshape(-1)

    def discrete_mass(self, subspace: NDArray, c: NDArray | None = None):
        return self.module.discrete_mass(subspace, c)

    def training_samples_remaining(self) -> int | GenerationStatus:
        if self.training_status.inference:
            return self.cfg.max_batch_size
        if self.training_status.step < self.cfg.training_steps:
            remaining = self.strategy.remaining()
            if remaining > 0:
                return remaining
            return GenerationStatus.WAITING
        # If we have reached the training step limit and have not yet set inference mode, we signal the end of the training.
        # Inference is set on snapshot to avoid changing the state of the orchestrator during inference.
        return GenerationStatus.FINISHED

    def enter_inference(self) -> None:
        """Release completed training buffers for a run that no longer needs them.

        Persistent workers call this after preparing their final checkpoint;
        local runs without a checkpoint destination can transition directly.
        """
        if self.training_status.step < self.cfg.training_steps:
            raise ValueError("Inference requires completed training")
        self.module.eval()
        self.training_status.set_inference()
        self.strategy.set_inference()

    def diagnostics(self):
        status = self.training_status
        return {"step": status.step, "last_loss": status.last_loss,
                "trained_samples": status.total_trained_samples, **self.strategy.diagnostics()}

    def _get_device(self) -> torch.device:
        if self.cfg.use_gpu and torch.cuda.is_available():
            count = torch.cuda.device_count()
            if self.cfg.gpu_id != "auto":
                if self.cfg.gpu_id >= count:
                    raise ValueError(f"gpu_id={self.cfg.gpu_id} is outside the {count} visible CUDA devices")
                return torch.device(f"cuda:{self.cfg.gpu_id}")
            # Query before CUDA property/memory probes create this process's
            # contexts. UUIDs preserve CUDA_VISIBLE_DEVICES ordering/filtering.
            try:
                report = subprocess.run(["nvidia-smi", "-q", "-x"], capture_output=True,
                                        text=True, check=True, timeout=5)
                devices = {gpu.findtext("uuid", "").lower().removeprefix("gpu-"): gpu
                           for gpu in ElementTree.fromstring(report.stdout).findall("gpu")}
                for index in range(count):
                    uuid = str(torch.cuda.get_device_properties(index).uuid).lower().removeprefix("gpu-")
                    gpu = devices.get(uuid)
                    processes = gpu.find("processes") if gpu is not None else None
                    if processes is not None and not (processes.text or "").strip() and not len(processes):
                        return torch.device(f"cuda:{index}")
            except (OSError, subprocess.SubprocessError, ElementTree.ParseError):
                pass
            # All busy, unavailable process information, or an unmatched MIG
            # UUID: choose the most free VRAM, breaking ties by visible index.
            index = max(range(count), key=lambda i: torch.cuda.mem_get_info(i)[0])
            return torch.device(f"cuda:{index}")
        return torch.device("cpu")
