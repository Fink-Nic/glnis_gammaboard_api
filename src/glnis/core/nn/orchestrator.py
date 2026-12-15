"""Generation, training, and recovery for rectangular sampler modules."""
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
import tempfile
import subprocess
from typing import Any, Literal
from uuid import uuid4
import warnings
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray
import torch

from gammaboard_process import Domain, RectangularDomain, Feedback, SampleBatch, GenerationStatus
from glnis.core.nn.execution import SamplerExecution
from glnis.core.nn.losses import Loss
from glnis.core.nn.sampler_module import MixedFlow, MixedFlowConfig, RectangularSamplerModule
from glnis.core.nn.schedulers import Scheduler
from glnis.utils.types import BuildFromKind, Config, RectangularTrainingStatus


def checked_feedback_values(feedback: Feedback) -> NDArray:
    """Return GammaBoard's masked training values, refusing feedback that cannot be trusted.

    The SDK validates a ``Feedback`` when it is constructed, but its arrays stay
    mutable and direct callers may build their own. Every unmasked value must be
    finite, including rows the stratum mask removes: a nonfinite value marks a
    failed evaluation, and masking it to zero would train on a silently altered
    window. Stratum assignments must label every value within the prefix table.
    This only reads the feedback, so a refusal leaves all caller and training state
    unchanged. Pair it with GammaBoard's ``reject_flagged_rows = true`` so that
    flagged rows fail the batch before any feedback is sent.
    """
    unmasked = np.asarray(feedback.unmasked_values)
    if unmasked.ndim != 1 or unmasked.dtype.kind not in "fiu":
        raise ValueError("feedback values must be a one-dimensional real array")
    unmasked_f64 = unmasked.astype(np.float64, copy=False)
    nonfinite = np.flatnonzero(~np.isfinite(unmasked_f64))
    if len(nonfinite):
        raise ValueError(f"feedback has {len(nonfinite)} nonfinite values, first at row {int(nonfinite[0])}; "
                         "a failed evaluation must fail its batch rather than reach training")
    strata = feedback.strata
    if strata is None:
        return unmasked_f64
    prefixes = getattr(strata, "prefixes", None)
    if not isinstance(prefixes, (list, tuple)) or not prefixes:
        raise ValueError("feedback strata must provide a nonempty prefixes table")
    prefix_len = None
    prev_prefix = None
    for prefix in prefixes:
        if not isinstance(prefix, (list, tuple)) or not prefix or any(type(v) is not int or v < 0 for v in prefix):
            raise ValueError("feedback strata prefixes must be nonempty tuples of nonnegative integers")
        if prefix_len is None:
            prefix_len = len(prefix)
        elif len(prefix) != prefix_len:
            raise ValueError("feedback strata prefixes must have consistent length")
        key = tuple(prefix)
        if prev_prefix is not None and key <= prev_prefix:
            raise ValueError("feedback strata prefixes must be unique and strictly sorted")
        prev_prefix = key
    validated = {}
    for name in ("requested_labels", "actual_labels"):
        raw = getattr(strata, name)
        if not isinstance(raw, np.ndarray):
            raise ValueError(f"feedback stratum {name} must be a numpy integer array")
        if (raw.shape != unmasked.shape or raw.dtype.kind not in "iu"
                or (raw < 0).any() or (raw >= len(prefixes)).any()):
            raise ValueError(f"feedback stratum {name} must label every value within its "
                             f"{len(prefixes)} prefixes")
        validated[name] = raw
    return np.where(validated["requested_labels"] == validated["actual_labels"], unmasked_f64, 0.0)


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
    # Ties these counters and buffers to the binary holding their proposal state.
    # None is the proposal that the configuration itself initializes.
    proposal_id: str | None = None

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
    loss: dict = field(default_factory=lambda: {"kind": "kl_divergence"})
    scheduler: dict | None = field(default_factory=lambda: {"kind": "cosineannealing"})
    execution: dict = field(default_factory=lambda: {"kind": "eager"})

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
        if not isinstance(
                self.module_kwargs, dict) or not isinstance(
                self.loss, dict) or not isinstance(
                self.execution, dict):
            raise ValueError("module_kwargs, loss and execution must be configuration tables")
        if self.scheduler is False:
            self.scheduler = None
        if self.scheduler is not None and not isinstance(self.scheduler, dict):
            raise ValueError("scheduler must be a configuration table, false, or None")
        self.module_kwargs = deepcopy(self.module_kwargs)
        self.loss = deepcopy(self.loss)
        self.scheduler = deepcopy(self.scheduler)
        self.execution = deepcopy(self.execution)
        SamplerExecution.subclass_for_kind(self.execution.get("kind", SamplerExecution.DEFAULT_KIND))


@dataclass
class RectangularOrchestratorSnapshotData:
    module_snapshot: bytes
    optimizer_state: dict | None
    scheduler_state: dict | None = None
    proposal_id: str | None = None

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
    def feedback(self, feedback: Feedback, *, importance_weighted: bool = False) -> None:
        """Consume training feedback in generation order.

        Values are raw targets including coordinate corrections. With
        ``importance_weighted``, they already include the weight ``1/q`` returned by
        ``generate``, which the orchestrator removes using its retained probabilities.
        """

    @abstractmethod
    def snapshot(self) -> OrchestratorSnapshot:
        pass

    @classmethod
    def from_snapshot(cls, *, snapshot: Any, domain: Domain, **kwargs):
        snapshot = OrchestratorSnapshot(**snapshot) if isinstance(snapshot, dict) else snapshot
        return cls.subclass_for_kind(snapshot.kind)._from_snapshot(domain, snapshot, **kwargs)

    @classmethod
    @abstractmethod
    def _from_snapshot(cls, domain: Domain, snapshot: Any, **kwargs):
        pass

    @classmethod
    def from_stage(cls, *, snapshot: Any, domain: Domain, **kwargs):
        snapshot = OrchestratorSnapshot(**snapshot) if isinstance(snapshot, dict) else snapshot
        stage_path = kwargs.get("save_path", getattr(kwargs.get("cfg"), "save_path", None))
        if stage_path is not None:
            stage_path = Path(stage_path)
            # An unacknowledged source's prepared file can hold its only copy of the proposal.
            for source_path in map(Path, filter(None, (snapshot.destination, snapshot.temporary))):
                if source_path.resolve() == stage_path.resolve() or (
                        source_path.is_file() and stage_path.is_file() and source_path.samefile(stage_path)):
                    raise ValueError("stage handoff save_path must differ from the source snapshot's destination "
                                     "and prepared file, if provided")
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
        snapshot = OrchestratorSnapshot(**snapshot)
        if snapshot.temporary is None:
            return
        temporary = Path(snapshot.temporary)
        if temporary.is_file():
            temporary.replace(Path(snapshot.destination))
            temporary.unlink(missing_ok=True)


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
        snapshot_data, prepared = self._read_snapshot(snapshot)
        # Only respect model restore on init, not on checkpoint/stage handoff
        if snapshot is None and self.cfg.load_path is not None:
            snapshot_data = self._read_binary(self.cfg.load_path)
            if snapshot_data is None:
                # Never substitute an untrained proposal for a requested one.
                raise FileNotFoundError(f"load_path proposal binary {self.cfg.load_path!r} does not exist")

        if snapshot_data is None or fresh_training:
            if self.cfg.seed is not None:
                torch.manual_seed(self.cfg.seed)
            elif fresh_training and snapshot is not None:
                # An unseeded stage continues the source's generators from its
                # checkpoint; a new process's own state could repeat their draws.
                self._restore_rng_state(snapshot)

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
            # The binary contains the proposal itself. Never advertise a defensive
            # density floor that the restored model does not actually sample.
            if isinstance(self.module, MixedFlow):
                requested = MixedFlowConfig(uniform_fraction=self.cfg.module_kwargs.get("uniform_fraction", 0.0))
                if requested.uniform_fraction != self.module.cfg.uniform_fraction:
                    raise ValueError("checkpoint uniform_fraction does not match requested uniform_fraction")
        self.module.to(device=self.device, dtype=self.dtype)
        # Inference may reuse this stage's existing binary. A fresh stage must
        # materialize its own proposal even when it starts in inference mode.
        self._proposal_checkpoint = ((snapshot.destination, prepared)
                                    if snapshot is not None and snapshot_data is not None and not fresh_training else None)
        # Exact recovery continues the saved state. A fresh stage owns a new one,
        # which its configuration alone cannot reproduce when it loads a proposal.
        self._proposal_id = (None if snapshot_data is None else
                             uuid4().hex if fresh_training else snapshot.proposal_id)

        # Training status initialization
        if snapshot is not None and snapshot.training_status is not None and not fresh_training:
            self.training_status = RectangularTrainingStatus.from_json_dict(snapshot.training_status)
            if self.training_status.training_batch_size != self.cfg.training_batch_size:
                raise ValueError("checkpoint training window does not match training_batch_size")
        else:
            self.training_status = RectangularTrainingStatus(
                sample_dim=self.domain.continuous_dims + self.num_discrete_dims,
                training_batch_size=self.cfg.training_batch_size,
                strat_cardinalities=self.domain.discrete_cardinalities[:self.domain.strata_dims],
                inference=self.cfg.training_steps == 0)
        self.training_status.to(self.device, self.dtype)

        # Optimizer and scheduler initialization
        parameters = [p for p in self.module.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(parameters, lr=self.cfg.learning_rate) if parameters else None
        if self.cfg.training_steps and self.optimizer is None:
            raise ValueError("training requires a sampler module with trainable parameters")
        self.scheduler = (Scheduler.from_kwargs(optimizer=self.optimizer, training_steps=self.cfg.training_steps,
                                                **self.cfg.scheduler)
                          if self.cfg.scheduler is not None and self.optimizer is not None else None)
        self.module.train(self.training_status.step < self.cfg.training_steps)
        self.execution = SamplerExecution.from_kwargs(module=self.module, **self.cfg.execution)
        if snapshot_data is not None and not fresh_training:
            if snapshot_data.optimizer_state is not None and self.optimizer is not None:
                self.optimizer.load_state_dict(snapshot_data.optimizer_state)
            if snapshot_data.scheduler_state is not None and self.scheduler is not None:
                self.scheduler.load_state_dict(snapshot_data.scheduler_state)

        # Restore last, after all reconstruction that might consume random numbers.
        if snapshot is not None and not fresh_training:
            self._restore_rng_state(snapshot)

    def _restore_rng_state(self, snapshot: OrchestratorSnapshot) -> None:
        """Set the recorded CPU generator, and the CUDA one only on a CUDA device."""
        if snapshot.torch_cpu_rng_state is not None:
            torch.set_rng_state(torch.ByteTensor(snapshot.torch_cpu_rng_state, device="cpu"))
        if snapshot.torch_gpu_rng_state is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(torch.ByteTensor(snapshot.torch_gpu_rng_state, device="cpu"), self.device)

    def _read_snapshot(self, snapshot: OrchestratorSnapshot | None):
        """Read the binary that belongs to this metadata, and its path if still unpublished.

        Metadata can be durable although its acknowledgement never arrived: the
        prepared file then holds its state while the destination holds an older one.
        Acknowledgement moves that file to the destination, so read it first. This
        never publishes or removes a file. A binary of any other proposal state is
        not a substitute, since the saved counters and buffers would not describe it.
        """
        if snapshot is None:
            return None, None
        for path in (snapshot.temporary, snapshot.destination):
            data = None if path is None else self._read_binary(path)
            if data is not None and data.proposal_id == snapshot.proposal_id:
                return data, path if path == snapshot.temporary else None
        if snapshot.proposal_id is not None or (snapshot.training_status or {}).get("num_generated", 0):
            raise ValueError(
                "checkpoint binary for this snapshot is missing or was replaced by another proposal state: "
                f"destination {snapshot.destination!r}, prepared file {snapshot.temporary!r}; use a snapshot whose "
                "binary exists, or start a new run from a published proposal with load_path")
        # Initial checkpoint without any progress: re-initialize module, optimizer and scheduler from config.
        return None, None

    @staticmethod
    def _read_binary(path: str) -> RectangularOrchestratorSnapshotData | None:
        try:
            # Let module/buffer placement and optimizer loading move their own
            # tensors, preserving Adam's CPU step counters.
            with Path(path).open("rb") as stream:
                data = torch.load(stream, weights_only=False, map_location="cpu")
        except FileNotFoundError:
            return None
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
            proposal_id=self._proposal_id,
        )
        previous = self._proposal_checkpoint
        # Saving never changes live state: completed training stays FINISHED. Its
        # proposal, like an inference proposal, no longer changes.
        frozen = self.training_status.inference or self.training_status.step >= self.cfg.training_steps
        if frozen and previous is not None:
            previous_destination, previous_temporary = previous
            # Repeated snapshots before acknowledgement share the prepared binary,
            # so any subsequent acknowledgement can publish it. Until then, the
            # destination may still hold an older proposal and is not reused.
            source = destination if previous_temporary is None else Path(previous_temporary)
            if Path(previous_destination).resolve() == destination.resolve() and source.is_file():
                snapshot.temporary = previous_temporary
                return snapshot
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = RectangularOrchestratorSnapshotData(
            module_snapshot=self.module.snapshot(),
            optimizer_state=self.optimizer.state_dict() if self.optimizer is not None else None,
            scheduler_state=self.scheduler.state_dict() if self.scheduler is not None else None,
            proposal_id=self._proposal_id,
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
        self._proposal_checkpoint = (str(destination), snapshot.temporary)
        return snapshot

    def checkpoint_committed(self, *, snapshot: Any) -> None:
        destination, temporary = self._proposal_checkpoint or (None, None)
        prepared = temporary is not None and Path(temporary).is_file()
        super().checkpoint_committed(snapshot=snapshot)
        if prepared and not Path(temporary).is_file():
            self._proposal_checkpoint = (destination, None)

    @classmethod
    def _from_snapshot(cls, domain, snapshot, cfg=None, **kwargs):
        if snapshot.kind != cls.KIND:
            raise ValueError("checkpoint orchestrator kind does not match requested kind")
        saved = RectangularOrchestratorConfig.from_kwargs(**snapshot.cfg_kwargs)
        effective = cfg or RectangularOrchestratorConfig.from_kwargs(**{**saved.to_dict(), **kwargs})
        for name, value in saved.to_dict().items():
            if name not in cls.RESTORE_OVERRIDES and effective.to_dict()[name] != value:
                raise ValueError(f"cannot override {name} during restore; use from_stage for a fresh training run")
        # Completed training and inference no longer use the recorded strata.
        status = snapshot.training_status
        if status is not None and status.get("step", 0) < effective.training_steps:
            recorded = list(status["strat_cardinalities"])
            expected = list(domain.discrete_cardinalities[:domain.strata_dims])
            if recorded != expected:
                raise ValueError(
                    f"checkpoint training state has stratum cardinalities {recorded}, but the domain's sampled stratum "
                    f"axes have {expected}; earlier versions ignored strata of nested discrete domains. Use from_stage "
                    "to keep the proposal and start fresh training state")
        return cls(domain=domain, cfg=effective, snapshot=snapshot)

    @staticmethod
    def _stage_seed(source_seed: int) -> int:
        """Seed of a fresh stage that inherits ``source_seed`` instead of naming its own.

        Reusing the source seed would restart the source's draws. This is NumPy's
        first ``SeedSequence`` child of the recorded seed, so it depends on nothing
        else. PyTorch's CPU generator uses only a seed's low 32 bits: the child is a
        32-bit value that never equals those of its source.
        """
        child = int(np.random.SeedSequence(source_seed).spawn(1)[0].generate_state(1)[0])
        return child ^ 1 if child == source_seed & 0xFFFF_FFFF else child

    @classmethod
    def _from_stage(cls, domain, snapshot, cfg=None, **kwargs):
        saved = RectangularOrchestratorConfig.from_kwargs(**snapshot.cfg_kwargs)
        # An explicit seed, None included, is used as given. Otherwise a seeded
        # source's stage uses a child seed, and an unseeded source's stage
        # continues the generator state recorded by the source checkpoint.
        if cfg is None and "seed" not in kwargs and saved.seed is not None:
            kwargs["seed"] = cls._stage_seed(saved.seed)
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
        status = self.training_status
        recorded = status.num_generated, status.produced_batches
        try:
            for start in range(0, count, self.cfg.max_batch_size):
                size = min(self.cfg.max_batch_size, count - start)
                if self.execution.cuda_graphs and self.device.type == "cuda":
                    torch.compiler.cudagraph_mark_step_begin()
                with torch.inference_mode() if status.inference else torch.no_grad():
                    samples, prob = self.execution.sample(size, return_prob=True)
                weights[start:start + size] = self._importance_weights(samples, prob)
                if not status.inference:
                    if self.domain.strata_dims > 0:
                        disc, _ = self.module.to_disc_cont(samples)
                        stratum = disc[:, :self.domain.strata_dims].astype(np.int64)
                    else:
                        stratum = None
                    status.add_generation_data(samples, prob, stratum)
                discrete[start:start + size], continuous[start:start + size] = self.module.to_disc_cont(samples)
        except BaseException:
            # The caller receives no part of a failed draw. Forget its completed
            # chunks, or later feedback would be matched to the wrong samples.
            status.num_generated, status.produced_batches = recorded
            raise
        return SampleBatch(xs_continuous=continuous, xs_discrete=discrete, weights=weights,
                           training_remaining=None if self.training_status.inference else remaining)

    @staticmethod
    def _importance_weights(samples: torch.Tensor, prob: torch.Tensor) -> NDArray:
        """Return 1/q, refusing draws that cannot be used as importance samples.

        A positive q below about 1/max of its precision still has an infinite
        reciprocal. Finite coordinates outside the unit cube are not an error here.
        """
        if not torch.isfinite(prob).all() or torch.any(prob <= 0):
            raise ValueError("sampler returned nonpositive or nonfinite probabilities")
        if not torch.isfinite(samples).all():
            raise ValueError("sampler returned nonfinite coordinates")
        with np.errstate(over="ignore"):
            weights = 1 / prob.numpy(force=True)
        if not np.isfinite(weights).all():
            raise ValueError("sampler returned probabilities with nonfinite reciprocal weights")
        return weights

    def optimization_step(self) -> None:
        if self.optimizer is None:
            raise ValueError("optimization requires a sampler module with trainable parameters")
        self.optimizer.zero_grad()
        last_loss = None
        if not torch.any(self.training_status.ingested_weights):
            last_loss = 0.0
        else:
            if self.execution.cuda_graphs and self.device.type == "cuda":
                torch.compiler.cudagraph_mark_step_begin()
            q_test = self.execution.prob(self.training_status.generated_samples)
            loss = self.loss_function(self.training_status, q_test)
            if not torch.isfinite(loss).item():
                warnings.warn("nonfinite batch loss: skipping optimization", RuntimeWarning)
            else:
                loss.backward()
                # Adam accumulates squares: their overflow would freeze parameters for good.
                if all(p.grad is None or torch.isfinite(p.grad.square()).all() for p in self.module.parameters()):
                    self.optimizer.step()
                    last_loss = loss.item()
                    if self.scheduler is not None:
                        self.scheduler.step()
                else:
                    warnings.warn("nonfinite batch gradients: skipping optimization", RuntimeWarning)
        self.training_status.finish_step(last_loss)
        # Binaries saved so far hold an earlier state.
        self._proposal_id, self._proposal_checkpoint = uuid4().hex, None
        if self.training_status.step >= self.cfg.training_steps:
            self.module.eval()
            self.optimizer.zero_grad(set_to_none=True)
            del self.optimizer
            self.optimizer = None

    def feedback(self, feedback: Feedback, *, importance_weighted: bool = False) -> None:
        # Invalid feedback fails even when completed training would ignore it.
        values = checked_feedback_values(feedback)
        if self.training_status.step >= self.cfg.training_steps:
            return
        self.training_status.add_feedback_data(values, importance_weighted=importance_weighted)
        if self.training_status.test_ready_for_training():
            self.optimization_step()

    def pdf(self, xs_discrete: NDArray, xs_continuous: NDArray, c: NDArray | None = None):
        result = self.module.pdf(xs_discrete, xs_continuous, c)
        return None if result is None else np.asarray(result).reshape(-1)

    def discrete_mass(self, subspace: NDArray, c: NDArray | None = None):
        return self.module.discrete_mass(subspace, c)

    def training_samples_remaining(self) -> int | GenerationStatus:
        if self.training_status.inference:
            return self.cfg.max_batch_size
        if self.training_status.step < self.cfg.training_steps:
            remaining = self.cfg.training_batch_size - self.training_status.num_generated
            if remaining > 0:
                return remaining
            return GenerationStatus.WAITING
        # Completed training stays finished until an explicit enter_inference().
        return GenerationStatus.FINISHED

    def enter_inference(self) -> None:
        """Continue completed training in inference, releasing its training buffers.

        Snapshots never make this transition. The raw adapter makes it after
        preparing its final checkpoint, and local runs without a checkpoint
        destination make it directly. GammaBoard workers stay finished and
        continue in a fresh inference stage instead.
        """
        if self.training_status.step < self.cfg.training_steps:
            raise ValueError("Inference requires completed training")
        self.module.eval()
        self.training_status.set_inference()

    def diagnostics(self):
        status = self.training_status
        return {"step": status.step, "last_loss": status.last_loss,
                "trained_samples": status.total_trained_samples}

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
