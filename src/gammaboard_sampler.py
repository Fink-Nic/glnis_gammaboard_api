"""GammaBoard's public sampler adapter around configurable training orchestrators."""
# type: warning
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import product
from typing import Any, ClassVar, Self, Callable

import numpy as np
from numpy.typing import NDArray

from gammaboard_process import (DiscreteAxisRole, Domain, Feedback, GenerationStatus, RectangularDomain, SampleBatch,
                                Sampler)
from glnis.core.nn.orchestrator import Orchestrator, checked_feedback_values
from glnis.utils.types import Config


@dataclass
class GammaLoopEvaluatorMetadata:
    state_folder: str
    process_id: int
    integrand_name: str
    momentum_space: bool = False
    coordinate_space: str = "x_space"
    domain_axes: list[str] = field(default_factory=lambda: [])
    # Views of one draw under GammaBoard's group_mean; the child describes one view.
    views: int = 1

    @classmethod
    def from_dict(cls, metadata, *, views: int = 1):
        if metadata.get("kind") != "gammaloop":
            raise ValueError("GammaLoop metadata must have kind='gammaloop'")
        return cls(state_folder=str(metadata["state_folder"]), process_id=int(metadata["process_id"]),
                   integrand_name=str(metadata["integrand_name"]),
                   momentum_space=bool(metadata.get("momentum_space", False)),
                   coordinate_space=str(metadata.get("coordinate_space", "x_space")),
                   domain_axes=[str(axis) for axis in metadata.get("domain_axes", [])], views=views)


def group_mean_views(evaluator_metadata) -> int | None:
    """Views per draw of GammaBoard ``group_mean`` metadata, or None for any other evaluator.

    GammaBoard nests the child's metadata as ``{"kind": "group_mean", "views": n,
    "child": {...}}``. A draw then packs ``n`` views of the child's purely
    continuous coordinates. Malformed or nested groups are refused, since they
    cannot describe the packed domain.
    """
    if not evaluator_metadata or evaluator_metadata.get("kind") != "group_mean":
        return None
    views = evaluator_metadata.get("views")
    if type(views) is not int or views < 1:
        raise ValueError(f"group_mean evaluator metadata needs a positive integer views, got {views!r}")
    child = evaluator_metadata.get("child")
    if not isinstance(child, dict):
        raise ValueError("group_mean evaluator metadata needs the child evaluator's metadata table")
    if child.get("kind") == "group_mean":
        raise ValueError("nested group_mean evaluators are unsupported")
    return views


def parse_gammaloop_metadata(evaluator_metadata):
    """GammaLoop metadata, also when wrapped by group_mean; None for other evaluators."""
    views = group_mean_views(evaluator_metadata)
    if views is not None:
        child = evaluator_metadata["child"]
        return GammaLoopEvaluatorMetadata.from_dict(child, views=views) if child.get("kind") == "gammaloop" else None
    if not evaluator_metadata or evaluator_metadata.get("kind") != "gammaloop":
        return None
    return GammaLoopEvaluatorMetadata.from_dict(evaluator_metadata)


def _strata_dims(domain: Domain) -> int:
    """Number of leading stratum axes of a validated domain, which all its branches must share.

    Stratum axes are left-bound: an integrand axis ends them, whatever it contains.
    """
    if isinstance(domain, RectangularDomain):
        return domain.strata_dims
    if domain.axis_role != DiscreteAxisRole.STRATUM:
        return 0
    depths = {_strata_dims(branch.domain) for branch in domain.branches}
    if len(depths) > 1:
        raise ValueError("a rectangular sampler requires the same number of stratum axes in every branch; "
                         f"branches of one stratum axis declare {sorted(depths)} further stratum axes")
    return 1 + depths.pop()


def _merge_config(base: dict, overrides: dict) -> dict:
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            # A different implementation starts with its own settings.
            if "kind" in value and value["kind"] != result[key].get("kind", value["kind"]):
                result[key] = deepcopy(value)
            else:
                result[key] = _merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


@dataclass
class GammaBoardSamplerConfig(Config):
    save_path: str | None = None
    load_path: str | None = None # Exclusively for loading a proposal from a previous stage, not for resuming a run.
    module: dict[str, Any] | None = None
    orchestrator: dict[str, Any] | None = None
    evaluator_metadata: dict[str, Any] | None = None
    parser: dict[str, Any] | None = None
    mapping: dict[str, Any] | None = None
    graph_properties: dict[str, Any] | None = None

    def __post_init__(self):
        for name in ("module", "orchestrator", "evaluator_metadata", "parser", "mapping", "graph_properties"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"{name} must be a configuration table")
            setattr(self, name, deepcopy(value))
        self.module = self.module or {}
        self.orchestrator = self.orchestrator or {}
        if "module_kwargs" in self.orchestrator:
            raise ValueError("configure the proposal through module, not orchestrator.module_kwargs")


@dataclass
class GammaBoardSamplerSnapshot:
    config: dict[str, Any]
    orchestrator_snapshot: dict[str, Any]
    pending_mapping_weights: list[float]
    domain: dict[str, Any]
    weighted_feedback: bool

    def __post_init__(self):
        if not isinstance(self.config, dict) or not self.config:
            raise ValueError("checkpoint must include its configuration")

    @classmethod
    def from_dict(cls, snapshot: dict[str, Any] | Self) -> Self:
        if isinstance(snapshot, cls):
            return snapshot
        values = deepcopy(snapshot)
        return cls(**values) # type: ignore


class GammaBoardSampler(Sampler):
    """Public adapter whose feedback contains raw evaluator values.

    The local runner and direct callers use this class. Its final training
    snapshot also hands the run to inference. GammaBoard workers use
    :class:`GammaBoardProcessSampler`, whose feedback already includes outer weights.
    """

    WEIGHTED_FEEDBACK: ClassVar[bool] = False

    def __init__(self, *, domain: Domain, save_path: str | None = None, load_path: str | None = None,
                 evaluator_metadata: dict | None = None, module: dict | None = None,
                 orchestrator: dict | None = None, parser: dict | None = None,
                 mapping: dict | None = None, graph_properties: dict | None = None,
                 cfg: GammaBoardSamplerConfig | None = None,
                 snapshot: GammaBoardSamplerSnapshot | None = None,
                 fresh_training: bool = False):
        domain.validate()
        self.domain = domain
        self.discrete_cardinalities, self.continuous_dims = domain.require_rectangular_shape()
        strata_dims = _strata_dims(domain)
        self.cfg = deepcopy(cfg) if cfg is not None else GammaBoardSamplerConfig(
            save_path=save_path, load_path=load_path, module=module, orchestrator=orchestrator, parser=parser,
            mapping=mapping, graph_properties=graph_properties, evaluator_metadata=evaluator_metadata)
        self._input_continuous_dims = self.continuous_dims
        views = group_mean_views(self.cfg.evaluator_metadata)
        if views is not None:
            self._check_group_mean(domain, views)
        self.views = views or 1
        if self.cfg.mapping is not None:
            from glnis.core.parser import MetaDataParser
            metadata_parser = MetaDataParser(config=self.cfg.parser, metadata=self.cfg.evaluator_metadata,
                                            graph_properties=self.cfg.graph_properties)
            self.mapping = metadata_parser.get_layered_mapping_instance(self.cfg.mapping)
            output_dims = self.mapping.continuous_dims_out
            if output_dims is not None and output_dims != self._input_continuous_dims:
                raise ValueError("mapping output dimension does not match the public domain")
            self.continuous_dims = self.mapping.continuous_dims_in or self.continuous_dims
        else:
            self.mapping = None

        self._all_discrete_cardinalities = self.discrete_cardinalities + (
            self.mapping.discrete_cardinalities if self.mapping is not None else [])
        self.num_discrete_dims = len(self._all_discrete_cardinalities)
        self._sampled_discrete_indices = np.flatnonzero(np.asarray(self._all_discrete_cardinalities) > 1)
        self._mask_superfluous_cardinalities = len(self._sampled_discrete_indices) != self.num_discrete_dims
        self.orchestrator_domain = RectangularDomain(
            discrete_cardinalities=tuple(int(self._all_discrete_cardinalities[i]) for i in self._sampled_discrete_indices),
            continuous_dims=self.continuous_dims,
            strata_dims=int(sum(i < strata_dims for i in self._sampled_discrete_indices)))
        orchestrator_kwargs: dict[str, Any] = deepcopy(self.cfg.orchestrator or {})
        orchestrator_kind = orchestrator_kwargs.pop("kind", Orchestrator.DEFAULT_KIND)
        orchestrator_kwargs.update(module_kwargs=self.cfg.module, save_path=self.cfg.save_path, load_path=self.cfg.load_path,)

        if snapshot is None:
            self.orchestrator = Orchestrator.from_kind(orchestrator_kind, domain=self.orchestrator_domain, **orchestrator_kwargs)
        else:
            if snapshot.domain != domain.to_dict():
                raise ValueError("checkpoint public domain does not match requested domain")
            if orchestrator_kind != snapshot.orchestrator_snapshot["kind"]:
                raise ValueError("cannot change orchestrator kind while transferring a checkpoint")
            if not fresh_training:
                self._check_pending_feedback(snapshot)
            factory = Orchestrator.from_stage if fresh_training else Orchestrator.from_snapshot
            self.orchestrator: Orchestrator = factory(snapshot=snapshot.orchestrator_snapshot, domain=self.orchestrator_domain, **orchestrator_kwargs) # type: ignore

        self.cfg.orchestrator = {"kind": self.orchestrator.KIND, **self.orchestrator.cfg.to_dict()} # type: ignore
        self.cfg.orchestrator.pop("save_path", None)
        self.cfg.orchestrator.pop("load_path", None)
        self.cfg.orchestrator.pop("module_kwargs", None)
        self.pending_mapping_weights = (list(snapshot.pending_mapping_weights)
                                    if snapshot is not None and not fresh_training else [])

    @classmethod
    def from_snapshot(cls, *, snapshot: Any, domain: Domain,
                      init_args: dict[str, Any] | None = None, evaluator_metadata: Any = None) -> Self:
        """Resume a run, including pending feedback and RNG state.

        init_args overrides output path, device, precision, execution policy and
        generation chunk size. Changing the proposal, mapping, or training settings requires a new stage.
        The checkpoint is read from its recorded source path regardless of the new output path.
        """
        snapshot = GammaBoardSamplerSnapshot.from_dict(snapshot)
        saved = GammaBoardSamplerConfig(**snapshot.config)
        effective = _merge_config(saved.to_dict(), init_args or {})
        if evaluator_metadata is not None:
            effective["evaluator_metadata"] = deepcopy(evaluator_metadata)
        cfg = GammaBoardSamplerConfig(**effective)
        for name in ("module", "mapping", "graph_properties", "parser"):
            if getattr(cfg, name) != getattr(saved, name):
                raise ValueError(f"cannot override {name} during restore; use from_stage for a fresh training run")
        if group_mean_views(cfg.evaluator_metadata) != group_mean_views(saved.evaluator_metadata):
            raise ValueError("cannot change group_mean views during restore; use from_stage for a fresh training run")
        return cls(domain=domain, cfg=cfg, snapshot=snapshot)

    @classmethod
    def from_stage(cls, *, source_state: Any, source_args: dict[str, Any],
                   init_args: dict[str, Any], domain: Domain, evaluator_metadata: Any = None) -> Self:
        """Keep the trained proposal and start fresh training/inference state.

        Stage settings inherit the source configuration, with init_args taking
        precedence. Optimizer, scheduler, counters, and pending feedback belong to
        the new stage. Only ``init_args`` can set its seed; otherwise the
        orchestrator chooses draws that continue rather than repeat the source's.
        The proposal architecture and mapping stay compatible.
        """
        snapshot = GammaBoardSamplerSnapshot.from_dict(source_state)
        saved = GammaBoardSamplerConfig(**snapshot.config)
        cfg = _merge_config(saved.to_dict(), _merge_config(source_args, init_args or {}))
        # An output belongs to the new stage only when explicitly configured.
        cfg["save_path"] = (init_args or {}).get("save_path")
        if evaluator_metadata is not None:
            cfg["evaluator_metadata"] = deepcopy(evaluator_metadata)
        cfg = GammaBoardSamplerConfig(**cfg)
        for name in ("module", "mapping", "graph_properties", "parser"):
            if getattr(cfg, name) != getattr(saved, name):
                raise ValueError(f"stage handoff cannot change {name}")
        # Only an explicit seed belongs to the stage. Without one, the
        # orchestrator continues rather than restarts the source's draws.
        if "seed" not in ((init_args or {}).get("orchestrator") or {}):
            cfg.orchestrator.pop("seed", None)
        return cls(domain=domain, cfg=cfg, snapshot=snapshot, fresh_training=True)

    def snapshot(self) -> Any:
        """Save a checkpoint; completed training then continues in inference.

        The handoff follows a successful write, so a failed final save remains
        retryable. The returned metadata describes the inference sampler.
        """
        snapshot = self._save()
        if self.orchestrator.training_samples_remaining() is GenerationStatus.FINISHED:
            self.orchestrator.enter_inference()
            # The inference metadata shares the binary just prepared.
            snapshot = self._save()
        return snapshot

    def _save(self) -> dict[str, Any]:
        self.orchestrator.cfg.save_path = self.cfg.save_path # type: ignore
        return asdict(GammaBoardSamplerSnapshot(
            config=self.cfg.to_dict(),
            orchestrator_snapshot=self.orchestrator.snapshot().to_dict(),
            pending_mapping_weights=list(self.pending_mapping_weights), domain=self.domain.to_dict(),
            weighted_feedback=self.WEIGHTED_FEEDBACK))

    def generate(self, max_samples: int) -> SampleBatch | GenerationStatus:
        status = self.orchestrator.training_status
        recorded = status.num_generated, status.produced_batches
        result = self.orchestrator.generate(max_samples)
        if isinstance(result, GenerationStatus):
            return result
        try:
            result.xs_discrete, result.xs_continuous, jac, integration_weight = self._apply_mapping(
                self._unmask_discrete(result.xs_discrete), result.xs_continuous)
            if jac is not None:
                mapping_weight = jac * integration_weight
                result.weights *= mapping_weight
                if not self.WEIGHTED_FEEDBACK and result.training_remaining is not None:
                    self.pending_mapping_weights.extend(mapping_weight.tolist())
            if self.WEIGHTED_FEEDBACK:
                # Match the float64 wire codec before committing a pending draw: a draw
                # the worker cannot encode would shift all later feedback.
                weights_f64 = np.asarray(result.weights, dtype=np.float64)
                if not np.isfinite(weights_f64).all() or (weights_f64 <= 0).any():
                    raise ValueError("sampling weights must be finite and positive")
                xs_continuous_f64 = np.asarray(result.xs_continuous, dtype=np.float64)
                if not np.isfinite(xs_continuous_f64).all():
                    raise ValueError("continuous inputs must be finite")
                xs_discrete = np.asarray(result.xs_discrete)
                for index, cardinality in enumerate(self.discrete_cardinalities):
                    col = xs_discrete[:, index]
                    if (col < 0).any() or (col >= cardinality).any():
                        raise ValueError("discrete inputs must lie within domain cardinalities")
        except BaseException:
            # No feedback will arrive for this draw. Keep earlier draws in order.
            status.num_generated, status.produced_batches = recorded
            raise
        return result

    def feedback(self, feedback: Feedback) -> None:
        if self.WEIGHTED_FEEDBACK:
            # Weighted values already include mapping and outer factors; only the
            # orchestrator's own 1/q is removed, without dividing by any factor.
            self.orchestrator.feedback(feedback, importance_weighted=True)
            return
        if self.mapping is None or not self.pending_mapping_weights:
            self.orchestrator.feedback(feedback)
            return
        # Refuse invalid values before they are combined with the mapping weights.
        checked_feedback_values(feedback)
        count = len(feedback.unmasked_values)
        if len(self.pending_mapping_weights) < count:
            raise ValueError("feedback values exceed pending mapping weight length")
        mapped = Feedback(feedback.unmasked_values * np.asarray(self.pending_mapping_weights[:count]), feedback.strata)
        self.orchestrator.feedback(mapped)
        del self.pending_mapping_weights[:count]

    def _check_group_mean(self, domain: Domain, views: int) -> None:
        """Accept only the packed domain of ``views`` purely continuous child views.

        Each draw has one weight ``W`` and receives ``W * mean(f_1, ..., f_n)``, so the
        proposal samples the packed coordinates as a whole. A coordinate mapping would
        give every view its own Jacobian, which that single weight cannot carry, and
        a GammaLoop graph mapping would mistake the packed coordinates for one point.
        """
        if self.discrete_cardinalities or not self.continuous_dims or self.continuous_dims % views:
            raise ValueError(f"group_mean with {views} views needs a purely continuous domain of a positive "
                             f"multiple of {views} coordinates, got {domain.to_dict()}")
        if self.cfg.mapping is not None:
            raise ValueError("a coordinate mapping cannot be applied to group_mean draws: each view would need "
                             "its own Jacobian, but a draw carries one weight; remove the mapping")

    def _check_pending_feedback(self, snapshot: GammaBoardSamplerSnapshot) -> None:
        """Reject pending feedback state this adapter cannot interpret, before restoring."""
        status = snapshot.orchestrator_snapshot.get("training_status") or {}
        outstanding = 0 if status.get("inference", False) else (
            status.get("num_generated", 0) - status.get("num_ingested", 0))
        if outstanding and snapshot.weighted_feedback != self.WEIGHTED_FEEDBACK:
            kind = "weighted" if snapshot.weighted_feedback else "raw"
            raise ValueError(f"checkpoint has {outstanding} draws awaiting {kind} feedback; resume it with "
                             "the matching adapter or start a new stage")
        expected = outstanding if self.mapping is not None and not snapshot.weighted_feedback else 0
        if len(snapshot.pending_mapping_weights) != expected:
            raise ValueError("checkpoint pending mapping weights do not match its outstanding training draws")

    def pdf(self, xs_discrete: NDArray, xs_continuous: NDArray):
        discrete = np.asarray(xs_discrete)
        continuous = np.asarray(xs_continuous)
        count = len(continuous)
        if discrete.shape != (count, len(self.discrete_cardinalities)) or continuous.shape != (count, self._input_continuous_dims):
            raise ValueError("PDF coordinates do not match the public domain")
        if discrete.dtype.kind not in "iu":
            raise ValueError("discrete coordinates must be integers")
        if count == 0:
            return np.empty(0)
        valid = np.isfinite(continuous).all(axis=1)
        for index, cardinality in enumerate(self.discrete_cardinalities):
            valid &= (discrete[:, index] >= 0) & (discrete[:, index] < cardinality)
        result = np.zeros(count)
        if not valid.any():
            return result
        if self.mapping is None:
            density = self.orchestrator.pdf(self._mask_discrete(discrete[valid]), continuous[valid])
            if density is None:
                return None
            result[valid] = density
            return result
        # Hidden mapping channels are summed, using geometric Jacobians rather
        # than the partition weights used by multichannel integration estimators.
        for channel in product(*(range(n) for n in self.mapping.discrete_cardinalities)):
            mapping_discrete = np.tile(np.asarray(channel, dtype=np.int64), (int(valid.sum()), 1))
            all_discrete = np.hstack((discrete[valid], mapping_discrete))
            try:
                mapped = self.mapping.backward(mapping_discrete, continuous[valid].copy())
            except NotImplementedError:
                return None
            density = self.orchestrator.pdf(self._mask_discrete(all_discrete), mapped.continuous)
            if density is None:
                return None
            result[valid] += density * mapped.jacobian
        return result

    def discrete_mass(self, subspaces: list[dict[int, int]]) -> list[float | None]:
        results = []
        for subspace in subspaces:
            discrete = self._subspace_to_discrete(subspace)
            if any(value < 0 or value >= self.discrete_cardinalities[index] for index, value in subspace.items()):
                results.append(0.0)
            elif discrete.shape[1] == 0:
                results.append(1.0)
            else:
                results.append(self.orchestrator.discrete_mass(discrete))
        return results

    def _subspace_to_discrete(self, subspace: dict[int, int]) -> NDArray:
        values = np.full((1, len(self.discrete_cardinalities)), -1, dtype=np.int64)
        for index, value in subspace.items():
            if type(index) is not int or not 0 <= index < values.shape[1]:
                raise ValueError(f"discrete dimension index {index!r} is out of bounds")
            if type(value) is not int:
                raise ValueError("discrete constraints must be integers")
            values[0, index] = value
        sampled = self._mask_discrete(values)
        fixed = np.flatnonzero(sampled[0] >= 0)
        return sampled[:, :int(fixed[-1]) + 1] if len(fixed) else sampled[:, :0]

    def _mask_discrete(self, xs_discrete: NDArray) -> NDArray:
        indices = self._sampled_discrete_indices[self._sampled_discrete_indices < xs_discrete.shape[1]]
        return xs_discrete[:, indices]

    def _unmask_discrete(self, xs_discrete: NDArray) -> NDArray:
        if not self._mask_superfluous_cardinalities:
            return xs_discrete
        result = np.zeros((len(xs_discrete), self.num_discrete_dims), dtype=xs_discrete.dtype)
        result[:, self._sampled_discrete_indices] = xs_discrete
        return result

    def _apply_mapping(self, xs_discrete, xs_continuous, inverse=False):
        if self.mapping is None:
            return xs_discrete, xs_continuous, None, None
        public, auxiliary = np.split(xs_discrete, [len(self.discrete_cardinalities)], axis=1)
        method = self.mapping.backward if inverse else self.mapping.forward
        return public, *method(auxiliary, xs_continuous)

    def diagnostics(self) -> dict[str, Any]:
        return {"orchestrator": self.orchestrator.KIND,
                **self.orchestrator.diagnostics()}

    @property
    def training_status(self):
        return self.orchestrator.training_status

    def persisted_output(self) -> Any:
        return None

    def checkpoint_committed(self, *, snapshot: Any) -> None:
        self.orchestrator.checkpoint_committed(snapshot=snapshot["orchestrator_snapshot"])


class GammaBoardProcessSampler(GammaBoardSampler):
    """GammaBoard worker adapter.

    GammaBoard sends ``W * f``, where ``W`` multiplies this draw's returned weight
    ``J * r / q`` by any later outer factors ``T``. The training target is
    ``J * r * T * f``; the orchestrator recovers it by removing its own ``1/q``.
    """

    WEIGHTED_FEEDBACK = True

    def snapshot(self) -> Any:
        """Save a checkpoint without changing later draws.

        GammaBoard's ``FINISHED`` is permanent, so completed training stays
        finished. Inference continues the proposal in a fresh stage.
        """
        return self._save()
