# type: ignore
from collections.abc import Iterator, Mapping
import functools, itertools
import math
from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Any, ClassVar, Dict, Iterable, List, Self

import numpy as np
from numpy.typing import DTypeLike, NDArray
import torch
from torch._tensor import Tensor

from glnis.utils.helpers import chunks


type LayerResult = NDArray | List | None


@dataclass
class GraphProperties:
    """
    Holds all essential properties of a Feynman graph, including edge information, graph signature, and orientation details.
    Attributes:
        edge_masses (NDArray): Masses of the edges in the graph.
        edge_momentum_shifts (NDArray): Momentum shifts associated with each edge.
        graph_signature (NDArray): Signature of the graph, representing its structure.
        generation_lmb_edges (NDArray): Edges associated with the generation loop momentum basis of the graph.
        lmb_edges (NDArray): Edges associated with the loop momentum basis.
        graph_external_vertices (List[int]): List of external vertices in the graph.
        edge_src_dst_vertices (List[List[int]]): Source and destination vertices for each edge.
        edge_external_sigs (List[List[float]]): External signatures for each edge.
        external_momenta (List[List[float]]): External momenta associated with the graph.
        orientation_ids (List[int]): Identifiers for different orientations of the graph.
        orientation_signatures (List[List[int]]): Signatures corresponding to each orientation.
        e_cm (float): Center-of-mass energy for the graph.
        channel_transforms (NDArray): Forward matrix transforms for each channel, mapping to the channel basis.
        channel_inv_transforms (NDArray): Inverse matrix transforms for each channel, mapping from the channel basis.
    """

    edge_masses: NDArray
    edge_momentum_shifts: NDArray
    graph_signature: NDArray = field(default_factory=list)
    generation_lmb_edges: NDArray = field(default_factory=list)
    lmb_edges: NDArray = field(default_factory=list)
    graph_external_vertices: List[int] = field(default_factory=list)
    edge_src_dst_vertices: List[List[int]] = field(default_factory=list)
    edge_external_sigs: List[List[float]] = field(default_factory=list)
    external_momenta: List[List[float]] = field(default_factory=list)
    orientation_ids: List[int] = field(default_factory=list)
    orientation_signatures: List[List[int]] = field(default_factory=list)
    e_cm: float = 0.0

    def __post_init__(self: "GraphProperties"):
        if len(self.orientation_ids) != len(self.orientation_signatures):
            raise ValueError(
                "Length of orientation_ids and orientation_signatures must match."
            )
        TOLERANCE = 1e-10
        self.edge_masses = np.array(self.edge_masses, dtype=np.float64)
        self.edge_momentum_shifts = np.array(self.edge_momentum_shifts, dtype=np.float64)
        self.graph_signature = np.array(self.graph_signature, dtype=np.int64)
        self.generation_lmb_edges = np.array(self.generation_lmb_edges, dtype=np.uint64)
        self.lmb_edges = np.array(self.lmb_edges, dtype=np.uint64)
        self.n_loops: int = len(self.graph_signature[0])
        self.n_edges: int = len(self.edge_masses)
        self.edge_ismassive: list[bool] = [
            mass > TOLERANCE for mass in self.edge_masses
        ]
        self.n_channels = self.lmb_edges.shape[0]
        self.n_orientations = len(self.orientation_ids)

        self.channel_masses = self.edge_masses[self.lmb_edges].reshape(self.n_channels, self.n_loops)
        self.channel_momentum_shifts = self.edge_momentum_shifts[self.lmb_edges].reshape(
            self.n_channels, 3*self.n_loops)
        try:
            # Calculate the inverse lmb transforms, ordered as the LMBs in graph properties
            self.channel_transforms = self.graph_signature[
                self.lmb_edges
            ].reshape(self.n_channels, self.n_loops, self.n_loops)
            # Inverse transform of each channel
            self.channel_inv_transforms = np.linalg.inv(self.channel_transforms)
            self.generation_transform = self.graph_signature[
                self.generation_lmb_edges
            ].reshape(self.n_loops, self.n_loops)
            self.generation_inv_transform = np.linalg.inv(self.generation_transform)
        except:
            # Allows for instantiation before parsing is fully complete
            self.channel_transforms = np.zeros(
                (0, self.n_loops, self.n_loops), dtype=np.float64
            )
            self.channel_inv_transforms = np.zeros(
                (0, self.n_loops, self.n_loops), dtype=np.float64
            )
            self.generation_transform = np.zeros(
                (self.n_loops, self.n_loops), dtype=np.float64
            )
            self.generation_inv_transform = np.zeros(
                (self.n_loops, self.n_loops), dtype=np.float64
            )

    def as_init_dict(self: "GraphProperties") -> Dict[str, Any]:
        return dict(
            edge_masses=self.edge_masses.tolist(),
            edge_momentum_shifts=self.edge_momentum_shifts.tolist(),
            graph_signature=self.graph_signature.tolist(),
            generation_lmb_edges=self.generation_lmb_edges.tolist(),
            lmb_edges=self.lmb_edges.tolist(),
            graph_external_vertices=self.graph_external_vertices,
            edge_src_dst_vertices=self.edge_src_dst_vertices,
            edge_external_sigs=self.edge_external_sigs,
            external_momenta=self.external_momenta,
            orientation_ids=self.orientation_ids,
            orientation_signatures=self.orientation_signatures,
            e_cm=self.e_cm,
        )

    def to_generation_lmb_rep(
        self, momenta: NDArray, channel: NDArray
    ) -> NDArray:
        """
        Transforms the loop momenta from the channel loop momentum basis to the edge generation basis of the graph.

        Args:
            momenta: shape (n_samples, n_loops*3)
            channel: shape (n_samples, 1)
        Returns:
            shape (n_samples, n_loops*3)
        """
        edges = self.lmb_edges[channel]
        momenta -= self.channel_momentum_shifts[channel.ravel()]

        transform = self.generation_transform @ self.channel_inv_transforms
        sample_transform = transform[channel.ravel()]
        result = sample_transform @ momenta.reshape(-1, self.n_loops, 3)
        result = result.reshape(-1, self.n_loops * 3)

        return result

    def from_generation_lmb_rep(
        self, momenta: NDArray, channel: NDArray
    ) -> NDArray:
        """
        Transforms the loop momenta from the edge generation basis of the graph to the channel loop momentum basis.

        Args:
            momenta: shape (n_samples, n_loops*3)
            channel: shape (n_samples, 1)
        Returns:
            shape (n_samples, n_loops*3)
        """
        edges = self.lmb_edges[channel]

        transform = self.channel_transforms @ self.generation_inv_transform
        sample_transform = transform[channel.ravel()]
        result = sample_transform @ momenta.reshape(-1, self.n_loops, 3)
        result = result.reshape(-1, self.n_loops * 3)
        result += self.channel_momentum_shifts[channel.ravel()]

        return result


class LayerData:
    """
    Holds the data to be passed along the evaluation chain. Data is stored as a contiguous numpy array, and
    accessed via property getters and setters. Getters return a view, except for `discrete`, which is cast to uint64.
    The state of the object is only updated when update() is called, which also keeps track of the time since the last update,
    and deals with non-finite values, and stores a copy of the state that caused those values.
    Getting a property that has been set, but not updated, will trigger an update.
    Attributes:
        jac (NDArray[float], shape=(n, 1)): Jacobian of the transformation from x-space to the
            integration variables for each sample.
        wgt (NDArray[float], shape=(n, 1)): Weight of each sample (e.g. from importance sampling).
        f_real (NDArray[float], shape=(n, 1)): Real part of the function value at each sample.
        f_imag (NDArray[float], shape=(n, 1)): Imaginary part of the function value at each sample.
        momenta (NDArray[float], shape=(n, m)): Momenta at which the function is evaluated; `m`
            denotes the number of momentum components tracked per sample.
        continuous (NDArray[float], shape=(n, c)): Continuous coordinates of the samples; `c` denotes
            the number of continuous features per sample.
        discrete (NDArray[int], shape=(n, d)): Discrete coordinates of the samples; `d` denotes the
            number of discrete features per sample. Accessors return this as unsigned integers
            (cast to `uint64`).
    """

    POSITIONS: Dict[str, int] = dict(
        jac=0,
        wgt=1,
        f_real=2,
        f_imag=3,
        momenta=4,
        continuous=5,
        discrete=6,
        strata=7,
    )

    def __init__(
        self: "LayerData",
        n_points: int = 0,
        n_mom: int = 0,
        n_cont: int = 0,
        n_disc: int = 0,
        n_strata: int = 0,
        _existing_data: NDArray | None = None,
        _existing_structure: NDArray | None = None,
        _existing_active_structure: NDArray | None = None,
        dtype: DTypeLike | None = None,
    ):
        self._timestamp = perf_counter()
        self._t_init = perf_counter()

        self._pending_data: Dict[str, NDArray] = dict()
        self._structure = np.zeros(len(LayerData.POSITIONS), dtype=np.uint32)

        # Initializing from existing LayerData object data
        if not (_existing_data is None or _existing_structure is None):
            self._data = _existing_data.copy()
            self.dtype = self._data.dtype
            self._structure = _existing_structure.copy()
            if _existing_active_structure is None:
                self._active_structure = self._structure.copy()
            else:
                self._active_structure = _existing_active_structure.copy()
            self.n_points = self._data.shape[0]
            self.success = np.isfinite(self._data).all(axis=1)
        else:
            self.n_points = int(n_points)
            self.dtype = np.dtype(np.float64) if dtype is None else dtype
            # Set the dimensions of the data
            self._structure[LayerData.POSITIONS["jac"]] = 1
            self._structure[LayerData.POSITIONS["wgt"]] = 1
            self._structure[LayerData.POSITIONS["f_real"]] = 1
            self._structure[LayerData.POSITIONS["f_imag"]] = 1
            self._active_structure = self._structure.copy()
            self._structure[LayerData.POSITIONS["momenta"]] = n_mom
            self._structure[LayerData.POSITIONS["continuous"]] = n_cont
            self._structure[LayerData.POSITIONS["discrete"]] = n_disc
            self._structure[LayerData.POSITIONS["strata"]] = n_strata
            self._data = np.zeros(
                (self.n_points, self._structure.sum()), dtype=self.dtype
            )
            self._data[:, LayerData.POSITIONS["jac"]] = 1
            self._data[:, LayerData.POSITIONS["wgt"]] = 1
            self.success = np.ones(self.n_points, dtype=np.bool)

        self.failures: Dict[str, NDArray] = dict()
        self._processing_times = dict(processing=perf_counter() - self._timestamp)
        self._timestamp = perf_counter()

    @staticmethod
    def _timer(func):
        @functools.wraps(func)
        def wrapper_timer(self: "LayerData", *args, **kwargs):
            start_time = perf_counter()
            value = func(self, *args, **kwargs)
            self._processing_times["processing"] += perf_counter() - start_time
            return value

        return wrapper_timer

    @_timer
    def update(self, kind: str = "unspecified") -> None:
        """
        Updates state according to data in _pending_data. Will update the processing time of the
        processing step 'kind' based on the elapsed time since last update. Will also mask
        non-finite values and update failures accordingly.
        """
        if len(self._pending_data) == 0:
            self._update_processing_times(kind)
            return

        next_success = np.ones(self.n_points, dtype=np.bool)
        for v in self._pending_data.values():
            next_success = np.logical_and(next_success, np.isfinite(v).all(axis=1))

        new_failures_mask = np.logical_and(self.success, ~next_success)
        # A later successful stage cannot recover a sample that failed earlier.
        self.success = np.logical_and(self.success, next_success)

        if new_failures_mask.any():
            caused_failures = self._data[new_failures_mask]
            if kind in self.failures:
                self.failures[kind] = np.vstack((self.failures[kind], caused_failures))
            else:
                self.failures[kind] = caused_failures

        # Converting from iter to list allows us to remove items during loop
        for name in list(self._pending_data.keys()):
            idx = LayerData.POSITIONS[name]
            offset = self._structure[:idx].sum()
            value = self._pending_data.pop(name)
            dim = value.shape[1]
            self._active_structure[idx] = dim
            self._data[:, offset: offset + dim] = value

        self._data[~self.success] = 0

        # Update processing times according to time since last update
        self._update_processing_times(kind)

    def get_processing_times(self) -> Dict[str, float]:
        if len(self._pending_data) > 0:
            self.update("processing_times_getter")
        processing_times = dict(self._processing_times)
        processing_times["total_time"] = sum(t for t in processing_times.values())
        return processing_times

    def wake(self) -> None:
        """
        Updates the timestamp to the current time without any other side-effects.
        Useful when the LayerData object sits idle, e.g. after retrieving it from a Queue.
        """
        self._timestamp = perf_counter()

    @_timer
    def as_chunks(self, n_chunks: int, n_cores: int = 1) -> Iterable["LayerData"]:
        """
        Yields the data in n_chunks chunks, as LayerData objects. If the data is split across multiple cores,
        but was sampled on a single core, use the n_cores argument to properly keep track of relative CPU time.
        """
        if len(self._pending_data) > 0:
            self.update("as_chunks")

        data_chunks: Iterable[NDArray] = chunks(self._data, n_chunks)
        offset = 0
        for chunk_id, data_chunk in enumerate(data_chunks):
            chunk = LayerData(
                _existing_data=data_chunk,
                _existing_structure=self._structure,
                _existing_active_structure=self._active_structure,
            )
            chunk._t_init = self._t_init
            chunk.success = self.success[offset:offset + len(data_chunk)].copy()
            offset += len(data_chunk)
            # We add the metadata to the first chunk, and duplicate the processing time n_cores times
            if chunk_id == 0:
                chunk.failures = {key: value.copy() for key, value in self.failures.items()}
            if chunk_id < n_cores:
                chunk._processing_times = self._processing_times.copy()

            yield chunk

    @property
    def jac(self: "LayerData"):
        return self._get_data("jac")

    @jac.setter
    def jac(self: "LayerData", value: LayerResult):
        self._set_data("jac", value)

    @property
    def wgt(self: "LayerData"):
        return self._get_data("wgt")

    @wgt.setter
    def wgt(self: "LayerData", value: LayerResult):
        self._set_data("wgt", value)

    @property
    def momenta(self: "LayerData"):
        return self._get_data("momenta")

    @momenta.setter
    def momenta(self: "LayerData", value: LayerResult):
        self._set_data("momenta", value)

    @property
    def f_real(self: "LayerData"):
        return self._get_data("f_real")

    @f_real.setter
    def f_real(self: "LayerData", value: LayerResult):
        self._set_data("f_real", value)

    @property
    def f_imag(self: "LayerData"):
        return self._get_data("f_imag")

    @f_imag.setter
    def f_imag(self: "LayerData", value: LayerResult):
        self._set_data("f_imag", value)

    @property
    def func_val(self: "LayerData"):
        if len(self._pending_data) > 0:
            self.update("func_val_setter")
        return self._get_data("f_real") + 1j * self._get_data("f_imag")

    @func_val.setter
    def func_val(self: "LayerData", value: NDArray[np.complexfloating]):
        if value is None:
            self._set_data("f_real", None)
            self._set_data("f_imag", None)
            return
        if np.iscomplexobj(value):
            self._set_data("f_real", value.real)
            self._set_data("f_imag", value.imag)
        else:
            self._set_data("f_real", value)
            self._set_data("f_imag", np.zeros_like(value))

    @property
    def continuous(self: "LayerData"):
        return self._get_data("continuous")

    @continuous.setter
    def continuous(self: "LayerData", value: LayerResult):
        self._set_data("continuous", value)

    @property
    def discrete(self: "LayerData"):
        return self._get_data("discrete").astype(np.uint64)

    @discrete.setter
    def discrete(self: "LayerData", value: LayerResult):
        self._set_data("discrete", value)

    @property
    def strata(self: "LayerData"):
        return self._get_data("strata").astype(np.uint64)

    @strata.setter
    def strata(self: "LayerData", value: LayerResult):
        self._set_data("strata", value)

    def _to_layer_data(self: "LayerData", value: LayerResult) -> NDArray:
        """
        Converts input to numpy NDArray of type self.dtype. Complex values must be passed
        separately as real and complex parts. Used in property setters.

        :param value: User data
        :type value: Tensor | NDArray | None
        :return:
        :rtype: NDArray
        """
        if value is None:
            return np.zeros(dtype=self.dtype, shape=(self.n_points, 0))

        match value:
            case list():
                output = np.array(value, dtype=self.dtype)
            case np.ndarray():
                output = value.astype(self.dtype)
            case _:
                raise ValueError(
                    "LayerData objects accept only numpy ndarray, list or None."
                )

        if self.n_points == 0:
            if output.size:
                raise ValueError("Cannot assign nonempty data to an empty LayerData.")
            columns = int(np.prod(output.shape[1:])) if output.ndim > 1 else 1
            return output.reshape(0, columns)
        return output.reshape(self.n_points, -1)

    def _update_processing_times(
        self: "LayerData", kind: str = "unspecified"
    ) -> None:
        processing_time = perf_counter() - self._timestamp
        if kind in self._processing_times:
            self._processing_times[kind] += processing_time
        else:
            self._processing_times[kind] = processing_time
        self._timestamp = perf_counter()

    @_timer
    def _set_data(
        self: "LayerData",
        name: str,
        value: LayerResult,
    ) -> None:
        # state will only be updated when update is called
        self._pending_data[name] = self._to_layer_data(value)

    @_timer
    def _get_data(self: "LayerData", name: str):
        if name in self._pending_data.keys():
            self.update(name + "_getter")

        idx = LayerData.POSITIONS[name]
        offset = self._structure[:idx].sum()
        dim = self._active_structure[idx]
        return self._data[:, offset: offset + dim]


@dataclass
class SinglePhaseResult:
    """
    Implements the Welford's online algorithm for mean and error calculation, which allows for numerically stable updates of the mean and error as new data points are added. This is particularly useful in the context of Monte Carlo integration, where we want to accumulate results from multiple samples without having to store all individual sample values.
    Attributes:
        mean (float): The current mean of the monte carlo estimate.
        error (float): The current error of the monte carlo estimate.
        rsd (float): The relative standard deviation of the monte carlo estimate.
        tvar (float): The relative time variance of the monte carlo estimate, calculated as RSD^2 * time per sample.
    """

    mean: float = 0
    _n: int = 0
    _total_time: float = 0
    _m2: float = 0  # Internal variable for error calculation

    @property
    def std(self: "SinglePhaseResult") -> float:
        if self._n < 2:
            return 0.0  # Not enough data to calculate error
        return np.sqrt(self._m2 / (self._n - 1))

    @property
    def error(self: "SinglePhaseResult") -> float:
        if self._n < 2:
            return 0.0
        return np.sqrt(self._m2 / (self._n - 1) / self._n)

    @property
    def rsd(self: "SinglePhaseResult") -> float:
        if self.mean == 0:
            return 0.0
        return self.std / np.abs(self.mean)

    @property
    def tvar(self: "SinglePhaseResult") -> float:
        return self.error**2 * self._total_time

    def combine_with(self: "SinglePhaseResult", other: "SinglePhaseResult") -> None:
        total_points = self._n + other._n
        if total_points == 0:
            return  # No data to combine
        delta = other.mean - self.mean
        self.mean += delta * other._n / total_points
        self._m2 += other._m2 + delta**2 * self._n * other._n / total_points
        self._n = total_points
        self._total_time += other._total_time

    def combine_with_stratified(
        self: "SinglePhaseResult", other: "SinglePhaseResult"
    ) -> None:
        """
        Combines this result with another SinglePhaseResult using stratified sampling combination rules.
        Objects obtained this way should combine all stratified results at once, and be fully recalculated
        from strata each time a sample batch is added.
        """
        total_points = self._n + other._n
        if total_points == 0:
            return
        self.mean = (
            (self.mean * self._n + other.mean * other._n) / total_points
            if total_points > 0
            else 0
        )
        # Achieves "combined.variance = self.variance + other.variance"
        self._m2 = (
            (
                (self._n / total_points)**2 * self.error**2
                + (other._n / total_points)**2 * other.error**2
            )
            * (total_points - 1)
            * total_points
            if total_points > 1
            else 0
        )
        self._n = total_points
        self._total_time += other._total_time

    @classmethod
    def from_values(
        cls: "SinglePhaseResult", values: NDArray, total_time: float = 0
    ) -> "SinglePhaseResult":
        n = values.size
        return cls(
            _n=n,
            _total_time=total_time,
            mean=np.mean(values).item() if n > 0 else 0.0,
            _m2=np.sum((values - np.mean(values)) ** 2).item() if n > 1 else 0.0,
        )

    @classmethod
    def cat(
        cls: "SinglePhaseResult", results: List["SinglePhaseResult"]
    ) -> "SinglePhaseResult":
        combined = cls()
        for result in results:
            combined.combine_with(result)
        return combined


@dataclass
class Result:
    """
    Holds the results of the integration, including the number of points, total time taken, and the results for the real and
    imaginary parts of the integral, as well as their absolute values. The results for each phase are stored in `SinglePhaseResult`
    objects, which allow for stable updates of the mean and error as new data points are added. The Result class also provides methods
    for combining results from different batches of samples, either using standard combination rules or stratified sampling combination rules.
    Attributes:
        n_points (int): The total number of points sampled.
        total_time (float): The total time taken for the integration.
        real (SinglePhaseResult): The result calculated on the real part of the integrand.
        imag (SinglePhaseResult): The result calculated on the imaginary part of the integrand.
        abs_real (SinglePhaseResult): The result calculated on the absolute value of the real part of the integrand.
        abs_imag (SinglePhaseResult): The result calculated on the absolute value of the imaginary part of the integrand.
    """

    n_points: int = 0
    total_time: float = 0
    real: SinglePhaseResult = field(default_factory=SinglePhaseResult)
    imag: SinglePhaseResult = field(default_factory=SinglePhaseResult)
    abs_real: SinglePhaseResult = field(default_factory=SinglePhaseResult)
    abs_imag: SinglePhaseResult = field(default_factory=SinglePhaseResult)

    def combine_with(self: "Result", other: "Result") -> None:
        self.n_points += other.n_points
        self.total_time += other.total_time
        self.real.combine_with(other.real)
        self.imag.combine_with(other.imag)
        self.abs_real.combine_with(other.abs_real)
        self.abs_imag.combine_with(other.abs_imag)

    def combine_with_stratified(self: "Result", other: "Result") -> None:
        self.n_points += other.n_points
        self.total_time += other.total_time
        self.real.combine_with_stratified(other.real)
        self.imag.combine_with_stratified(other.imag)
        self.abs_real.combine_with_stratified(other.abs_real)
        self.abs_imag.combine_with_stratified(other.abs_imag)

    @classmethod
    def from_kwargs(cls, **kwargs) -> "Result":
        n = kwargs.get("n_points", 0)
        total_time = kwargs.get("total_time", 0)
        return cls(
            n_points=n,
            total_time=total_time,
            real=SinglePhaseResult(
                mean=kwargs.get("real_mean", 0),
                _n=n,
                _total_time=total_time,
                _m2=kwargs.get("real_error", 0) ** 2 * n * (n - 1) if n > 1 else 0,
            ),
            imag=SinglePhaseResult(
                mean=kwargs.get("imag_mean", 0),
                _n=n,
                _total_time=total_time,
                _m2=kwargs.get("imag_error", 0) ** 2 * n * (n - 1) if n > 1 else 0,
            ),
            abs_real=SinglePhaseResult(
                mean=kwargs.get("abs_real_mean", 0),
                _n=n,
                _total_time=total_time,
                _m2=kwargs.get("abs_real_error", 0) ** 2 * n * (n - 1) if n > 1 else 0,
            ),
            abs_imag=SinglePhaseResult(
                mean=kwargs.get("abs_imag_mean", 0),
                _n=n,
                _total_time=total_time,
                _m2=kwargs.get("abs_imag_error", 0) ** 2 * n * (n - 1) if n > 1 else 0,
            ),
        )

    @classmethod
    def from_values(
        cls, real_values: NDArray, imag_values: NDArray, total_time: float = 0
    ) -> "Result":
        n_points = real_values.size
        assert n_points == imag_values.size, (
            "Real and imaginary values must have the same number of points."
        )
        return cls(
            n_points=n_points,
            total_time=total_time,
            real=SinglePhaseResult.from_values(real_values, total_time),
            imag=SinglePhaseResult.from_values(imag_values, total_time),
            abs_real=SinglePhaseResult.from_values(np.abs(real_values), total_time),
            abs_imag=SinglePhaseResult.from_values(np.abs(imag_values), total_time),
        )

    @classmethod
    def cat(cls, results: List["Result"]) -> "Result":
        combined = cls()
        for result in results:
            combined.combine_with(result)
        return combined


@dataclass
class TrainingResult:
    """
    Holds the values of the training projection, including stable updates of the mean and error as new data points are added. Also provides methods
    for combining results from different batches of samples, either using standard combination rules or stratified sampling combination rules.
    Attributes:
        n_points (int): The total number of points sampled.
        total_time (float): The total time taken for the integration.
        result (SinglePhaseResult): The result calculated on the training projection
        abs_result (SinglePhaseResult): The result calculated on the absolute value of the training projection
    """
    n_points: int = 0
    total_time: float = 0
    result: SinglePhaseResult = field(default_factory=SinglePhaseResult)
    abs_result: SinglePhaseResult = field(default_factory=SinglePhaseResult)

    def combine_with(self: "TrainingResult", other: "TrainingResult") -> None:
        self.n_points += other.n_points
        self.total_time += other.total_time
        self.result.combine_with(other.result)
        self.abs_result.combine_with(other.abs_result)

    def add_values(
        self: "TrainingResult",
        values: NDArray,
        total_time: float = 0,
    ) -> None:
        n_points = values.size
        self.n_points += n_points
        self.total_time += total_time
        self.result.combine_with(SinglePhaseResult.from_values(values, total_time))
        self.abs_result.combine_with(SinglePhaseResult.from_values(np.abs(values), total_time))

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> "TrainingResult":
        return cls(n_points=data["n_points"], total_time=data["total_time"],
                   result=SinglePhaseResult(**data["result"]),
                   abs_result=SinglePhaseResult(**data["abs_result"]))


@dataclass
class StratifiedTrainingResult:
    """
    Holds the results of the stratified training, including the number of points, total time taken, and the results for the real and
    imaginary parts of the integral, as well as their absolute values. The results for each phase are stored in `SinglePhaseResult`
    objects, which allow for stable updates of the mean and error as new data points are added. The StratifiedTrainingResult class also provides methods
    for combining results from different batches of samples, either using standard combination rules or stratified sampling combination rules.
    Attributes:
        n_points (int): The total number of points sampled.
        total_time (float): The total time taken for the integration.
        result (TrainingResult): The result calculated on the real and imaginary parts of the integrand.
    """
    n_points: int = 0
    total_time: float = 0
    result: TrainingResult = field(default_factory=TrainingResult)
    strat_cardinalities: tuple[int, ...] = field(default_factory=tuple)
    _strat_dict: dict[tuple[int, ...], TrainingResult] = field(default_factory=dict)

    def __post_init__(self):
        if len(self._strat_dict) == 0 and len(self.strat_cardinalities) > 0:
            self._strat_dict = {
                tuple(strat): TrainingResult()
                for strat in itertools.product(*[range(card) for card in self.strat_cardinalities])
            }

    def combine_with(self: "StratifiedTrainingResult", other: "StratifiedTrainingResult") -> None:
        self.n_points += other.n_points
        self.total_time += other.total_time
        self.result.combine_with(other.result)
        for strat, res in other._strat_dict.items():
            if strat in self._strat_dict:
                self._strat_dict[strat].combine_with(res)
            else:
                self._strat_dict[strat] = TrainingResult.from_json_dict(res.to_json_dict())

    def add_values(
        self: "StratifiedTrainingResult",
        values: NDArray,
        strata: NDArray | None = None,
        total_time: float = 0,
    ) -> None:
        n_points = values.size
        self.n_points += n_points
        self.total_time += total_time
        self.result.add_values(values, total_time)
        if strata is None:
            return
        for strat in np.unique(strata, axis=0):
            mask = np.all(strata == strat, axis=1)
            if mask.sum() > 0:
                strat_values = values[mask]
                if tuple(strat) in self._strat_dict:
                    self._strat_dict[tuple(strat)].add_values(strat_values, total_time)
                else:
                    self._strat_dict[tuple(strat)] = TrainingResult()
                    self._strat_dict[tuple(strat)].add_values(strat_values, total_time)

    def iter_strata(self) -> Iterable[tuple[tuple[int, ...], TrainingResult]]:
        for strat, res in self._strat_dict.items():
            yield strat, res

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "n_points": self.n_points,
            "total_time": self.total_time,
            "result": self.result.to_json_dict(),
            "strat_cardinalities": self.strat_cardinalities,
            "strata_results": {
                ",".join(map(str, strat)): res.to_json_dict()
                for strat, res in self._strat_dict.items()
            },
        }

    @classmethod
    def from_json_dict(cls, json_dict: dict[str, Any]) -> "StratifiedTrainingResult":
        return cls(
            n_points=json_dict["n_points"],
            total_time=json_dict["total_time"],
            result=TrainingResult.from_json_dict(json_dict["result"]),
            strat_cardinalities=tuple(json_dict["strat_cardinalities"]),
            _strat_dict={tuple(map(int, strat.split(","))): TrainingResult.from_json_dict(res)
                         for strat, res in json_dict["strata_results"].items()},
        )
    

@dataclass
class RectangularTrainingStatus:
    sample_dim: int
    training_batch_size: int
    strat_cardinalities: tuple[int, ...] = field(default_factory=tuple)
    num_generated: int = 0
    num_ingested: int = 0
    total_trained_samples: int = 0
    produced_batches: int = 0
    produced_samples: int = 0
    step: int = 0
    last_loss: float | None = None
    loss_history: List[float | None] = field(default_factory=list)
    generated_samples: Tensor = None
    generated_probs: Tensor = None
    generated_strata: NDArray | None = None
    ingested_weights: Tensor = None
    result: StratifiedTrainingResult = None
    inference: bool = False
    _strat_dim: int = 0

    def __post_init__(self):
        self._strat_dim = len(self.strat_cardinalities)
        if self.result is None:
            self.result = StratifiedTrainingResult(strat_cardinalities=self.strat_cardinalities)
        if not self.inference:
            self.set_training()

    def to(self, device: torch.device, dtype: torch.dtype) -> None:
        if self.inference:
            return
        self.generated_samples = self.generated_samples.to(device, dtype=dtype)
        self.generated_probs = self.generated_probs.to(device, dtype=dtype)
        self.ingested_weights = self.ingested_weights.to(device, dtype=dtype)

    def add_generation_data(self, samples: Tensor, probs: Tensor, stratum: NDArray | None = None) -> None:
        if samples.shape != (len(probs), self.sample_dim):
            raise ValueError("generated samples and probabilities have incompatible shapes")
        n_samples = samples.shape[0]
        if self.num_generated + n_samples > self.training_batch_size:
            raise ValueError("generation exceeds the training window")
        # Compiled CUDA-graph outputs may be reused by the next invocation.
        # Own every retained tensor, including complete training windows.
        self.generated_probs[self.num_generated:self.num_generated + n_samples].copy_(probs)
        self.generated_samples[self.num_generated:self.num_generated + n_samples, :].copy_(samples)
        if stratum is not None and stratum.size > 0:
            if self.generated_strata is None:
                raise ValueError("No stratum data set on instantiation, but provided during training.")
            if stratum.shape != (n_samples, self._strat_dim):
                raise ValueError("generated_strata and stratum have incompatible shapes")
            self.generated_strata[self.num_generated:self.num_generated + n_samples] = stratum
        self.num_generated += n_samples
        self.produced_batches += 1

    def add_feedback_data(self, weights: NDArray, *, importance_weighted: bool = False) -> None:
        """Copy training targets for the oldest unconsumed generated samples.

        Targets are raw values including coordinate corrections. Importance-weighted
        values already include each sample's generated weight ``1/q``; the retained
        ``q`` removes it here, so the loss and statistics divide by ``q`` only once.
        Invalid feedback raises before any buffer, counter or statistic changes. The
        feedback completing a window is refused if any weighted value ``target/q``
        of that window is too large for the running statistics or the loss.
        """
        values = torch.as_tensor(weights, dtype=torch.float64, device=self.ingested_weights.device)
        if values.ndim != 1 or self.num_ingested + values.shape[0] > self.num_generated:
            raise ValueError("feedback exceeds the generated training samples")
        n_weights = values.shape[0]
        window = slice(self.num_ingested, self.num_ingested + n_weights)
        completes_window = n_weights > 0 and window.stop == self.num_generated == self.training_batch_size
        if importance_weighted:
            values = values * self.generated_probs[window].to(torch.float64)
        targets = values.to(self.ingested_weights.dtype)
        if not torch.isfinite(targets).all():
            raise ValueError("training feedback must be finite in the training precision")
        if completes_window:
            weighted = self._weighted_values(torch.cat((self.ingested_weights[:window.start], targets)))
        # Assign into the owned buffer; never retain caller-owned feedback memory.
        self.ingested_weights[window] = targets
        self.num_ingested += n_weights
        if completes_window:
            self.result.add_values(weighted, strata=self.generated_strata)

    def _weighted_values(self, targets: Tensor) -> NDArray:
        """A complete window's ``target/q`` in float64, refusing values its statistics cannot hold.

        Squares of float32 values overflow from about 1.8e19, so statistics always
        use float64. Their largest intermediate is (difference of means)^2 * n_run *
        n_window: the factor 2^-40 keeps it finite up to n_run * n_window = 2^77, so
        an accepted window cannot make later ones fail. The loss evaluates the same
        ratio, and its normalization the running mean, in the training precision.
        """
        probs = self.generated_probs.to(torch.float64).numpy(force=True)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            weighted = targets.to(torch.float64).numpy(force=True) / probs
        limit = min(torch.finfo(targets.dtype).max, 2. ** -40 * math.sqrt(torch.finfo(torch.float64).max))
        valid = np.abs(weighted) <= limit
        if not valid.all():
            index = int(np.argmin(valid))
            raise ValueError(f"training window sample {index} has weighted value {weighted[index]:.3g}; "
                             f"its statistics require finite values up to {limit:.3g}")
        return weighted

    def test_ready_for_training(self) -> bool:
        return self.num_generated == self.training_batch_size and self.num_ingested == self.training_batch_size

    def finish_step(self, loss: float | None) -> None:
        self.loss_history.append(loss)
        self.last_loss = loss
        self.step += 1
        self.num_generated = 0
        self.num_ingested = 0
        self.total_trained_samples += self.training_batch_size

    def set_inference(self) -> None:
        self.generated_probs = None
        self.generated_samples = None
        self.generated_strata = None
        self.ingested_weights = None
        self.inference = True

    def set_training(self) -> None:
        # Snapshots serialize complete buffers as strict JSON, including rows that
        # are not filled yet; uninitialized memory can hold NaN.
        if self.generated_probs is None:
            self.generated_probs = torch.zeros(
                (self.training_batch_size,), dtype=torch.float64
            )
        if self.generated_samples is None:
            self.generated_samples = torch.zeros(
                (self.training_batch_size, self.sample_dim), dtype=torch.float64
            )
        if self.ingested_weights is None:
            self.ingested_weights = torch.zeros(
                (self.training_batch_size,), dtype=torch.float64
            )
        if self.generated_strata is None and self._strat_dim > 0:
            self.generated_strata = np.zeros(
                (self.training_batch_size, self._strat_dim), dtype=np.uint64
            )
        self.inference = False

    def iter_strata(self, q_test: torch.Tensor) -> Iterable[tuple[tuple[int, ...], TrainingResult, Tensor, Tensor, Tensor]]:
        if self.generated_strata is None:
            raise ValueError("No stratum data set on instantiation, but requested during training.")
        for strat, res in self.result._strat_dict.items():
            mask = torch.as_tensor(np.all(self.generated_strata == strat, axis=1),
                                   dtype=torch.bool, device=q_test.device)
            f_true = torch.masked_select(self.ingested_weights, mask)
            q_sample = torch.masked_select(self.generated_probs, mask)
            _q_test = torch.masked_select(q_test, mask)
            yield strat, res, f_true, q_sample, _q_test

    def to_json_dict(self) -> dict[str, Any]:
        json_dict = asdict(self)
        json_dict.update(
            result=self.result.to_json_dict() if self.result is not None else None,
        )
        for k in list(json_dict.keys()):
            v = json_dict[k]
            if isinstance(v, Tensor):
                json_dict[k] = v.tolist()
            if isinstance(v, np.ndarray):
                json_dict[k] = v.tolist()
            if v is None:
                json_dict.pop(k)
        return json_dict

    @classmethod
    def from_json_dict(cls, json_dict: dict[str, Any]) -> "RectangularTrainingStatus":
        return cls(
            sample_dim=json_dict["sample_dim"],
            training_batch_size=json_dict["training_batch_size"],
            strat_cardinalities=tuple(json_dict["strat_cardinalities"]),
            num_generated=json_dict.get("num_generated", 0),
            num_ingested=json_dict.get("num_ingested", 0),
            total_trained_samples=json_dict.get("total_trained_samples", 0),
            produced_batches=json_dict.get("produced_batches", 0),
            produced_samples=json_dict.get("produced_samples", 0),
            step=json_dict.get("step", 0),
            last_loss=json_dict.get("last_loss"),
            loss_history=json_dict.get("loss_history", []),
            generated_samples=torch.as_tensor(json_dict["generated_samples"], dtype=torch.float64) if json_dict.get("generated_samples") is not None else None,
            generated_probs=torch.as_tensor(json_dict["generated_probs"], dtype=torch.float64) if json_dict.get("generated_probs") is not None else None,
            generated_strata=np.array(json_dict["generated_strata"], dtype=np.uint64) if json_dict.get("generated_strata") is not None else None,
            ingested_weights=torch.as_tensor(json_dict["ingested_weights"], dtype=torch.float64) if json_dict.get("ingested_weights") is not None else None,
            result=StratifiedTrainingResult.from_json_dict(json_dict["result"]) if json_dict.get("result") is not None else None,
            inference=json_dict.get("inference", False),
        )


class BuildFromKind:
    KIND: ClassVar[str] = "BuildFromKindBase"
    DEFAULT_KIND: ClassVar[str] = "BuildFromKindBase"

    def __init__(self, **kwargs: Any) -> None:
        raise NotImplementedError(
            "Subclasses must implement __init__ with specific arguments"
        )

    @classmethod
    def all_subclasses(cls) -> Iterator[type[Self]]:
        for subclass in cls.__subclasses__():
            yield subclass
            yield from subclass.all_subclasses()

    @classmethod
    def kind_registry(cls) -> dict[str, type[Self]]:
        registry: dict[str, type[Self]] = {cls.KIND: cls} if "KIND" in cls.__dict__ else {}

        for subclass in cls.all_subclasses():
            # Only register subclasses that explicitly define a KIND class attribute.
            if "KIND" not in subclass.__dict__:
                continue
            kind = subclass.KIND
            previous = registry.get(kind)

            if previous is subclass:
                # A diamond inheritance hierarchy can reach a class twice.
                continue

            if previous is not None:
                raise ValueError(
                    f"Duplicate KIND {kind!r}: "
                    f"{previous.__qualname__} and {subclass.__qualname__}"
                )

            registry[kind] = subclass

        return registry

    @classmethod
    def subclass_for_kind(cls, kind: str) -> type[Self]:
        try:
            return cls.kind_registry()[kind]
        except KeyError:
            raise ValueError(f"Unknown kind: {kind!r}") from None

    @classmethod
    def from_kind(cls, kind: str | None = None, **kwargs: Any) -> Self:
        if kind is None:
            kind = cls.DEFAULT_KIND
        if not isinstance(kind, str):
            raise ValueError("kind must be a string")

        return cls.subclass_for_kind(kind)(**kwargs)

    @classmethod
    def from_kwargs(cls, **kwargs: Any) -> Self:
        kind = kwargs.pop("kind", None)
        return cls.from_kind(kind, **kwargs)

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> Self:
        return cls.from_kwargs(**config)


@dataclass
class Config:
    """
    A base class for configuration objects.
    """

    @classmethod
    def from_kwargs(cls, **kwargs) -> Self:
        """
        Build a configuration object from keyword arguments. To be overwritten is special logic must be applied.
        """
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """
        Return a dictionary representation of this configuration. 
        """
        return asdict(self)
