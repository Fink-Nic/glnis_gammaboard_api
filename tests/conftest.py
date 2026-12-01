"""Small, deterministic fixtures for the current sampler architecture."""
import os

import pytest
import torch


@pytest.fixture(autouse=True)
def torch_runtime(request):
    threads = torch.get_num_threads()
    dtype = torch.get_default_dtype()
    device = torch.get_default_device()
    rng = torch.get_rng_state()
    torch.set_num_threads(1)
    torch.set_default_device("cpu")
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    yield
    # Compiled variants belong to one test; unrelated model shapes must not
    # exhaust Dynamo's process-wide per-code-object cache in later tests.
    if request.node.get_closest_marker("compile"):
        torch.compiler.reset()
    torch.set_rng_state(rng)
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)


@pytest.fixture
def gammaloop_backend():
    """Only an absent optional backend may skip; installed backend errors fail."""
    from glnis._optional import MissingGammaLoopDependency, gammaloop_native

    try:
        return gammaloop_native()
    except MissingGammaLoopDependency as error:
        if os.environ.get("GLNIS_REQUIRE_GAMMALOOP") == "1":
            raise
        pytest.skip(str(error))


@pytest.fixture
def sampler_settings():
    return {
        "module": {
            "kind": "mixed flow",
            "flow": {"kind": "coupling", "spline": {"kind": "rqs", "bins": 4},
                     "subnet": {"kind": "mlp", "layers": 2, "units": 8}},
            "discrete": {"kind": "transformer", "embedding_dim": 8, "feedforward_dim": 8,
                         "heads": 2, "layers": 1,
                         "subnet": {"kind": "mlp", "layers": 2, "units": 8}},
        },
        "orchestrator": {"kind": "rectangular", "training_steps": 2, "training_batch_size": 8,
                         "max_batch_size": 4, "use_gpu": False,
                         "loss": {"kind": "kl_divergence"},
                         "scheduler": {"kind": "cosineannealing"}},
    }


@pytest.fixture
def graph_settings():
    return dict(edge_masses=[0.0, 0.0], edge_momentum_shifts=[[0., 0., 0.], [0., 0., 0.]],
                graph_signature=[[1], [1]], lmb_edges=[[0], [1]], generation_lmb_edges=[0], e_cm=1.)
