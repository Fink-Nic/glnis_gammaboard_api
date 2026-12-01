# type: ignore
from gammaboard_sampler import GammaBoardSampler
from gammaboard_process import GenerationStatus, RectangularDomain, Feedback, SampleBatch
import numpy as np
import json
from numpy.typing import NDArray
from pathlib import Path

sigma = np.array([0.2, 1.0, 5.0])

training_steps = 50
training_batch_size = 1000
module_config = dict(
    kind="mixed flow",
    flow=dict(
        permutations="log",
        spline=dict(
            kind="rqs",
            min_bin_width=1e-3,
            min_bin_height=1e-3,
            min_bin_derivative=1e-3,
            bins=10,
        ),
        subnet=dict(
            kind="mlp",
            layers=3,
            units=32,
        ),
    ),
    discrete=dict(
        kind="transformer",
        embedding_dim=64,
        feedforward_dim=64,
        heads=4,
        layers=1,
        subnet=dict(
            kind="mlp",
            layers=3,
            units=64,
        )
    )
)

mapping_kwargs = {"layer_cfgs": [{"kind": "ose"}]}
graph_properties = dict(
    edge_masses=[0.0, 0.0],
    edge_momentum_shifts=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    graph_signature=[[1], [1]],
    e_cm=1.0,
    lmb_edges=[[0], [1]],
    generation_lmb_edges=[0],
)


def gaussian_eval(discrete: NDArray, continuous: NDArray) -> Feedback:
    # Multi Gaussian, normalized to integrate to 1 over the whole space
    norm_factor = np.sum((2*np.pi * sigma ** 2)**(continuous.shape[1]/2))
    sig = sigma[discrete[:, 0]]

    return Feedback(np.exp(-(continuous**2).sum(axis=1) / sig**2 / 2) / norm_factor)


def train(sampler: GammaBoardSampler) -> None:
    while True:
        samples = sampler.generate(1000000)
        if isinstance(samples, GenerationStatus):
            if samples == GenerationStatus.FINISHED:
                break
            else:
                continue
        res = gaussian_eval(samples.xs_discrete, samples.xs_continuous)
        sampler.feedback(res)

def generate(sampler: GammaBoardSampler, max_samples: int) -> SampleBatch:
    while True:
        samples = sampler.generate(max_samples)
        if isinstance(samples, GenerationStatus):
            if samples == GenerationStatus.FINISHED:
                sampler.snapshot()
            else:
                continue
        else:
            return samples


if __name__ == "__main__":
    # Testing exposed functionality
    ddim = (len(sigma), )
    cdim = 3
    domain = RectangularDomain(discrete_cardinalities=ddim, continuous_dims=cdim)
    from_prepared = True and Path("prepared_state.pkl").exists()
    if from_prepared:
        save_path = Path("prepared_state.pkl")
    else:
        save_path = Path("saved_state.pkl")
    init_args = dict(
        save_path=str(save_path),
        module=module_config,
        orchestrator=dict(
            training_steps=training_steps,
            training_batch_size=training_batch_size,
            loss={"kind": "kl_divergence", "threshold": 30.0, "normalize_across_training_steps": True}
        ),
        mapping=mapping_kwargs,
        graph_properties=graph_properties,
    )
    init_args.pop("kind", None)
    sampler = GammaBoardSampler(domain=domain, **init_args)
    snapshot = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=snapshot)
    snapshot_path = Path("snapshot.json")
    json.dump(snapshot, snapshot_path.open("w"))

    n_runs = 2
    for run in range(n_runs):
        with snapshot_path.open("rb") as f:
            snapshot = json.load(f)
        print("Testing import of state...")
        if from_prepared:
            snapshot["save_path"] = "prepared_state.pkl"
        sampler = GammaBoardSampler.from_snapshot(
            snapshot=snapshot,
            domain=domain,
            init_args=init_args,
        )
        print(f"============== STARTING RUN {run+1} ==============")
        print("Getting initial samples...")
        samples = generate(sampler, 10000)
        feedback = gaussian_eval(samples.xs_discrete, samples.xs_continuous)
        res = feedback.values * samples.weights
        mean, std = res.mean(), res.std()
        print(f"Result before training: {mean} +- {std / np.sqrt(1000)}, RSD={std/mean}     TARGET: 1.0")
        sampler.feedback(feedback)
        print("Starting training...")
        train(sampler=sampler)
        
        if run == n_runs - 1:
            snapshot = sampler.snapshot()
            sampler.checkpoint_committed(snapshot=snapshot)
            json.dump(snapshot, snapshot_path.open("w"))

        samples = generate(sampler, 10000)
        res = gaussian_eval(samples.xs_discrete, samples.xs_continuous).values * samples.weights
        mean, std = res.mean(), res.std()
        print(f"Result after training: {mean} +- {std / np.sqrt(1000)}, RSD={std/mean}     TARGET: 1.0")

    print(f"============== Testing inference Snapshot ==============")
    with snapshot_path.open("rb") as f:
        snapshot = json.load(f)
    print("Testing import of state...")
    if from_prepared:
        snapshot["save_path"] = "prepared_state.pkl"
    sampler = GammaBoardSampler.from_snapshot(
        snapshot=snapshot,
        domain=domain,
        init_args=init_args,
    )
    samples = generate(sampler, 10000)
    res = gaussian_eval(samples.xs_discrete, samples.xs_continuous).values * samples.weights
    mean, std = res.mean(), res.std()
    print(f"Result after training: {mean} +- {std / np.sqrt(1000)}, RSD={std/mean}     TARGET: 1.0")

    if save_path.exists():
        save_path.unlink()  # Clean up the saved state file
        print("Saved state file removed.")
    else:
        print("Warning: Saved state file not found for cleanup.")

    if snapshot_path.exists():
        snapshot_path.unlink()  # Clean up the saved snapshot file
        print("Saved snapshot file removed.")
    else:
        print("Warning: Saved snapshot file not found for cleanup.")
