"""Fresh stages draw new random input instead of repeating their source's draws.

Draws are located by word offset in the MT19937 stream that PyTorch's CPU
generator produces after ``manual_seed``, so overlap is measured on the random
input itself rather than on adapted sample points.
"""
from copy import deepcopy
from functools import cache
import json

import numpy as np
import pytest
import torch

from gammaboard_process import Feedback, GenerationStatus, RectangularDomain
from gammaboard_sampler import GammaBoardProcessSampler
from glnis.core.nn import orchestrator as orchestrator_module
from glnis.core.nn.orchestrator import RectangularOrchestrator

DOMAIN = RectangularDomain((2,), 3)
WORDS = 1 << 17


@cache
def stream(seed: int) -> np.ndarray:
    """32-bit outputs following ``torch.manual_seed(seed)``, which uses only the low 32 bits."""
    return np.random.RandomState(seed & 0xFFFF_FFFF).randint(0, 1 << 32, size=WORDS, dtype=np.uint64)


def pairs(words: np.ndarray) -> np.ndarray:
    return (words[:-1] << np.uint64(32)) | words[1:]


def position(seed: int, state: torch.Tensor) -> int | None:
    """Offset in ``stream(seed)`` of the next draw from a CPU generator state."""
    generator = torch.Generator()
    generator.set_state(state)
    first = torch.rand(3, dtype=torch.float64, generator=generator).numpy()
    doubles = (pairs(stream(seed)) & np.uint64((1 << 53) - 1)).astype(np.float64) * 2.0**-53
    hits = [int(i) for i in np.flatnonzero(doubles[:-4] == first[0])
            if doubles[i + 2] == first[1] and doubles[i + 4] == first[2]]
    assert len(hits) <= 1
    return hits[0] if hits else None


def consumed(seed: int, before: torch.Tensor, after: torch.Tensor) -> np.ndarray:
    """Random words consumed between two recorded generator states."""
    start, end = position(seed, before), position(seed, after)
    assert start is not None and end is not None and start < end < WORDS - 8
    return stream(seed)[start:end]


def wire(value):
    return json.loads(json.dumps(value))


def train(tmp_path, settings, seed, name="train"):
    """Train to completion and return its arguments, terminal checkpoint, and drawn words."""
    args = deepcopy(settings)
    args["orchestrator"]["seed"] = seed
    args["save_path"] = str(tmp_path / f"{name}.pt")
    sampler = GammaBoardProcessSampler(domain=DOMAIN, **args)
    before = torch.get_rng_state()
    run_training(sampler)
    after = torch.get_rng_state()
    checkpoint = wire(sampler.snapshot())
    sampler.checkpoint_committed(snapshot=checkpoint)
    return args, checkpoint, before, after


def run_training(sampler):
    while not isinstance(batch := sampler.generate(8), GenerationStatus):
        sampler.feedback(Feedback(batch.weights * (1 + batch.xs_continuous.sum(axis=1))))
    assert sampler.generate(1) is GenerationStatus.FINISHED


def stage(tmp_path, source, source_args, name, **orchestrator):
    init_args = {"save_path": str(tmp_path / f"{name}.pt"), "orchestrator": {"training_steps": 0, **orchestrator}}
    result = GammaBoardProcessSampler.from_stage(source_state=source, source_args=source_args,
                                                 init_args=init_args, domain=DOMAIN)
    return result, init_args


def draws(sampler, count=16):
    before = torch.get_rng_state()
    batch = sampler.generate(count)
    return before, torch.get_rng_state(), batch


def disjoint(first: np.ndarray, second: np.ndarray) -> bool:
    return np.intersect1d(pairs(first), pairs(second)).size == 0


@pytest.mark.parametrize("seed", [0, 42, (1 << 32) + 7])
def test_inherited_seed_derives_a_separate_reproducible_stream(tmp_path, sampler_settings, seed):
    train_args, checkpoint, *training_states = train(tmp_path, sampler_settings, seed)
    training = consumed(seed, *training_states)
    child = RectangularOrchestrator._stage_seed(seed)
    assert child == int(np.random.SeedSequence(seed).spawn(1)[0].generate_state(1)[0])
    assert child < 1 << 32 and child != seed & 0xFFFF_FFFF

    # source_args repeat the source seed; they do not choose the stage's seed.
    inference, init_args = stage(tmp_path, checkpoint, train_args, "inference")
    assert inference.orchestrator.cfg.seed == inference.cfg.orchestrator["seed"] == child
    before, after, expected = draws(inference)
    assert position(seed, before) is None
    assert disjoint(training, consumed(child, before, after))

    # Neither the process state, the destination, nor a seed in source_args changes the draws.
    torch.manual_seed(12345)
    repeated, _ = stage(tmp_path, checkpoint, {"orchestrator": {"seed": 99}}, "other")
    repeated_before, _, actual = draws(repeated)
    assert torch.equal(repeated_before, before)
    for name in ("xs_discrete", "xs_continuous", "weights"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))

    # A stage's own seed, not the source seed in source_args, is what restore requires.
    saved = wire(inference.snapshot())
    restored = GammaBoardProcessSampler.from_snapshot(snapshot=saved, domain=DOMAIN, init_args=init_args)
    assert restored.orchestrator.cfg.seed == child
    with pytest.raises(ValueError, match="cannot override seed"):
        GammaBoardProcessSampler.from_snapshot(snapshot=saved, domain=DOMAIN,
                                               init_args={"orchestrator": {"seed": seed}})


def test_explicit_seeds_take_precedence_and_siblings_share_inherited_seeds(tmp_path, sampler_settings):
    train_args, checkpoint, *training_states = train(tmp_path, sampler_settings, 0)
    training = consumed(0, *training_states)

    # An intentionally repeated seed restarts the source's stream ahead of its training input.
    repeated, _ = stage(tmp_path, checkpoint, train_args, "repeated", seed=0)
    assert repeated.orchestrator.cfg.seed == 0
    before, _, _ = draws(repeated)
    assert position(0, before) <= position(0, training_states[0])

    # Distinct explicit seeds give siblings separate input.
    explicit = []
    for seed in (7, 8):
        sibling, _ = stage(tmp_path, checkpoint, train_args, f"explicit-{seed}", seed=seed)
        assert sibling.orchestrator.cfg.seed == seed
        before, after, _ = draws(sibling)
        assert position(0, before) is None
        explicit.append(consumed(seed, before, after))
    assert disjoint(*explicit) and disjoint(training, explicit[0]) and disjoint(training, explicit[1])

    # Siblings that inherit the seed share one derived stream; only their source differs from it.
    child = RectangularOrchestrator._stage_seed(0)
    inherited = []
    for name in ("first", "second"):
        sibling, _ = stage(tmp_path, checkpoint, train_args, name)
        before, after, _ = draws(sibling)
        inherited.append(consumed(child, before, after))
    np.testing.assert_array_equal(*inherited)
    assert disjoint(training, inherited[0])


def test_unseeded_stage_continues_the_recorded_source_stream(tmp_path, sampler_settings):
    # A new worker process may start from the same generator state as the
    # source's: the stage must continue the checkpoint, not that state.
    torch.manual_seed(1234)
    process_start = torch.get_rng_state()
    train_args, checkpoint, *training_states = train(tmp_path, sampler_settings, None)
    training_end = position(1234, training_states[1])
    training = consumed(1234, *training_states)
    # A CPU stage leaves a recorded CUDA state alone after device migration.
    checkpoint["orchestrator_snapshot"]["torch_gpu_rng_state"] = list(range(16))

    torch.set_rng_state(process_start)
    inference, init_args = stage(tmp_path, checkpoint, train_args, "inference")
    assert inference.orchestrator.cfg.seed is None
    before, after, expected = draws(inference)
    assert position(1234, before) >= training_end
    first = consumed(1234, before, after)
    assert disjoint(training, first)

    # Its own frozen successor continues after the stage's checkpoint in turn.
    saved = wire(inference.snapshot())
    torch.set_rng_state(process_start)
    restored = GammaBoardProcessSampler.from_snapshot(snapshot=saved, domain=DOMAIN, init_args=init_args)
    assert torch.equal(torch.get_rng_state(), torch.tensor(saved["orchestrator_snapshot"]["torch_cpu_rng_state"],
                                                           dtype=torch.uint8))
    torch.set_rng_state(process_start)
    successor, _ = stage(tmp_path, saved, init_args, "successor")
    successor_before, successor_after, _ = draws(successor)
    assert position(1234, successor_before) >= position(1234, after)
    assert disjoint(training, consumed(1234, successor_before, successor_after))

    # Repeating the handoff repeats its draws, whatever the process state.
    torch.manual_seed(99)
    repeated, _ = stage(tmp_path, checkpoint, train_args, "repeated")
    _, _, actual = draws(repeated)
    np.testing.assert_array_equal(actual.xs_continuous, expected.xs_continuous)


def test_explicit_null_seed_continues_a_seeded_source(tmp_path, sampler_settings):
    train_args, checkpoint, *training_states = train(tmp_path, sampler_settings, 5)
    torch.manual_seed(5)
    inference, _ = stage(tmp_path, checkpoint, train_args, "inference", seed=None)
    assert inference.orchestrator.cfg.seed is None
    before, after, _ = draws(inference)
    assert position(5, before) >= position(5, training_states[1])
    assert disjoint(consumed(5, *training_states), consumed(5, before, after))


def test_repeated_fresh_training_then_frozen_inference(tmp_path, sampler_settings, monkeypatch):
    train_args, checkpoint, *states = train(tmp_path, sampler_settings, 0)
    inputs = [consumed(0, *states)]

    first_seed = RectangularOrchestrator._stage_seed(0)
    retrain_args = {"save_path": str(tmp_path / "retrain.pt"), "orchestrator": {"training_steps": 2}}
    retrain = GammaBoardProcessSampler.from_stage(source_state=checkpoint, source_args=train_args,
                                                  init_args=retrain_args, domain=DOMAIN)
    assert retrain.orchestrator.cfg.seed == first_seed
    before = torch.get_rng_state()
    run_training(retrain)
    inputs.append(consumed(first_seed, before, torch.get_rng_state()))
    retrained = wire(retrain.snapshot())
    retrain.checkpoint_committed(snapshot=retrained)

    second_seed = RectangularOrchestrator._stage_seed(first_seed)
    frozen, init_args = stage(tmp_path, retrained, retrain_args, "frozen")
    assert frozen.orchestrator.cfg.seed == second_seed
    assert len({0, first_seed, second_seed}) == 3
    assert frozen.training_status.inference
    for name, tensor in retrain.orchestrator.module.state_dict().items():
        assert torch.equal(frozen.orchestrator.module.state_dict()[name], tensor), name
    frozen.generate(8)
    saved = wire(frozen.snapshot())
    frozen.checkpoint_committed(snapshot=saved)
    before, after, expected = draws(frozen)
    inputs.append(consumed(second_seed, before, after))
    assert all(disjoint(inputs[i], inputs[j]) for i in range(3) for j in range(i + 1, 3))

    # Exact restore replays the checkpoint's recorded generator without reseeding.
    torch.manual_seed(0)
    monkeypatch.setattr(torch, "manual_seed", lambda seed: pytest.fail("exact restore reseeded"))
    restored = GammaBoardProcessSampler.from_snapshot(snapshot=saved, domain=DOMAIN, init_args=init_args)
    assert torch.equal(torch.get_rng_state(), before)
    actual = restored.generate(16)
    for name in ("xs_discrete", "xs_continuous", "weights"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize("seed", [-1, True, 1.5, "7"])
def test_invalid_stage_seed_overrides_are_rejected(tmp_path, sampler_settings, seed):
    train_args, checkpoint, *_ = train(tmp_path, sampler_settings, 0)
    with pytest.raises(ValueError, match="seed"):
        stage(tmp_path, checkpoint, train_args, "invalid", seed=seed)


def test_stage_seed_is_never_the_cpu_alias_of_its_source(monkeypatch):
    for seed in [*range(256), (1 << 32) + 3, (1 << 63) + 11]:
        child = RectangularOrchestrator._stage_seed(seed)
        assert child < 1 << 32 and child != seed & 0xFFFF_FFFF

    class Alias:
        def __init__(self, seed):
            self.seed = seed

        def spawn(self, count):
            return [self] * count

        def generate_state(self, count):
            return np.full(count, self.seed & 0xFFFF_FFFF, dtype=np.uint32)

    monkeypatch.setattr(orchestrator_module.np.random, "SeedSequence", Alias)
    assert RectangularOrchestrator._stage_seed((1 << 32) + 6) == 7
