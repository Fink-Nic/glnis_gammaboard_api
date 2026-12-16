"""Each stage publishes and reuses one mutable proposal artifact.

These reader/protocol checks prepare real proposal binaries directly so they can
exercise checkpoint recovery independently of training-status serialization.
"""

from copy import deepcopy
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gammaboard_process import Feedback, GenerationStatus, RectangularDomain
from gammaboard_sampler import GammaBoardProcessSampler, GammaBoardSampler
from glnis.core.nn.orchestrator import (
    Orchestrator,
    OrchestratorSnapshot,
    RectangularOrchestrator,
    RectangularOrchestratorSnapshotData,
)


def prepared_checkpoint(tmp_path, *, shift=.25, suffix="prepared"):
    domain = RectangularDomain((), 1)
    sampler = RectangularOrchestrator(
        domain=domain, seed=42, training_steps=0, use_gpu=False,
        save_path=str(tmp_path / "current.pt"),
        module_kwargs={"flow": {"subnet": {"layers": 2, "units": 8}, "spline": {"bins": 4}}},
    )
    with torch.no_grad():
        next(sampler.module.parameters()).add_(shift)
    snapshot = OrchestratorSnapshot(
        kind=sampler.KIND, cfg_kwargs=sampler.cfg.to_dict(),
        destination=sampler.cfg.save_path, temporary=str(tmp_path / f"{suffix}.pt"),
    )
    torch.save(RectangularOrchestratorSnapshotData(
        module_snapshot=sampler.module.snapshot(), optimizer_state=None,
    ), snapshot.temporary)
    return sampler, snapshot, deepcopy(sampler.module.state_dict())


@pytest.mark.parametrize("existing_destination", [False, True])
def test_acknowledgement_publishes_the_prepared_proposal(tmp_path, existing_destination):
    sampler, snapshot, expected = prepared_checkpoint(tmp_path)
    if existing_destination:
        old_sampler, old_snapshot, _ = prepared_checkpoint(tmp_path, shift=-.5, suffix="old")
        old_sampler.checkpoint_committed(snapshot=old_snapshot.to_dict())
    sampler.checkpoint_committed(snapshot=snapshot.to_dict())
    restored = Orchestrator.from_snapshot(snapshot=snapshot.to_dict(), domain=sampler.domain)
    for name, tensor in expected.items():
        torch.testing.assert_close(restored.module.state_dict()[name], tensor, rtol=0, atol=0)
    assert list(tmp_path.glob("*.pt")) == [tmp_path / "current.pt"]


def test_duplicate_acknowledgement_is_idempotent(tmp_path):
    sampler, snapshot, expected = prepared_checkpoint(tmp_path)
    for _ in range(2):
        sampler.checkpoint_committed(snapshot=snapshot.to_dict())
    restored = Orchestrator.from_snapshot(snapshot=snapshot.to_dict(), domain=sampler.domain)
    for name, tensor in expected.items():
        torch.testing.assert_close(restored.module.state_dict()[name], tensor, rtol=0, atol=0)


def test_repeated_checkpoints_replace_one_destination(tmp_path):
    sampler, snapshot, _ = prepared_checkpoint(tmp_path)
    sampler.checkpoint_committed(snapshot=snapshot.to_dict())
    later, later_snapshot, expected = prepared_checkpoint(tmp_path, shift=-.5, suffix="later")
    later.checkpoint_committed(snapshot=later_snapshot.to_dict())
    restored = Orchestrator.from_snapshot(snapshot=later_snapshot.to_dict(), domain=sampler.domain)
    for name, tensor in expected.items():
        torch.testing.assert_close(restored.module.state_dict()[name], tensor, rtol=0, atol=0)
    assert list(tmp_path.glob("*.pt")) == [tmp_path / "current.pt"]


@pytest.mark.parametrize("output", [None, "new-stage.pt"])
def test_fresh_stage_preserves_proposal_with_or_without_output(tmp_path, output):
    sampler, snapshot, expected = prepared_checkpoint(tmp_path)
    sampler.checkpoint_committed(snapshot=snapshot.to_dict())
    destination = None if output is None else str(tmp_path / output)
    stage = Orchestrator.from_stage(snapshot=snapshot.to_dict(), domain=sampler.domain,
                                   save_path=destination)
    assert stage.cfg.save_path == destination
    assert stage.training_status.step == 0
    for name, tensor in expected.items():
        torch.testing.assert_close(stage.module.state_dict()[name], tensor, rtol=0, atol=0)


def test_unpublished_initial_checkpoint_can_reinitialize_from_configuration(tmp_path):
    sampler, snapshot, _ = prepared_checkpoint(tmp_path)
    (tmp_path / "prepared.pt").unlink()
    restored = Orchestrator.from_snapshot(snapshot=snapshot.to_dict(), domain=sampler.domain)
    fresh = RectangularOrchestrator(domain=sampler.domain, **snapshot.cfg_kwargs)
    for name, tensor in fresh.module.state_dict().items():
        torch.testing.assert_close(restored.module.state_dict()[name], tensor, rtol=0, atol=0)


@pytest.mark.parametrize("preexisting", [False, True])
def test_fresh_inference_saves_once_and_reuses_its_artifact(tmp_path, monkeypatch, preexisting):
    destination = tmp_path / "inference.pt"
    if preexisting:
        destination.write_bytes(b"previous proposal")
    sampler = RectangularOrchestrator(domain=RectangularDomain((), 1), use_gpu=False,
                                      training_steps=0, save_path=str(destination))
    expected = deepcopy(sampler.module.state_dict())
    saves = []
    save = torch.save
    monkeypatch.setattr(torch, "save", lambda *args, **kwargs: (saves.append(True), save(*args, **kwargs))[-1])
    for _ in range(3):
        snapshot = sampler.snapshot()
        sampler.checkpoint_committed(snapshot=snapshot.to_dict())
    # One module serialization plus one enclosing checkpoint serialization.
    assert len(saves) == 2
    assert sorted(path.name for path in tmp_path.iterdir()) == ["inference.pt"]
    restored = Orchestrator.from_snapshot(snapshot=snapshot.to_dict(), domain=sampler.domain)
    for name, tensor in expected.items():
        torch.testing.assert_close(restored.module.state_dict()[name], tensor, rtol=0, atol=0)


def test_repeated_inference_snapshots_share_one_prepared_file(tmp_path):
    sampler = RectangularOrchestrator(domain=RectangularDomain((), 1), use_gpu=False,
                                      training_steps=0, save_path=str(tmp_path / "inference.pt"))
    first, second = sampler.snapshot(), sampler.snapshot()
    assert first.temporary is not None and second.temporary == first.temporary
    assert len(list(tmp_path.glob("*.tmp"))) == 1
    sampler.checkpoint_committed(snapshot=second.to_dict())
    sampler.checkpoint_committed(snapshot=first.to_dict())
    assert sorted(path.name for path in tmp_path.iterdir()) == ["inference.pt"]


def test_inference_stage_writes_its_own_proposal_without_changing_source(tmp_path):
    source, snapshot, expected = prepared_checkpoint(tmp_path)
    source.checkpoint_committed(snapshot=snapshot.to_dict())
    original = (tmp_path / "current.pt").read_bytes()
    stage = Orchestrator.from_stage(snapshot=snapshot.to_dict(), domain=source.domain,
                                   save_path=str(tmp_path / "stage.pt"))
    stage_snapshot = stage.snapshot()
    stage.checkpoint_committed(snapshot=stage_snapshot.to_dict())
    restored = Orchestrator.from_snapshot(snapshot=stage_snapshot.to_dict(), domain=source.domain)
    for name, tensor in expected.items():
        torch.testing.assert_close(restored.module.state_dict()[name], tensor, rtol=0, atol=0)
    assert (tmp_path / "current.pt").read_bytes() == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["current.pt", "stage.pt"]


def test_restored_inference_materializes_a_changed_destination(tmp_path):
    source, snapshot, expected = prepared_checkpoint(tmp_path)
    source.checkpoint_committed(snapshot=snapshot.to_dict())
    restored = Orchestrator.from_snapshot(snapshot=snapshot.to_dict(), domain=source.domain,
                                         save_path=str(tmp_path / "relocated.pt"))
    relocated = restored.snapshot()
    restored.checkpoint_committed(snapshot=relocated.to_dict())
    loaded = Orchestrator.from_snapshot(snapshot=relocated.to_dict(), domain=source.domain)
    for name, tensor in expected.items():
        torch.testing.assert_close(loaded.module.state_dict()[name], tensor, rtol=0, atol=0)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("failure", ["module", "binary"])
def test_failed_final_save_can_be_retried_before_inference(tmp_path, monkeypatch, failure):
    destination = tmp_path / "sampler.pt"
    # The raw adapter's final snapshot hands completed training to inference.
    sampler = GammaBoardSampler(domain=RectangularDomain((), 1), save_path=str(destination), orchestrator={
        "use_gpu": False, "seed": 42, "training_steps": 1, "training_batch_size": 4})
    sampler.checkpoint_committed(snapshot=sampler.snapshot())
    original = destination.read_bytes()
    batch = sampler.generate(4)
    sampler.feedback(Feedback(1 + batch.xs_continuous[:, 0]))
    assert not sampler.training_status.inference
    rng = torch.get_rng_state().clone()
    save = torch.save
    with monkeypatch.context() as patch:
        def fail_save(data, stream, *args, **kwargs):
            if failure == "module" or isinstance(data, RectangularOrchestratorSnapshotData):
                stream.write(b"partial write")
                raise OSError("disk full")
            return save(data, stream, *args, **kwargs)
        patch.setattr(torch, "save", fail_save)
        with pytest.raises(OSError, match="disk full"):
            sampler.snapshot()
    assert not sampler.training_status.inference
    assert sampler.training_status.generated_samples is not None
    assert destination.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
    snapshot = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=snapshot)
    assert sampler.training_status.inference
    assert sampler.training_status.generated_samples is None
    assert snapshot["orchestrator_snapshot"]["training_status"]["inference"]
    assert destination.read_bytes() != original
    assert sampler.snapshot()["orchestrator_snapshot"]["temporary"] is None
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)


@pytest.mark.parametrize("alias", [False, True])
def test_fresh_stage_rejects_the_source_output_path(tmp_path, alias):
    sampler, snapshot, _ = prepared_checkpoint(tmp_path)
    sampler.checkpoint_committed(snapshot=snapshot.to_dict())
    destination = tmp_path / "current.pt"
    if alias:
        link = tmp_path / "alias.pt"
        link.hardlink_to(destination)
        destination = link
    with pytest.raises(ValueError, match="save_path must differ"):
        Orchestrator.from_stage(snapshot=snapshot.to_dict(), domain=sampler.domain,
                                save_path=str(destination))




def weighted(sampler, batch):
    """Feedback in the adapter's convention for a smooth nonuniform target."""
    values = 1 + 4 * batch.xs_continuous[:, 0] + 2 * batch.xs_discrete[:, 0]
    return Feedback(values * batch.weights if sampler.WEIGHTED_FEEDBACK else values)


def train_window(sampler):
    batch = sampler.generate(8)
    sampler.feedback(weighted(sampler, batch))


def state(sampler):
    orchestrator = sampler.orchestrator
    return deepcopy((orchestrator.module.state_dict(), orchestrator.optimizer.state_dict()["state"],
                     orchestrator.scheduler.state_dict(), orchestrator.training_status.loss_history))


def assert_same_state(actual, expected):
    assert actual[0].keys() == expected[0].keys() and actual[1].keys() == expected[1].keys()
    for name, tensor in expected[0].items():
        assert torch.equal(actual[0][name], tensor), name
    for index, moments in expected[1].items():
        for name, value in moments.items():
            assert torch.equal(actual[1][index][name], value), (index, name)
    assert actual[2:] == expected[2:]


def wire(snapshot):
    """GammaBoard's strict JSON round trip of the metadata it commits."""
    return json.loads(json.dumps(snapshot, allow_nan=False))


def interrupted(tmp_path, sampler_settings, cls):
    """Step 1 is published; step 2 with a partially fed window was saved but never acknowledged."""
    settings = deepcopy(sampler_settings)
    settings["orchestrator"].update(training_steps=5, learning_rate=.05)
    sampler = cls(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "sampler.pt"), **settings)
    train_window(sampler)
    published = wire(sampler.snapshot())
    sampler.checkpoint_committed(snapshot=published)
    train_window(sampler)
    sampler.feedback(weighted(sampler, sampler.generate(2)))
    outstanding = sampler.generate(3)
    return sampler, published, wire(sampler.snapshot()), outstanding


@pytest.mark.parametrize("cls", [GammaBoardSampler, GammaBoardProcessSampler])
def test_lost_acknowledgement_resumes_the_saved_state_exactly(tmp_path, sampler_settings, cls):
    destination = tmp_path / "sampler.pt"
    sampler, published, saved, outstanding = interrupted(tmp_path, sampler_settings, cls)
    older, prepared = destination.read_bytes(), Path(saved["orchestrator_snapshot"]["temporary"])
    at_save = state(sampler)

    def resume(target):
        target.feedback(weighted(target, outstanding))
        batch = target.generate(3)
        target.feedback(weighted(target, batch))
        train_window(target)
        return batch, state(target)

    expected_batch, expected = resume(sampler)
    restored = cls.from_snapshot(snapshot=saved, domain=sampler.domain)
    assert_same_state(state(restored), at_save)
    # The destination still holds step 1, whose parameters are clearly different.
    stale = torch.load(destination, weights_only=False).module_snapshot
    stale = torch.load(io.BytesIO(stale), weights_only=False).state_dict()
    assert max((stale[name].double() - tensor.double()).abs().max() for name, tensor in at_save[0].items()) > 1e-3
    assert (restored.training_status.step, restored.training_status.num_generated,
            restored.training_status.num_ingested) == (2, 5, 2)
    batch, actual = resume(restored)
    for name in ("xs_discrete", "xs_continuous", "weights"):
        np.testing.assert_array_equal(getattr(batch, name), getattr(expected_batch, name))
    assert_same_state(actual, expected)
    # Restoring only reads: another crash can use the same metadata again.
    assert destination.read_bytes() == older and prepared.is_file()
    assert_same_state(state(cls.from_snapshot(snapshot=saved, domain=sampler.domain)), at_save)

    # Publication still happens on acknowledgement, and repeats are harmless.
    content = prepared.read_bytes()
    for _ in range(2):
        restored.checkpoint_committed(snapshot=saved)
        assert destination.read_bytes() == content and not prepared.exists()
    assert_same_state(state(cls.from_snapshot(snapshot=saved, domain=sampler.domain)), at_save)

    later = wire(restored.snapshot())
    restored.checkpoint_committed(snapshot=later)
    restored.checkpoint_committed(snapshot=saved)
    assert_same_state(state(cls.from_snapshot(snapshot=later, domain=sampler.domain)), expected)
    assert [path.name for path in tmp_path.iterdir()] == ["sampler.pt"]
    # The single destination has moved on, so both older snapshots are refused.
    for old in (published, saved):
        with pytest.raises(ValueError, match="missing or was replaced"):
            cls.from_snapshot(snapshot=old, domain=sampler.domain)


@pytest.mark.parametrize("stale_destination", [True, False])
@pytest.mark.parametrize("stage", [False, True])
def test_progress_is_never_restored_without_its_own_binary(tmp_path, sampler_settings, stale_destination, stage):
    sampler, _, saved, _ = interrupted(tmp_path, sampler_settings, GammaBoardProcessSampler)
    Path(saved["orchestrator_snapshot"]["temporary"]).unlink()
    if not stale_destination:
        (tmp_path / "sampler.pt").unlink()
    files = {path: path.read_bytes() for path in tmp_path.iterdir()}
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="missing or was replaced"):
        if stage:
            GammaBoardProcessSampler.from_stage(source_state=saved, source_args={}, init_args={}, domain=sampler.domain)
        else:
            GammaBoardProcessSampler.from_snapshot(snapshot=saved, domain=sampler.domain)
    assert torch.equal(torch.get_rng_state(), rng)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == files


def test_initial_checkpoint_with_buffered_draws_is_not_reinitialized(tmp_path, sampler_settings):
    sampler = GammaBoardProcessSampler(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "sampler.pt"),
                                       **sampler_settings)
    initial = wire(sampler.snapshot())
    sampler.generate(3)
    drawn = wire(sampler.snapshot())
    for path in tmp_path.iterdir():
        path.unlink()
    # Nothing was drawn yet: the configuration defines an equivalent start.
    assert GammaBoardProcessSampler.from_snapshot(snapshot=initial, domain=sampler.domain).training_status.step == 0
    # The buffered probabilities belong to the lost proposal.
    with pytest.raises(ValueError, match="missing or was replaced"):
        GammaBoardProcessSampler.from_snapshot(snapshot=drawn, domain=sampler.domain)


def test_checkpoints_within_one_window_share_their_proposal_state(tmp_path, sampler_settings):
    sampler, _, saved, outstanding = interrupted(tmp_path, sampler_settings, GammaBoardProcessSampler)
    at_save = state(sampler)
    # A later save before the next optimization step holds the same model and optimizer.
    sampler.feedback(weighted(sampler, outstanding))
    sampler.checkpoint_committed(snapshot=wire(sampler.snapshot()))
    Path(saved["orchestrator_snapshot"]["temporary"]).unlink()
    restored = GammaBoardProcessSampler.from_snapshot(snapshot=saved, domain=sampler.domain)
    assert_same_state(state(restored), at_save)
    assert restored.training_status.num_ingested == 2


def test_stage_uses_the_unacknowledged_source_and_keeps_its_own_proposal(tmp_path, sampler_settings):
    sampler, _, saved, _ = interrupted(tmp_path, sampler_settings, GammaBoardProcessSampler)
    trained = state(sampler)[0]
    files = {path: path.read_bytes() for path in tmp_path.iterdir()}
    stage = GammaBoardProcessSampler.from_stage(
        source_state=saved, source_args={}, domain=sampler.domain,
        init_args={"save_path": str(tmp_path / "stage.pt"), "orchestrator": {"training_steps": 0}})
    assert stage.training_status.inference and stage.training_status.step == 0
    first = wire(stage.snapshot())
    for target in (stage, GammaBoardProcessSampler.from_snapshot(snapshot=first, domain=sampler.domain)):
        for name, tensor in trained.items():
            assert torch.equal(target.orchestrator.module.state_dict()[name], tensor), name
    assert {path: path.read_bytes() for path in files} == files
    # Step zero does not make this a configuration-initialized proposal.
    Path(first["orchestrator_snapshot"]["temporary"]).unlink()
    with pytest.raises(ValueError, match="missing or was replaced"):
        GammaBoardProcessSampler.from_snapshot(snapshot=first, domain=sampler.domain)


@pytest.mark.parametrize("cls", [GammaBoardSampler, GammaBoardProcessSampler])
def test_completed_proposal_reuses_only_a_binary_of_its_own(tmp_path, sampler_settings, cls):
    sampler = cls(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "sampler.pt"), **sampler_settings)
    train_window(sampler)
    sampler.checkpoint_committed(snapshot=sampler.snapshot())
    older = (tmp_path / "sampler.pt").read_bytes()
    train_window(sampler)
    trained = deepcopy(sampler.orchestrator.module.state_dict())
    final = wire(sampler.snapshot())                      # never acknowledged
    prepared = Path(final["orchestrator_snapshot"]["temporary"])

    def check(snapshot):
        restored = cls.from_snapshot(snapshot=wire(snapshot), domain=sampler.domain)
        for name, tensor in trained.items():
            assert torch.equal(restored.orchestrator.module.state_dict()[name], tensor), name
        return restored

    restored = check(final)
    # Only the raw adapter's final snapshot hands training to inference; a worker stays finished.
    for target in (sampler, restored):
        assert target.training_status.inference is (cls is GammaBoardSampler)
        assert (target.generate(4) is GenerationStatus.FINISHED) is (cls is GammaBoardProcessSampler)
    for target in (sampler, restored):
        snapshot = target.snapshot()
        assert snapshot["orchestrator_snapshot"]["temporary"] == str(prepared)
        check(snapshot)
    # The destination is not a fallback for a prepared file lost before publication.
    prepared.unlink()
    assert (tmp_path / "sampler.pt").read_bytes() == older
    renewed = wire(restored.snapshot())
    assert renewed["orchestrator_snapshot"]["temporary"] not in (None, str(prepared))
    check(renewed)
    restored.checkpoint_committed(snapshot=renewed)
    reused = restored.snapshot()
    assert reused["orchestrator_snapshot"]["temporary"] is None
    check(reused)
    assert [path.name for path in tmp_path.iterdir()] == ["sampler.pt"]


def test_worker_training_stays_finished_across_its_checkpoints(tmp_path, sampler_settings):
    # GammaBoard replays draws after a committed checkpoint without any later,
    # uncommitted snapshot, so a snapshot must never change subsequent draws.
    sampler = GammaBoardProcessSampler(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "sampler.pt"),
                                       **sampler_settings)
    train_window(sampler)
    sampler.checkpoint_committed(snapshot=wire(sampler.snapshot()))
    outstanding = sampler.generate(8)
    pending = wire(sampler.snapshot())                    # never acknowledged
    sampler.feedback(weighted(sampler, outstanding))
    assert sampler.generate(4) is GenerationStatus.FINISHED
    rng = torch.get_rng_state()
    completed = wire(sampler.snapshot())                  # never acknowledged
    status = completed["orchestrator_snapshot"]["training_status"]
    assert not status["inference"] and status["step"] == 2 and status["num_generated"] == 0
    assert wire(sampler.snapshot()) == completed
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    losses = list(sampler.training_status.loss_history)
    assert len(losses) == 2 and all(np.isfinite(losses))
    # Feedback after completed training is ignored.
    sampler.feedback(weighted(sampler, outstanding))
    assert sampler.generate(4) is GenerationStatus.FINISHED and not sampler.training_status.inference
    trained = deepcopy(sampler.orchestrator.module.state_dict())
    mean = sampler.training_status.result.result.abs_result.mean

    def assert_trained(target):
        assert target.generate(4) is GenerationStatus.FINISHED and not target.training_status.inference
        for name, tensor in trained.items():
            assert torch.equal(target.orchestrator.module.state_dict()[name], tensor), name
        assert target.training_status.loss_history == losses
        assert target.training_status.result.result.abs_result.mean == mean

    restored = GammaBoardProcessSampler.from_snapshot(snapshot=completed, domain=sampler.domain)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    assert_trained(restored)
    restored.feedback(weighted(restored, outstanding))
    assert wire(restored.snapshot()) == completed
    # Recovery before the final window crosses FINISHED exactly as the live worker did.
    resumed = GammaBoardProcessSampler.from_snapshot(snapshot=pending, domain=sampler.domain)
    assert resumed.training_status.num_generated - resumed.training_status.num_ingested == 8
    resumed.feedback(weighted(resumed, outstanding))
    assert_trained(resumed)
    assert wire(resumed.snapshot())["orchestrator_snapshot"]["training_status"] == status


def test_completed_worker_continues_in_an_explicit_frozen_stage(tmp_path, sampler_settings):
    sampler = GammaBoardProcessSampler(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "sampler.pt"),
                                       **sampler_settings)
    train_window(sampler)
    train_window(sampler)
    completed = wire(sampler.snapshot())                  # never acknowledged
    prepared = Path(completed["orchestrator_snapshot"]["temporary"])
    trained = deepcopy(sampler.orchestrator.module.state_dict())
    files = {path: path.read_bytes() for path in tmp_path.iterdir()}
    frozen = {"orchestrator": {"training_steps": 0}}

    def assert_trained(target):
        for name, tensor in trained.items():
            assert torch.equal(target.orchestrator.module.state_dict()[name], tensor), name

    # The prepared file still holds the only copy of the source proposal.
    with pytest.raises(ValueError, match="save_path must differ"):
        GammaBoardProcessSampler.from_stage(source_state=completed, source_args={}, domain=sampler.domain,
                                            init_args={**frozen, "save_path": str(prepared)})
    stage = GammaBoardProcessSampler.from_stage(source_state=completed, source_args={}, domain=sampler.domain,
                                                init_args={**frozen, "save_path": str(tmp_path / "stage.pt")})
    assert {path: path.read_bytes() for path in files} == files
    assert stage.training_status.inference and stage.training_status.step == 0
    assert_trained(stage)
    checkpoint = wire(stage.snapshot())
    stage.checkpoint_committed(snapshot=checkpoint)
    assert wire(stage.snapshot())["orchestrator_snapshot"]["temporary"] is None
    expected = stage.generate(5)
    assert expected.training_remaining is None
    np.testing.assert_allclose(stage.pdf(expected.xs_discrete, expected.xs_continuous) * expected.weights, 1.,
                               rtol=1e-12)
    actual = GammaBoardProcessSampler.from_snapshot(snapshot=checkpoint, domain=sampler.domain).generate(5)
    for name in ("xs_discrete", "xs_continuous", "weights"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    # The source still finishes; its published proposal can start another run.
    sampler.checkpoint_committed(snapshot=completed)
    assert sampler.generate(4) is GenerationStatus.FINISHED and not prepared.exists()
    settings = deepcopy(sampler_settings)
    settings["orchestrator"].update(frozen["orchestrator"])
    assert_trained(GammaBoardProcessSampler(domain=sampler.domain, load_path=str(tmp_path / "sampler.pt"),
                                            **settings))


@pytest.mark.parametrize("cls", [GammaBoardSampler, GammaBoardProcessSampler])
def test_missing_load_path_is_refused(tmp_path, sampler_settings, cls):
    rng = torch.get_rng_state()
    with pytest.raises(FileNotFoundError, match="load_path"):
        cls(domain=RectangularDomain((2,), 2), load_path=str(tmp_path / "missing.pt"),
            save_path=str(tmp_path / "next.pt"), **sampler_settings)
    assert torch.equal(torch.get_rng_state(), rng)
    assert not list(tmp_path.iterdir())


def test_direct_inference_transition_saves_the_trained_proposal(tmp_path, sampler_settings):
    sampler = GammaBoardProcessSampler(domain=RectangularDomain((2,), 2), save_path=str(tmp_path / "sampler.pt"),
                                       **sampler_settings)
    train_window(sampler)
    sampler.checkpoint_committed(snapshot=sampler.snapshot())
    train_window(sampler)
    sampler.orchestrator.enter_inference()
    snapshot = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=snapshot)
    restored = GammaBoardProcessSampler.from_snapshot(snapshot=snapshot, domain=sampler.domain)
    for name, tensor in sampler.orchestrator.module.state_dict().items():
        assert torch.equal(restored.orchestrator.module.state_dict()[name], tensor), name
