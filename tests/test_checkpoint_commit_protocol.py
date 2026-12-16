"""Each stage publishes and reuses one mutable proposal artifact.

These reader/protocol checks prepare real proposal binaries directly so they can
exercise checkpoint recovery independently of training-status serialization.
"""

from copy import deepcopy
import os
from pathlib import Path

import pytest
import torch

from gammaboard_process import Feedback, RectangularDomain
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


@pytest.mark.parametrize("existing_destination", [False, True])
@pytest.mark.parametrize("factory", ["from_snapshot", "from_stage"])
def test_restore_publishes_committed_metadata_after_a_missed_acknowledgement(tmp_path, existing_destination,
                                                                             factory):
    if existing_destination:
        old_sampler, old_snapshot, _ = prepared_checkpoint(tmp_path, shift=-.5, suffix="old")
        old_sampler.checkpoint_committed(snapshot=old_snapshot.to_dict())
    sampler, snapshot, expected = prepared_checkpoint(tmp_path)
    # GammaBoard committed the metadata, but the worker exited before acknowledging it.
    restored = getattr(Orchestrator, factory)(snapshot=snapshot.to_dict(), domain=sampler.domain)
    for name, tensor in expected.items():
        torch.testing.assert_close(restored.module.state_dict()[name], tensor, rtol=0, atol=0)
    assert list(tmp_path.glob("*.pt")) == [tmp_path / "current.pt"]
    # A late acknowledgement remains harmless.
    sampler.checkpoint_committed(snapshot=snapshot.to_dict())
    assert list(tmp_path.glob("*.pt")) == [tmp_path / "current.pt"]


def test_restore_from_older_metadata_keeps_a_newer_published_binary(tmp_path):
    sampler, stale, _ = prepared_checkpoint(tmp_path, suffix="stale")
    later, later_snapshot, _ = prepared_checkpoint(tmp_path, shift=-.5, suffix="later")
    later.checkpoint_committed(snapshot=later_snapshot.to_dict())
    destination = tmp_path / "current.pt"
    published = destination.read_bytes()
    # The stale acknowledgement was superseded, leaving its prepared file behind.
    older = destination.stat().st_mtime_ns - 10 ** 9
    os.utime(stale.temporary, ns=(older, older))
    Orchestrator.from_snapshot(snapshot=stale.to_dict(), domain=sampler.domain)
    assert destination.read_bytes() == published
    assert Path(stale.temporary).is_file()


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
    sampler = RectangularOrchestrator(domain=RectangularDomain((), 1), use_gpu=False,
                                      seed=42, training_steps=1, training_batch_size=4,
                                      training={"kind": "buffered", "capacity": 8}, save_path=str(destination))
    sampler.checkpoint_committed(snapshot=sampler.snapshot().to_dict())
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
    assert sampler.strategy.buffer.size == 4
    assert destination.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
    snapshot = sampler.snapshot()
    sampler.checkpoint_committed(snapshot=snapshot.to_dict())
    assert sampler.training_status.inference
    assert sampler.strategy.buffer.size == 0
    assert snapshot.training_status["inference"]
    assert destination.read_bytes() != original
    assert sampler.snapshot().temporary is None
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


