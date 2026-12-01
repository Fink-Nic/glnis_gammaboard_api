# type:ignore
import pytest

pytestmark = pytest.mark.native


def test_rust_extension_health_check(gammaloop_backend):
    assert gammaloop_backend.health_check() == "glnis-gammaboard-api rust extension ok"


def test_rust_state_folder_classification_for_missing_path(tmp_path, gammaloop_backend):
    missing_state = tmp_path / "missing-state"

    assert gammaloop_backend.classify_state_folder(missing_state) == "missing"


def test_state_summary_rejects_non_state_folder(tmp_path, gammaloop_backend):
    with pytest.raises(ValueError, match="not a saved GammaLoop state folder"):
        gammaloop_backend.parse_state_summary_json(tmp_path)
