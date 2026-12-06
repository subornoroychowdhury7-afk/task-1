import json
from pathlib import Path


def test_active_model_registry_hashes_match_manifest():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "models" / "manifest.json").read_text(encoding="utf-8"))
    registry = json.loads((root / "models" / "model_registry.json").read_text(encoding="utf-8"))

    active = registry["active_artifacts"]
    assert set(active) == {"track_a_full", "track_b_rated", "track_c_coldstart"}
    for record in active.values():
        artifact_name = Path(record["path"]).name
        assert artifact_name in manifest["artifacts"]
        assert record["sha256"] == manifest["artifacts"][artifact_name]["sha256"]
        assert record["status"] == "tracked_frozen_artifact"
