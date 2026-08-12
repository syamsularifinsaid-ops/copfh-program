from __future__ import annotations

import json

import pytest

from sermon_editor.media.probe import probe_payload
from sermon_editor.project.store import ProjectStore, SourceChangedError


def _probe(source: str):
    return probe_payload(
        {
            "format": {"format_name": "matroska,webm", "duration": "2.0", "size": "4"},
            "streams": [{"codec_type": "video", "avg_frame_rate": "25/1", "r_frame_rate": "25/1"}],
        },
        source,
    )


def test_project_create_load_resume_and_source_verification(tmp_path) -> None:
    source = tmp_path / "sermon.bin"
    source.write_bytes(b"original-source")
    store = ProjectStore.create(source, probe=_probe(str(source)))

    assert store.project_file.is_file()
    assert store.config_file.is_file()
    assert (store.analysis_dir / "probe.json").is_file()
    assert store.verify_source().unchanged is True
    store.record_stage("probe", {"status": "complete"})

    reopened = ProjectStore.load(store.directory)
    assert reopened.payload()["stages"]["probe"]["status"] == "complete"
    assert reopened.verify_source().unchanged is True
    assert ProjectStore.create(source, probe=_probe(str(source))).payload()["stages"]["probe"]["status"] == "complete"

    source.write_bytes(b"changed-source")
    with pytest.raises(SourceChangedError):
        reopened.verify_source(strict=True)
    assert reopened.verify_source(strict=False).unchanged is False


def test_project_json_is_utf8_and_contains_checksum(tmp_path) -> None:
    source = tmp_path / "설교.bin"
    source.write_bytes("원본".encode("utf-8"))
    store = ProjectStore.create(source)
    payload = json.loads(store.project_file.read_text(encoding="utf-8"))
    assert payload["source"]["path"] == str(source.resolve())
    assert len(payload["source"]["sha256"]) == 64
