import json
import zipfile
from datetime import date

import pytest

from bookrec.config import Source
from bookrec.ingest import IngestError, ingest_source, latest_run

RUN = date(2026, 1, 15)


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.csv").write_text("id,x\n1,foo\n2,bar\n", encoding="utf-8")
    (src / "b.csv").write_text("id\n1\n", encoding="utf-8")
    (src / "ignored.png").write_bytes(b"\x89PNG")
    return Source(name="test", default_path=src, files=("a.csv", "b.csv"), env_var="UNUSED_VAR")


def test_copies_files_and_writes_manifest(source, tmp_path):
    raw = tmp_path / "raw"
    run_dir = ingest_source(source, raw, RUN)

    assert run_dir == raw / "test" / "2026-01-15"
    assert (run_dir / "a.csv").read_text(encoding="utf-8") == "id,x\n1,foo\n2,bar\n"
    assert not (run_dir / "ignored.png").exists()

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"]["a.csv"]["lines"] == 3
    assert len(manifest["files"]["a.csv"]["sha256"]) == 64
    assert latest_run(raw, "test") == run_dir


def test_rerun_is_skipped_when_unchanged(source, tmp_path, caplog):
    raw = tmp_path / "raw"
    ingest_source(source, raw, RUN)
    first = (raw / "test" / "2026-01-15" / "manifest.json").read_text(encoding="utf-8")

    caplog.set_level("INFO")
    ingest_source(source, raw, RUN)

    assert "already up to date" in caplog.text
    assert (raw / "test" / "2026-01-15" / "manifest.json").read_text(encoding="utf-8") == first


def test_changed_source_replaces_same_date_run(source, tmp_path):
    raw = tmp_path / "raw"
    ingest_source(source, raw, RUN)
    (source.path / "a.csv").write_text("id,x\n1,changed\n", encoding="utf-8")

    run_dir = ingest_source(source, raw, RUN)

    assert "changed" in (run_dir / "a.csv").read_text(encoding="utf-8")
    assert not [p for p in (raw / "test").iterdir() if p.name.startswith(".")]  # no temp leftovers


def test_missing_file_fails_loudly_and_writes_nothing(source, tmp_path):
    (source.path / "b.csv").unlink()
    raw = tmp_path / "raw"

    with pytest.raises(IngestError, match="missing"):
        ingest_source(source, raw, RUN)
    assert not (raw / "test" / "2026-01-15").exists()


def test_missing_source_path_fails(tmp_path):
    src = Source(name="x", default_path=tmp_path / "nope", files=("a.csv",), env_var="UNUSED_VAR")
    with pytest.raises(IngestError, match="not found"):
        ingest_source(src, tmp_path / "raw", RUN)


def test_zip_source(source, tmp_path):
    zpath = tmp_path / "data.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(source.path / "a.csv", "nested/a.csv")
        zf.write(source.path / "b.csv", "b.csv")
    zsrc = Source(name="zipped", default_path=zpath, files=("a.csv", "b.csv"), env_var="UNUSED_VAR")

    run_dir = ingest_source(zsrc, tmp_path / "raw", RUN)

    assert (run_dir / "a.csv").read_text(encoding="utf-8") == "id,x\n1,foo\n2,bar\n"


def test_latest_run_without_ingest_fails(tmp_path):
    with pytest.raises(IngestError, match="run ingest first"):
        latest_run(tmp_path, "kaggle")
