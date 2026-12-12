"""Ingest: copy the source files unchanged into data/raw/<source>/<date>/ with a manifest.

Skips the copy if the checksums match the last run. Writes to a temporary folder first.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

from bookrec.config import Source
from bookrec.storage import MissingRunError, publish, staging_dir, write_latest
from bookrec.storage import latest_run as storage_latest

log = logging.getLogger(__name__)

CHUNK = 1024 * 1024


class IngestError(RuntimeError):
    pass


def sha256_bytes(chunks) -> str:
    h = hashlib.sha256()
    for chunk in chunks:
        h.update(chunk)
    return h.hexdigest()


def _file_chunks(path: Path):
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            yield chunk


def file_sha256(path: Path) -> str:
    return sha256_bytes(_file_chunks(path))


def count_lines(path: Path) -> int:
    n = 0
    for chunk in _file_chunks(path):
        n += chunk.count(b"\n")
    return n


def _source_checksums(source: Source) -> dict[str, str]:
    path = source.path
    if not path.exists():
        raise IngestError(f"source '{source.name}' not found at {path}")

    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            by_name = {Path(n).name: n for n in zf.namelist()}
            missing = [f for f in source.files if f not in by_name]
            if missing:
                raise IngestError(f"source '{source.name}' zip is missing {missing}")
            out = {}
            for f in source.files:
                with zf.open(by_name[f]) as fh:
                    out[f] = sha256_bytes(iter(lambda fh=fh: fh.read(CHUNK), b""))
            return out

    missing = [f for f in source.files if not (path / f).is_file()]
    if missing:
        raise IngestError(f"source '{source.name}' folder {path} is missing {missing}")
    return {f: file_sha256(path / f) for f in source.files}


def _copy_files(source: Source, dest: Path) -> None:
    path = source.path
    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            by_name = {Path(n).name: n for n in zf.namelist()}
            for f in source.files:
                with zf.open(by_name[f]) as src, (dest / f).open("wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
    else:
        for f in source.files:
            shutil.copyfile(path / f, dest / f)


def _read_manifest(run_dir: Path) -> dict | None:
    manifest = run_dir / "manifest.json"
    if not manifest.is_file():
        return None
    return json.loads(manifest.read_text(encoding="utf-8"))


def ingest_source(source: Source, raw_root: Path, run_date: date | None = None) -> Path:
    run_date = run_date or date.today()
    source_dir = raw_root / source.name
    run_dir = source_dir / run_date.isoformat()

    log.info("ingest %s from %s", source.name, source.path)
    checksums = _source_checksums(source)

    existing = _read_manifest(run_dir)
    if existing and {f: m["sha256"] for f, m in existing["files"].items()} == checksums:
        log.info("ingest %s: %s already up to date, skipped", source.name, run_dir)
        write_latest(source_dir, run_date.isoformat())
        return run_dir

    with staging_dir(source_dir, run_date.isoformat()) as tmp:
        _copy_files(source, tmp)
        files = {}
        for f in source.files:
            digest = file_sha256(tmp / f)
            if digest != checksums[f]:
                raise IngestError(f"{f} changed while copying (checksum mismatch)")
            files[f] = {
                "sha256": digest,
                "bytes": (tmp / f).stat().st_size,
                "lines": count_lines(tmp / f),
            }
        manifest = {
            "source": source.name,
            "source_path": str(source.path),
            "run_date": run_date.isoformat(),
            "ingested_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "files": files,
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if run_dir.exists():
            log.warning("ingest %s: source changed, replacing %s", source.name, run_dir)
        publish(tmp, run_dir)

    for f, meta in files.items():
        log.info("  %s: %s bytes, %s lines", f, f"{meta['bytes']:,}", f"{meta['lines']:,}")
    return run_dir


def latest_run(raw_root: Path, source_name: str) -> Path:
    try:
        return storage_latest(raw_root / source_name)
    except MissingRunError:
        raise IngestError(
            f"no ingested data for '{source_name}' in {raw_root}; run ingest first"
        ) from None
