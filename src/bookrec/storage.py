"""Versioned run folders with a LATEST pointer: stage, check, then publish."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class MissingRunError(RuntimeError):
    pass


@contextmanager
def staging_dir(parent: Path, run_id: str) -> Iterator[Path]:
    parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{run_id}-", dir=parent))
    try:
        yield tmp
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def publish(tmp: Path, final: Path) -> Path:
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    write_latest(final.parent, final.name)
    return final


def write_latest(parent: Path, run_id: str) -> None:
    (parent / "LATEST").write_text(run_id, encoding="utf-8")


def latest_run(parent: Path) -> Path:
    marker = parent / "LATEST"
    if not marker.is_file():
        raise MissingRunError(f"nothing published in {parent}")
    return parent / marker.read_text(encoding="utf-8").strip()
