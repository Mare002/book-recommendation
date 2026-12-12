"""Download the public Kaggle dataset zip into data/downloads/ (no login needed).

The zip is kept only if it opens and holds every needed file.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from bookrec.config import Source
from bookrec.ingest import IngestError, file_sha256

log = logging.getLogger(__name__)

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/{slug}"
TIMEOUT_S = 60


def _check_zip(path: Path, needed: tuple[str, ...]) -> None:
    try:
        with zipfile.ZipFile(path) as zf:
            names = {Path(n).name for n in zf.namelist()}
            bad = zf.testzip()
    except zipfile.BadZipFile:
        raise IngestError("download is not a valid zip file") from None
    if bad:
        raise IngestError(f"download is corrupt ({bad} fails its checksum)")
    missing = [f for f in needed if f not in names]
    if missing:
        raise IngestError(f"downloaded zip is missing {missing}")


def fetch_source(source: Source, dest: Path, url: str | None = None, force: bool = False) -> Path:
    if not source.kaggle_slug and not url:
        raise IngestError(f"source '{source.name}' has no download location")
    if dest.is_file() and not force:
        log.info("download %s: %s already exists, skipped (--force to fetch again)",
                 source.name, dest)  # fmt: skip
        return dest

    url = url or KAGGLE_URL.format(slug=source.kaggle_slug)
    log.info("download %s from %s", source.name, url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}-", dir=dest.parent)
    tmp = Path(tmp_name)
    try:
        with open(fd, "wb") as out:
            try:
                with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
                    shutil.copyfileobj(resp, out, 1024 * 1024)
            except urllib.error.HTTPError as e:
                raise IngestError(
                    f"download failed: HTTP {e.code} from {url}. If Kaggle now asks for a "
                    f"login, download the zip in a browser and set {source.env_var} to it."
                ) from None
            except urllib.error.URLError as e:
                raise IngestError(f"download failed: {e.reason} ({url})") from None
        _check_zip(tmp, source.files)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)

    log.info("download %s: %s (%s bytes, sha256 %s)", source.name, dest,
             f"{dest.stat().st_size:,}", file_sha256(dest)[:12])  # fmt: skip
    return dest
