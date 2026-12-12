"""Paths and the data source. Locations can be overridden with environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Source:
    name: str
    default_path: Path  # folder with the files, or a .zip
    files: tuple[str, ...]
    env_var: str
    kaggle_slug: str | None = None

    @property
    def download_path(self) -> Path:
        return data_dir() / "downloads" / f"{self.name}.zip"

    @property
    def path(self) -> Path:
        """Env var, else a local copy next to the repo, else the downloaded zip."""
        if self.env_var in os.environ:
            return Path(os.environ[self.env_var])
        if not self.default_path.exists() and self.download_path.is_file():
            return self.download_path
        return self.default_path


KAGGLE = Source(
    name="kaggle",
    default_path=REPO_ROOT.parent / "archive_kaggle",
    files=("Books.csv", "Ratings.csv", "Users.csv"),
    env_var="BOOKREC_SRC_KAGGLE",
    kaggle_slug="arashnic/book-recommendation-dataset",
)


def data_dir() -> Path:
    return Path(os.environ.get("BOOKREC_DATA_DIR", REPO_ROOT / "data"))


def raw_dir() -> Path:
    return data_dir() / "raw"


def clean_dir() -> Path:
    return data_dir() / "clean"


def model_dir() -> Path:
    return data_dir() / "model"
