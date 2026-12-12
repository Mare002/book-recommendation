"""Quality checks on the clean tables. Any failed check stops the pipeline."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass

import pandas as pd

log = logging.getLogger(__name__)

# ~10% below the real counts, so a truncated source fails
MIN_ROWS = {"books": 240_000, "works": 180_000, "ratings_explicit": 330_000, "users": 250_000}


class QualityError(RuntimeError):
    pass


@dataclass(frozen=True)
class CheckResult:
    table: str
    check: str
    passed: bool
    detail: str

    def as_dict(self) -> dict:
        return asdict(self)


def _unique(df: pd.DataFrame, cols: list[str]) -> tuple[bool, str]:
    n = int(df.duplicated(cols).sum())
    return n == 0, f"{n} duplicate rows on {cols}"


def _not_null(df: pd.DataFrame, cols: list[str]) -> tuple[bool, str]:
    nulls = {c: int(df[c].isna().sum()) for c in cols}
    return not any(nulls.values()), f"nulls: {nulls}"


def _in_range(s: pd.Series, lo: float, hi: float) -> tuple[bool, str]:
    n = int((~s.between(lo, hi)).sum())
    return n == 0, f"{n} values outside [{lo}, {hi}]"


def _refs(child: pd.Series, parent: pd.Series) -> tuple[bool, str]:
    n = int((~child.isin(set(parent))).sum())
    return n == 0, f"{n} keys missing in parent table"


def _min_rows(df: pd.DataFrame, name: str) -> tuple[bool, str]:
    need = MIN_ROWS.get(name, 0)
    return len(df) >= need, f"{len(df):,} rows (minimum {need:,})"


def run_checks(t: dict[str, pd.DataFrame]) -> list[CheckResult]:
    books, works = t["books"], t["works"]
    exp, imp, users = t["ratings_explicit"], t["ratings_implicit"], t["users"]

    checks: list[tuple[str, str, Callable[[], tuple[bool, str]]]] = [
        ("books", "isbn unique", lambda: _unique(books, ["isbn"])),
        ("books", "required fields", lambda: _not_null(books, ["isbn", "title", "work_id"])),
        ("books", "row count", lambda: _min_rows(books, "books")),
        ("works", "work_id unique", lambda: _unique(works, ["work_id"])),
        ("works", "required fields", lambda: _not_null(works, ["work_id", "title"])),
        ("works", "row count", lambda: _min_rows(works, "works")),
        ("ratings_explicit", "user+work unique", lambda: _unique(exp, ["user_id", "work_id"])),
        ("ratings_explicit", "rating in 1-10", lambda: _in_range(exp["rating"], 1, 10)),
        ("ratings_explicit", "work_id exists", lambda: _refs(exp["work_id"], works["work_id"])),
        ("ratings_explicit", "row count", lambda: _min_rows(exp, "ratings_explicit")),
        ("ratings_implicit", "work_id exists", lambda: _refs(imp["work_id"], works["work_id"])),
        ("users", "user_id unique", lambda: _unique(users, ["user_id"])),
        ("users", "row count", lambda: _min_rows(users, "users")),
        ("users", "rating users exist", lambda: _refs(exp["user_id"], users["user_id"])),
    ]
    results = []
    for table, name, fn in checks:
        passed, detail = fn()
        results.append(CheckResult(table, name, passed, detail))
        (log.info if passed else log.error)(
            "quality %-17s %-20s %s  %s", table, name, "PASS" if passed else "FAIL", detail
        )
    return results


def raise_on_failure(results: list[CheckResult]) -> None:
    failed = [r for r in results if not r.passed]
    if failed:
        names = ", ".join(f"{r.table}: {r.check}" for r in failed)
        raise QualityError(f"{len(failed)} quality check(s) failed: {names}")
