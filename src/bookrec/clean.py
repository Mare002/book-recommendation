"""Clean: raw CSVs -> books, works, ratings and users Parquet tables.

Tables are written to a staging folder and published only if all quality checks pass.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

from bookrec import quality
from bookrec.storage import publish, staging_dir
from bookrec.text import (
    UNRECOVERABLE,
    clean_text,
    fix_encoding,
    isbn10_valid,
    normalize_isbn,
    work_key,
)

log = logging.getLogger(__name__)

MIN_YEAR, MAX_YEAR = 1450, 2005  # dataset collected in 2004; 2005 allows pre-announced books
MIN_AGE, MAX_AGE = 5, 100

BOOK_COLUMNS = {
    "ISBN": "isbn",
    "Book-Title": "title",
    "Book-Author": "author",
    "Year-Of-Publication": "year",
    "Publisher": "publisher",
    "Image-URL-S": "image_url_s",
    "Image-URL-M": "image_url_m",
    "Image-URL-L": "image_url_l",
}


def read_csv_str(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def repair_shifted_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Fix rows where an escaped quote glued title and author together (columns shifted)."""
    df = raw.copy()
    shifted = ~df["Year-Of-Publication"].str.fullmatch(r"\d+") & df["Book-Author"].str.fullmatch(
        r"\d+"
    )
    shifted &= df["Book-Title"].str.contains('\\";', regex=False)
    if shifted.any():
        cols = list(BOOK_COLUMNS)[1:]  # Book-Title .. Image-URL-L
        parts = df.loc[shifted, "Book-Title"].str.split('\\";', n=1, expand=True, regex=False)
        moved = df.loc[shifted, cols[1:-1]].to_numpy()  # author..url_m move one column right
        df.loc[shifted, cols[2:]] = moved
        df.loc[shifted, "Book-Title"] = parts[0]
        df.loc[shifted, "Book-Author"] = parts[1].str.rstrip('"')
    return df, int(shifted.sum())


def make_work_id(key: str) -> str:
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def clean_books(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats: dict = {"rows_in": len(raw)}
    df, stats["shifted_rows_repaired"] = repair_shifted_rows(raw)
    df = df.rename(columns=BOOK_COLUMNS)

    for col in ("title", "author", "publisher"):
        before = df[col]
        df[col] = before.map(clean_text)
        stats[f"{col}_changed"] = int((df[col].fillna("") != before.str.strip()).sum())
        stats[f"{col}_missing"] = int(df[col].isna().sum())
    stats["title_encoding_repaired"] = int(
        (raw["Book-Title"].map(fix_encoding) != raw["Book-Title"]).sum()
    )
    stats["title_with_unrecoverable_chars"] = int(
        df["title"].fillna("").str.contains(UNRECOVERABLE, regex=False).sum()
    )

    original_isbn = df["isbn"]
    df["isbn"] = original_isbn.map(normalize_isbn)
    stats["isbn_normalized"] = int((df["isbn"] != original_isbn).sum())
    df["isbn10_valid"] = df["isbn"].map(isbn10_valid)
    stats["isbn_not_valid_isbn10"] = int((~df["isbn10_valid"]).sum())

    year = pd.to_numeric(df["year"], errors="coerce")
    bad_year = year.notna() & ~year.between(MIN_YEAR, MAX_YEAR)
    stats["year_zero_to_null"] = int((year == 0).sum())
    stats["year_out_of_range_to_null"] = int((bad_year & (year != 0)).sum())
    df["year"] = year.mask(bad_year).astype("Int16")

    for col in ("image_url_s", "image_url_m", "image_url_l"):
        df[col] = df[col].where(df[col].str.startswith("http"), None)

    dupes = df["isbn"].duplicated(keep="first")
    stats["duplicate_isbn_dropped"] = int(dupes.sum())
    df = df[~dupes & df["isbn"].notna() & df["title"].notna()]

    df["work_key"] = [work_key(t, a) for t, a in zip(df["title"], df["author"], strict=True)]
    df["work_id"] = df["work_key"].map(make_work_id)
    stats["rows_out"] = len(df)
    stats["works"] = int(df["work_id"].nunique())
    return df.reset_index(drop=True), stats


def clean_ratings(
    raw: pd.DataFrame, books: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict]:
    stats: dict = {"rows_in": len(raw)}
    df = pd.DataFrame(
        {
            "user_id": pd.to_numeric(raw["User-ID"], errors="coerce"),
            "isbn": raw["ISBN"].map(normalize_isbn),
            "rating": pd.to_numeric(raw["Book-Rating"], errors="coerce"),
        }
    )
    bad = df["user_id"].isna() | df["rating"].isna() | ~df["rating"].between(0, 10)
    stats["unparseable_dropped"] = int(bad.sum())
    df = df[~bad].astype({"user_id": "int64", "rating": "int8"})

    stats["isbn_normalized"] = int((df["isbn"] != raw.loc[df.index, "ISBN"]).sum())
    df = df.merge(books[["isbn", "work_id"]], on="isbn", how="left")
    unknown = df["work_id"].isna()
    stats["unknown_isbn_dropped"] = int(unknown.sum())
    stats["unknown_isbn_dropped_explicit"] = int((unknown & (df["rating"] > 0)).sum())
    df = df[~unknown]

    exp = df[df["rating"] > 0]
    edition_counts = exp.groupby("isbn").size()
    explicit = exp.groupby(["user_id", "work_id"], as_index=False).agg(
        rating=("rating", "mean"), n_editions=("rating", "size")
    )
    explicit["rating"] = explicit["rating"].astype("float32")
    stats["explicit_rows"] = len(exp)
    stats["explicit_merged_editions"] = len(exp) - len(explicit)
    stats["explicit_out"] = len(explicit)

    implicit = df.loc[df["rating"] == 0, ["user_id", "work_id"]].drop_duplicates()
    stats["implicit_out"] = len(implicit)
    return explicit, implicit.reset_index(drop=True), edition_counts, stats


def build_works(
    books: pd.DataFrame, explicit: pd.DataFrame, edition_counts: pd.Series
) -> pd.DataFrame:
    per_work = explicit.groupby("work_id").agg(
        n_ratings=("rating", "size"), avg_rating=("rating", "mean")
    )
    eds = books.assign(
        _n=books["isbn"].map(edition_counts).fillna(0),
        _has_img=books["image_url_m"].notna(),
        _len=books["title"].str.len(),
    )
    # display fields come from the most-rated edition
    eds = eds.sort_values(
        ["work_id", "_n", "_has_img", "_len"], ascending=[True, False, False, True]
    )
    first = eds.drop_duplicates("work_id").set_index("work_id")
    spellings = books.groupby(["work_id", "author"]).size().sort_values(kind="stable")
    common_author = spellings.groupby(level=0).tail(1).reset_index(level=1)["author"]
    common_author = common_author.reindex(first.index).fillna(first["author"])
    works = pd.DataFrame(
        {
            "title": first["title"],
            "author": common_author,
            "image_url": first["image_url_m"],
            "isbn": first["isbn"],
            "work_key": first["work_key"],
        }
    )
    works["year"] = books.groupby("work_id")["year"].min()
    works["n_editions"] = books.groupby("work_id").size()
    works = works.join(per_work, how="left")
    works["n_ratings"] = works["n_ratings"].fillna(0).astype("int32")
    works["avg_rating"] = works["avg_rating"].astype("float32")
    return works.reset_index(names="work_id")


def clean_users(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    age = pd.to_numeric(raw["Age"], errors="coerce")
    bad_age = age.notna() & ~age.between(MIN_AGE, MAX_AGE)
    country = raw["Location"].str.split(",").str[-1].str.strip().str.lower()
    country = country.where(~country.isin(["", "n/a", "na", "null", "none"]), None)
    users = pd.DataFrame(
        {
            "user_id": pd.to_numeric(raw["User-ID"]).astype("int64"),
            "age": age.mask(bad_age).astype("Int16"),
            "country": country,
        }
    )
    stats = {
        "rows_in": len(raw),
        "age_missing": int(age.isna().sum()),
        "age_out_of_range_to_null": int(bad_age.sum()),
        "country_missing": int(users["country"].isna().sum()),
        "rows_out": len(users),
    }
    return users, stats


def run_clean(raw_run: Path, clean_parent: Path) -> Path:
    run_id = raw_run.name
    log.info("clean: reading %s", raw_run)
    books, s_books = clean_books(read_csv_str(raw_run / "Books.csv"))
    ratings_raw = read_csv_str(raw_run / "Ratings.csv")
    explicit, implicit, edition_counts, s_ratings = clean_ratings(ratings_raw, books)
    users, s_users = clean_users(read_csv_str(raw_run / "Users.csv"))
    works = build_works(books, explicit, edition_counts)

    tables = {
        "books": books,
        "works": works,
        "ratings_explicit": explicit,
        "ratings_implicit": implicit,
        "users": users,
    }
    report = {"source_run": str(raw_run), "books": s_books, "ratings": s_ratings, "users": s_users}

    with staging_dir(clean_parent, run_id) as tmp:
        for name, df in tables.items():
            df.to_parquet(tmp / f"{name}.parquet", index=False)
        results = quality.run_checks(tables)
        report["quality"] = [r.as_dict() for r in results]
        (tmp / "clean_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        quality.raise_on_failure(results)
        out = publish(tmp, clean_parent / run_id)

    for name, df in tables.items():
        log.info("  %s: %s rows", name, f"{len(df):,}")
    log.info("clean: published %s", out)
    return out
