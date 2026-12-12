import json

import pandas as pd
import pytest

from bookrec import quality
from bookrec.clean import (
    build_works,
    clean_books,
    clean_ratings,
    clean_users,
    repair_shifted_rows,
    run_clean,
)

URL = "http://images.amazon.com/images/P/{}.01.MZZZZZZZ.jpg"


def books_raw(rows):
    cols = ["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]
    df = pd.DataFrame(rows, columns=cols)
    for c in ("Image-URL-S", "Image-URL-M", "Image-URL-L"):
        df[c] = df["ISBN"].map(URL.format)
    return df.astype(str)


@pytest.fixture
def raw_books():
    return books_raw(
        [
            ["0345339703", "The Fellowship of the Ring (The Lord of the Rings, Part 1)",
             "J. R. R. Tolkien", "1986", "Del Rey"],
            ["061826027x", "The Fellowship of the Ring", "J.R.R. TOLKIEN", "0", "Houghton"],
            ["0345339681", "The Hobbit", "J.R.R. Tolkien", "1986", "Del Rey"],
            ["0811201880", "Selected Poems", "Ezra Pound", "1957", "New Directions"],
            ["0679601783", "Selected Poems", "Robert Frost", "2050", "Modern Library"],
            ["0679601783", "Selected Poems (duplicate ISBN)", "Robert Frost", "1990", "X"],
        ]
    )  # fmt: skip


def test_repair_shifted_rows():
    raw = books_raw([["078946697X", 'DK Readers (Level 4)\\";Michael Teitelbaum"', "2000",
                      "DK Publishing Inc", URL.format("078946697X")]])  # fmt: skip
    fixed, n = repair_shifted_rows(raw)
    row = fixed.iloc[0]
    assert n == 1
    assert row["Book-Title"] == "DK Readers (Level 4)"
    assert row["Book-Author"] == "Michael Teitelbaum"
    assert row["Year-Of-Publication"] == "2000"
    assert row["Publisher"] == "DK Publishing Inc"
    assert row["Image-URL-S"].startswith("http")


def test_clean_books(raw_books):
    books, stats = clean_books(raw_books)

    assert len(books) == 5 and stats["duplicate_isbn_dropped"] == 1
    assert "061826027X" in set(books["isbn"])  # lowercase x normalized
    fellowship = books[books["title"].str.contains("Fellowship")]
    assert fellowship["work_id"].nunique() == 1  # two editions -> one work
    poems = books[books["title"] == "Selected Poems"]
    assert poems["work_id"].nunique() == 2  # same title, different authors -> two works
    assert books.set_index("isbn").loc["061826027X", "year"] is pd.NA  # year 0 -> null
    assert stats["year_zero_to_null"] == 1 and stats["year_out_of_range_to_null"] == 1


def test_clean_ratings_and_works(raw_books):
    books, _ = clean_books(raw_books)
    raw = pd.DataFrame(
        {
            "User-ID": ["1", "1", "2", "2", "3", "3"],
            "ISBN": [
                "0345339703",
                "061826027x",
                "0345339703",
                "0345339681",
                "0345339681",
                "9999999999",
            ],
            "Book-Rating": ["8", "10", "0", "7", "9", "5"],
        }
    )
    explicit, implicit, edition_counts, stats = clean_ratings(raw, books)

    # user 1 rated two editions of Fellowship -> one row, mean rating
    fellowship_id = books.set_index("isbn").loc["0345339703", "work_id"]
    u1 = explicit[(explicit["user_id"] == 1) & (explicit["work_id"] == fellowship_id)]
    assert len(u1) == 1 and u1["rating"].iloc[0] == 9.0 and u1["n_editions"].iloc[0] == 2
    assert stats["unknown_isbn_dropped"] == 1
    assert len(implicit) == 1 and implicit["user_id"].iloc[0] == 2

    works = build_works(books, explicit, edition_counts)
    f = works.set_index("work_id").loc[fellowship_id]
    assert f["n_editions"] == 2 and f["n_ratings"] == 1
    assert f["year"] == 1986  # earliest valid year across editions


def test_clean_users():
    raw = pd.DataFrame(
        {
            "User-ID": ["1", "2", "3"],
            "Location": ["nyc, new york, usa", "porto, , portugal", "x, n/a"],
            "Age": ["", "230", "34"],
        }
    )
    users, stats = clean_users(raw)
    assert users["country"].tolist()[:2] == ["usa", "portugal"] and pd.isna(users["country"][2])
    assert stats["age_out_of_range_to_null"] == 1
    assert users["age"].iloc[2] == 34


def write_raw_run(folder, raw_books):
    folder.mkdir(parents=True)
    raw_books.to_csv(folder / "Books.csv", index=False)
    pd.DataFrame({"User-ID": [1, 2], "ISBN": ["0345339703", "0345339681"],
                  "Book-Rating": [8, 0]}).to_csv(folder / "Ratings.csv", index=False)  # fmt: skip
    pd.DataFrame({"User-ID": [1, 2], "Location": ["a, b, usa", "c, d, uk"],
                  "Age": [30, ""]}).to_csv(folder / "Users.csv", index=False)  # fmt: skip


def test_run_clean_publishes_when_checks_pass(tmp_path, raw_books, monkeypatch):
    monkeypatch.setattr(quality, "MIN_ROWS", {})
    raw_run = tmp_path / "raw" / "2026-01-15"
    write_raw_run(raw_run, raw_books)

    out = run_clean(raw_run, tmp_path / "clean")

    assert (tmp_path / "clean" / "LATEST").read_text() == "2026-01-15"
    assert len(pd.read_parquet(out / "works.parquet")) == 4
    report = json.loads((out / "clean_report.json").read_text())
    assert all(r["passed"] for r in report["quality"])


def test_run_clean_does_not_publish_when_checks_fail(tmp_path, raw_books):
    # real minimum row counts -> the tiny test data fails the gate
    raw_run = tmp_path / "raw" / "2026-01-15"
    write_raw_run(raw_run, raw_books)

    with pytest.raises(quality.QualityError, match="row count"):
        run_clean(raw_run, tmp_path / "clean")
    assert not (tmp_path / "clean" / "2026-01-15").exists()
    assert not (tmp_path / "clean" / "LATEST").exists()
    assert not list((tmp_path / "clean").glob(".*"))  # staging folder removed


def test_quality_catches_bad_ratings():
    tables = {
        "books": pd.DataFrame({"isbn": ["1"], "title": ["t"], "work_id": ["w1"]}),
        "works": pd.DataFrame({"work_id": ["w1"], "title": ["t"]}),
        "ratings_explicit": pd.DataFrame(
            {"user_id": [1, 1], "work_id": ["w1", "w2"], "rating": [11.0, 5.0]}
        ),  # fmt: skip
        "ratings_implicit": pd.DataFrame({"user_id": [], "work_id": []}),
        "users": pd.DataFrame({"user_id": [1]}),
    }
    failed = {r.check for r in quality.run_checks(tables) if not r.passed}
    assert {"rating in 1-10", "work_id exists"} <= failed
