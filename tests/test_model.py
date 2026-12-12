import json

import numpy as np
import pandas as pd
import pytest

from bookrec.model import (
    ModelError,
    Params,
    build_matrix,
    check_outputs,
    popular,
    run_train,
    top_neighbours,
    train,
)

# Readers who like A also like B and dislike C; D shares only two readers with A.
RATINGS = [
    (1, "A", 10), (1, "B", 9), (1, "C", 2), (1, "D", 8),
    (2, "A", 9), (2, "B", 10), (2, "C", 3), (2, "D", 4),
    (3, "A", 2), (3, "B", 3), (3, "C", 9),
    (4, "A", 3), (4, "B", 2), (4, "C", 10),
    (5, "E", 7),  # one rating only: dropped by min_user_ratings
]  # fmt: skip
LOOSE = Params(min_work_ratings=1, min_co_raters=1, shrinkage=0.0, top_n=3, popular_min_ratings=1)


@pytest.fixture
def ratings():
    df = pd.DataFrame(RATINGS, columns=["user_id", "work_id", "rating"])
    return df.astype({"rating": "float32"})


@pytest.fixture
def works():
    ids = list("ABCDE")
    return pd.DataFrame(
        {
            "work_id": ids,
            "title": [f"Book {w}" for w in ids],
            "author": "X",
            "year": 2000,
            "image_url": "http://x",
            "n_ratings": [4, 4, 4, 2, 1],
            "avg_rating": 7.0,
        }
    )


def neighbours(ratings, p):
    centred, rated, ids = build_matrix(ratings[ratings["user_id"] != 5])
    nb = top_neighbours(centred, rated, p)
    nb["src"], nb["dst"] = ids[nb["src"]], ids[nb["dst"]]
    return nb


def test_build_matrix_centres_each_user(ratings):
    centred, rated, ids = build_matrix(ratings)
    row_sums = np.asarray(centred.sum(axis=1)).ravel()
    assert np.allclose(row_sums, 0)  # every user's ratings now average 0
    assert rated.sum() == len(ratings) and list(ids) == list("ABCDE")


def test_similar_books_rank_first_and_opposites_are_left_out(ratings):
    nb = neighbours(ratings, LOOSE)
    a = nb[nb["src"] == "A"]
    assert a["dst"].iloc[0] == "B" and a["rank"].iloc[0] == 1
    assert "C" not in set(a["dst"])  # negative similarity is not a recommendation
    assert not (nb["src"] == nb["dst"]).any()
    assert (nb["score"] > 0).all() and (nb["score"] <= 1).all()


def test_min_co_raters_drops_thin_pairs(ratings):
    nb = neighbours(ratings, Params(min_work_ratings=1, min_co_raters=3, shrinkage=0.0))
    assert not ((nb["src"] == "A") & (nb["dst"] == "D")).any()  # only 2 shared readers
    assert (nb["co_raters"] >= 3).all()


def test_shrinkage_scales_by_shared_readers(ratings):
    plain = neighbours(ratings, LOOSE).set_index(["src", "dst"])
    shrunk = neighbours(ratings, Params(min_work_ratings=1, min_co_raters=1, shrinkage=4.0,
                                        top_n=3)).set_index(["src", "dst"])  # fmt: skip
    ab, n = ("A", "B"), plain.loc[("A", "B"), "co_raters"]
    assert shrunk.loc[ab, "score"] == pytest.approx(plain.loc[ab, "score"] * n / (n + 4))


def test_popular_bayesian_average_needs_volume():
    rows = [(u, "few", 10.0) for u in range(3)] + [(u, "many", 9.0) for u in range(100)]
    rows += [(u, "meh", 5.0) for u in range(100, 150)]
    r = pd.DataFrame(rows, columns=["user_id", "work_id", "rating"])
    top = popular(pd.DataFrame(), r, Params(popular_min_ratings=1, popular_prior=20))
    assert top["work_id"].tolist() == ["many", "few", "meh"]


def test_train_outputs_pass_checks(ratings, works):
    tables = train(works, ratings, LOOSE)
    assert check_outputs(tables, LOOSE) == []
    index = tables["books_index"].set_index("work_id")
    assert bool(index.loc["A", "has_recs"]) and not bool(index.loc["E", "has_recs"])


def test_check_outputs_catches_self_recommendation(ratings, works):
    tables = train(works, ratings, LOOSE)
    bad = tables["recommendations"].copy()
    bad.loc[0, "rec_work_id"] = bad.loc[0, "work_id"]
    assert "a work recommends itself" in check_outputs({**tables, "recommendations": bad}, LOOSE)


def write_clean_run(folder, works, ratings):
    folder.mkdir(parents=True)
    works.to_parquet(folder / "works.parquet")
    ratings.to_parquet(folder / "ratings_explicit.parquet")


def test_run_train_publishes_versioned_folder(tmp_path, works, ratings):
    write_clean_run(tmp_path / "clean" / "2026-01-15", works, ratings)
    out = run_train(tmp_path / "clean" / "2026-01-15", tmp_path / "model", LOOSE)

    assert out.name == f"2026-01-15-{LOOSE.version_hash()}"
    assert (tmp_path / "model" / "LATEST").read_text() == out.name
    report = json.loads((out / "model_report.json").read_text())
    assert report["problems"] == [] and report["params"]["top_n"] == 3
    assert {p.name for p in out.glob("*.parquet")} == {
        "recommendations.parquet", "books_index.parquet", "popular.parquet"
    }  # fmt: skip


def test_run_train_publishes_nothing_when_checks_fail(tmp_path, works, ratings):
    write_clean_run(tmp_path / "clean" / "2026-01-15", works, ratings)
    strict = Params(min_work_ratings=50)  # nobody qualifies -> no recommendations
    with pytest.raises(ModelError, match="no recommendations"):
        run_train(tmp_path / "clean" / "2026-01-15", tmp_path / "model", strict)
    assert not (tmp_path / "model" / "LATEST").exists()
    assert not list((tmp_path / "model").iterdir())  # staging folder removed
