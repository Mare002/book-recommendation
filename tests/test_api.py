import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bookrec.api import create_app
from bookrec.model import Params, run_train
from bookrec.serving import Recommender, UnknownBookError

TITLES = {
    "F": ("The Fellowship of the Ring (The Lord of the Rings, Part 1)", "J. R. R. Tolkien"),
    "T": ("The Two Towers (The Lord of the Rings, Part 2)", "J. R. R. Tolkien"),
    "P": ("Pride and Prejudice", "Jane Austen"),
    "E": ("Emma", "Jane Austen"),
    "L": ("A Lonely Book Nobody Else Read", "Some Author"),
}
# Tolkien fans like both Tolkien books and dislike the Austen ones, Austen fans the reverse.
RATINGS = [
    (1, "F", 10), (1, "T", 9), (1, "P", 3), (1, "E", 2),
    (2, "F", 9), (2, "T", 10), (2, "P", 2), (2, "E", 4),
    (3, "F", 2), (3, "T", 3), (3, "P", 10), (3, "E", 9),
    (4, "F", 3), (4, "T", 2), (4, "P", 9), (4, "E", 10),
    (5, "L", 6),
]  # fmt: skip
PARAMS = Params(min_work_ratings=1, min_co_raters=2, shrinkage=1.0, top_n=5,
                popular_min_ratings=1, popular_prior=1)  # fmt: skip


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    ratings = pd.DataFrame(RATINGS, columns=["user_id", "work_id", "rating"])
    ratings["rating"] = ratings["rating"].astype("float32")
    counts = ratings["work_id"].value_counts()
    works = pd.DataFrame(
        [
            {"work_id": w, "title": t, "author": a, "year": 2000, "image_url": None,
             "n_ratings": int(counts[w]), "avg_rating": 7.5}
            for w, (t, a) in TITLES.items()
        ]
    )  # fmt: skip
    clean = root / "clean" / "2026-01-15"
    clean.mkdir(parents=True)
    works.to_parquet(clean / "works.parquet")
    ratings.to_parquet(clean / "ratings_explicit.parquet")
    return run_train(clean, root / "model", PARAMS)


@pytest.fixture(scope="module")
def client(model_path):
    with TestClient(create_app(model_path)) as c:  # `with` runs the startup (model load)
        yield c


def test_search_prefix_typo_and_author(model_path):
    m = Recommender(model_path)
    assert m.search("fellowship")[0]["work_id"] == "F"
    assert m.search("fellowshp ring")[0]["work_id"] == "F"  # typo
    assert m.search("lord of the ri")[0]["work_id"] in {"F", "T"}  # prefix of last word
    assert {b["work_id"] for b in m.search("austen")} == {"P", "E"}
    assert m.search("zzzz qqqq") == []


def test_recommend_similar_then_popular_fill(model_path):
    r = Recommender(model_path).recommend("F", n=4)
    assert r.items[0]["work_id"] == "T" and r.items[0]["reason"] == "similar_readers"
    assert r.source == "mixed" and r.items[-1]["reason"] == "popular"
    ids = [i["work_id"] for i in r.items]
    assert "F" not in ids and len(ids) == len(set(ids)) == 4


def test_recommend_book_without_neighbours_gets_popular(model_path):
    r = Recommender(model_path).recommend("L", n=3)
    assert r.source == "popular" and "L" not in [i["work_id"] for i in r.items]


def test_unknown_book(model_path):
    with pytest.raises(UnknownBookError):
        Recommender(model_path).recommend("nope")


def test_health(client, model_path):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_version"] == model_path.name
    assert body["works"] == 5


def test_search_endpoint(client):
    r = client.get("/search", params={"q": "two towers"})
    assert r.status_code == 200 and r.json()[0]["work_id"] == "T"
    assert client.get("/search", params={"q": "a"}).status_code == 422  # too short


def test_recommendations_endpoint(client):
    body = client.get("/recommendations/P", params={"n": 2}).json()
    assert body["book"]["title"] == "Pride and Prejudice"
    assert body["recommendations"][0]["work_id"] == "E"
    assert len(body["recommendations"]) == 2
    assert client.get("/recommendations/nope").status_code == 404
    assert client.get("/recommendations/P", params={"n": 99}).status_code == 422


def test_recommend_by_title_endpoint(client):
    body = client.get("/recommend", params={"title": "fellowship of the ring"}).json()
    assert body["book"]["work_id"] == "F"
    assert body["recommendations"][0]["title"].startswith("The Two Towers")
    assert client.get("/recommend", params={"title": "zzzz qqqq"}).status_code == 404


def test_search_ignores_accents():
    from bookrec.serving import search_words

    assert search_words("Der König, Müller!") == ["der", "konig", "muller"]


def test_web_page_is_served_and_api_routes_win(client):
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "/recommendations/" in page.text  # the page calls the API on the same origin
    assert client.get("/health").json()["status"] == "ok"  # static mount doesn't shadow routes
