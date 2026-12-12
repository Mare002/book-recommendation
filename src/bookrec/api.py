"""HTTP API and web page. Run: python -m bookrec serve (docs at /docs)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bookrec import config
from bookrec.serving import Recommender, UnknownBookError
from bookrec.storage import latest_run

STATIC = Path(__file__).parent / "static"


class Book(BaseModel):
    work_id: str
    title: str | None
    author: str | None
    year: int | None
    image_url: str | None
    n_ratings: int
    avg_rating: float | None
    has_recs: bool


class Recommendation(Book):
    score: float | None  # similarity; None for popularity fill
    co_raters: int | None  # readers who rated both books
    reason: Literal["similar_readers", "popular"]


class RecommendationResponse(BaseModel):
    book: Book
    source: Literal["similar_readers", "popular", "mixed"]
    recommendations: list[Recommendation]
    model_version: str


class Health(BaseModel):
    status: str
    model_version: str
    works: int
    works_with_recs: int


def create_app(model_path: Path | None = None) -> FastAPI:
    """model_path defaults to the LATEST published model in data/model/."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = Recommender(model_path or latest_run(config.model_dir()))
        yield

    app = FastAPI(title="Book recommender", version="0.1.0", lifespan=lifespan)

    def model() -> Recommender:
        return app.state.model

    def respond(work_id: str, n: int) -> RecommendationResponse:
        try:
            r = model().recommend(work_id, n)
        except UnknownBookError:
            raise HTTPException(404, f"unknown work_id {work_id!r}") from None
        return RecommendationResponse(book=r.book, source=r.source, recommendations=r.items,
                                      model_version=model().version)  # fmt: skip

    @app.get("/health", response_model=Health)
    def health() -> Health:
        m = model()
        return Health(status="ok", model_version=m.version, works=len(m.books),
                      works_with_recs=int(m.books["has_recs"].sum()))  # fmt: skip

    @app.get("/search", response_model=list[Book])
    def search(q: str = Query(min_length=2, max_length=200),
               limit: int = Query(10, ge=1, le=50)) -> list[dict]:  # fmt: skip
        """Books matching the words of q, most-rated first."""
        return model().search(q, limit)

    @app.get("/recommendations/{work_id}", response_model=RecommendationResponse)
    def recommendations(work_id: str, n: int = Query(10, ge=1, le=20)) -> RecommendationResponse:
        """Books liked by readers of this book, best first."""
        return respond(work_id, n)

    @app.get("/recommend", response_model=RecommendationResponse)
    def recommend(title: str = Query(min_length=2, max_length=200),
                  n: int = Query(10, ge=1, le=20)) -> RecommendationResponse:  # fmt: skip
        """One-step version: best search match for `title`, then its recommendations."""
        hits = model().search(title, 1)
        if not hits:
            raise HTTPException(404, f"no book matches {title!r}")
        return respond(hits[0]["work_id"], n)

    if (STATIC / "index.html").is_file():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
