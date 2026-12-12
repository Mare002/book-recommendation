"""Load a published model folder and answer search and recommendation queries."""

from __future__ import annotations

import json
import logging
import time
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process, utils

from bookrec.text import fold_ascii

log = logging.getLogger(__name__)


def search_words(text: str) -> list[str]:
    """Lowercase ASCII words: 'Müller, Tolkien!' -> ['muller', 'tolkien']."""
    return utils.default_process(fold_ascii(text)).split()


TYPO_CUTOFF = 80  # rapidfuzz ratio for "probably a typo of this word"


class UnknownBookError(KeyError):
    """work_id not in the books index."""


@dataclass
class Recommendations:
    book: dict
    source: str  # "similar_readers", "popular" or "mixed"
    items: list[dict]


class WordIndex:
    """Word index over "title author": prefix match, typo fallback, ranked by ratings."""

    def __init__(self, texts: pd.Series, popularity: np.ndarray):
        words = texts.fillna("").map(search_words)
        pairs = words.explode().dropna()
        pairs = pairs[pairs != ""].reset_index().drop_duplicates()  # columns: index, word
        codes, vocab = pd.factorize(pairs.iloc[:, 1], sort=True)  # word -> sorted integer code
        order = np.argsort(codes, kind="stable")  # group rows by word with one integer sort
        rows = pairs.iloc[:, 0].to_numpy(dtype=np.int64)[order]
        starts = np.searchsorted(codes[order], np.arange(1, len(vocab)))
        self.vocab = list(vocab)  # sorted, for prefix lookups
        self.rows = dict(zip(self.vocab, np.split(rows, starts), strict=True))
        self.popularity = popularity
        self.n = len(texts)

    def _expand(self, word: str) -> list[str]:
        if len(word) < 3:  # "a", "of": exact only, a prefix would match half the vocabulary
            return [word] if word in self.rows else []
        lo = bisect_left(self.vocab, word)
        hi = bisect_left(self.vocab, word + "￿")
        if hi > lo:
            return self.vocab[lo:hi]
        hits = process.extract(word, self.vocab, scorer=fuzz.ratio, limit=3,
                               score_cutoff=TYPO_CUTOFF)  # fmt: skip
        return [h[0] for h in hits]

    def search(self, query: str, limit: int = 10) -> np.ndarray:
        words = list(dict.fromkeys(search_words(query)))
        if not words:
            return np.array([], dtype=np.int64)
        matched = np.zeros(self.n, dtype=np.int32)
        for w in words:
            expanded = self._expand(w)
            if expanded:
                matched[np.unique(np.concatenate([self.rows[e] for e in expanded]))] += 1
        best = matched.max()
        if best == 0:
            return np.array([], dtype=np.int64)
        cand = np.flatnonzero(matched == best)  # rows matching the most query words
        order = np.argsort(-self.popularity[cand], kind="stable")
        return cand[order[:limit]]


class Recommender:
    BOOK_FIELDS = ["work_id", "title", "author", "year", "image_url", "n_ratings", "avg_rating"]

    def __init__(self, model_path: Path):
        t = time.perf_counter()
        self.path = model_path
        self.version = model_path.name
        self.report = json.loads((model_path / "model_report.json").read_text(encoding="utf-8"))
        self.books = pd.read_parquet(model_path / "books_index.parquet").reset_index(drop=True)
        self.recs = pd.read_parquet(model_path / "recommendations.parquet")
        self.popular = pd.read_parquet(model_path / "popular.parquet")["work_id"].tolist()
        self.row_of = {w: i for i, w in enumerate(self.books["work_id"])}
        self.recs_of = self.recs.groupby("work_id", sort=False).indices
        texts = self.books["title"].fillna("") + " " + self.books["author"].fillna("")
        self.index = WordIndex(texts, self.books["n_ratings"].to_numpy())
        log.info("serving: loaded model %s in %.1f s", self.version, time.perf_counter() - t)

    def book(self, work_id: str) -> dict:
        if work_id not in self.row_of:
            raise UnknownBookError(work_id)
        return self._book_at(self.row_of[work_id])

    def _book_at(self, row: int) -> dict:
        r = self.books.iloc[row]
        out = {f: (None if pd.isna(r[f]) else r[f]) for f in self.BOOK_FIELDS}
        out["year"] = None if out["year"] is None else int(out["year"])
        out["n_ratings"] = int(out["n_ratings"])
        out["avg_rating"] = (
            None if out["avg_rating"] is None else round(float(out["avg_rating"]), 2)
        )
        out["has_recs"] = bool(r["has_recs"])
        return out

    def search(self, query: str, limit: int = 10) -> list[dict]:
        return [self._book_at(int(i)) for i in self.index.search(query, limit)]

    def recommend(self, work_id: str, n: int = 10) -> Recommendations:
        """Neighbours of the book, best first, filled with popular books if fewer than n."""
        book = self.book(work_id)
        items = []
        if work_id in self.recs_of:
            rows = self.recs.iloc[self.recs_of[work_id]].sort_values("rank").head(n)
            for r in rows.itertuples(index=False):
                item = self.book(r.rec_work_id)
                item.update(score=round(float(r.score), 4), co_raters=int(r.co_raters),
                            reason="similar_readers")  # fmt: skip
                items.append(item)
        taken = {work_id, *(i["work_id"] for i in items)}
        for w in self.popular:
            if len(items) >= n:
                break
            if w not in taken:
                items.append({**self.book(w), "score": None, "co_raters": None,
                              "reason": "popular"})  # fmt: skip
        reasons = {i["reason"] for i in items}
        source = reasons.pop() if len(reasons) == 1 else "mixed"
        return Recommendations(book=book, source=source, items=items)
