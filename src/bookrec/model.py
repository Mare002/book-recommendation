"""Train: item-item adjusted cosine similarity for all books at once, top N neighbours each.

Output folder data/model/<version>/: recommendations, books_index, popular, model_report.json
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from bookrec.storage import publish, staging_dir

log = logging.getLogger(__name__)


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class Params:
    min_work_ratings: int = 8  # the junior's threshold: works with fewer ratings get no neighbours
    min_user_ratings: int = 2  # a reader of one book carries no co-rating signal
    min_co_raters: int = 3  # neighbours must share at least this many readers
    shrinkage: float = 10.0  # score = cosine * n / (n + shrinkage), n = shared readers
    top_n: int = 20
    popular_prior: int = 20  # Bayesian average: weight of the global mean, in ratings
    popular_min_ratings: int = 8
    popular_top: int = 100

    def version_hash(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:8]


def filter_ratings(ratings: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Keep ratings of works with enough ratings, by users with enough of those ratings."""
    per_work = ratings.groupby("work_id")["user_id"].transform("size")
    r = ratings[per_work >= p.min_work_ratings]
    per_user = r.groupby("user_id")["work_id"].transform("size")
    return r[per_user >= p.min_user_ratings].reset_index(drop=True)


def build_matrix(ratings: pd.DataFrame) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    """User x work matrices: ratings minus the user's mean, and 1 where rated."""
    users, user_idx = np.unique(ratings["user_id"].to_numpy(), return_inverse=True)
    work_ids, work_idx = np.unique(ratings["work_id"].to_numpy(dtype=str), return_inverse=True)
    values = ratings["rating"].to_numpy(dtype=np.float64)
    user_mean = np.bincount(user_idx, weights=values) / np.bincount(user_idx)
    shape = (len(users), len(work_ids))
    centred = sparse.csr_matrix((values - user_mean[user_idx], (user_idx, work_idx)), shape=shape)
    rated = sparse.csr_matrix((np.ones(len(values)), (user_idx, work_idx)), shape=shape)
    return centred, rated, work_ids


def top_neighbours(
    centred: sparse.csr_matrix, rated: sparse.csr_matrix, p: Params, block: int = 1024
) -> pd.DataFrame:
    """Top-N most similar works per work, computed in blocks to limit memory."""
    c = centred.tocsc()
    b = rated.tocsc()
    norms = np.sqrt(np.asarray(c.multiply(c).sum(axis=0)).ravel())
    norms[norms == 0] = np.inf  # a work everyone rated at their own mean: no direction, no sim
    n_works = c.shape[1]
    out = []
    for start in range(0, n_works, block):
        stop = min(start + block, n_works)
        dots = (c[:, start:stop].T @ c).toarray()
        co = (b[:, start:stop].T @ b).toarray()
        score = dots / norms[start:stop, None] / norms[None, :]
        score *= np.divide(co, co + p.shrinkage, out=np.zeros_like(co), where=co > 0)
        rows = np.arange(stop - start)
        score[rows, rows + start] = 0  # never recommend the book itself
        score[co < p.min_co_raters] = 0
        k = min(p.top_n, n_works - 1)
        if k <= 0:
            break
        best = np.argpartition(-score, k - 1, axis=1)[:, :k]
        best_score = np.take_along_axis(score, best, axis=1)
        order = np.argsort(-best_score, axis=1, kind="stable")
        best = np.take_along_axis(best, order, axis=1)
        best_score = np.take_along_axis(best_score, order, axis=1)
        best_co = np.take_along_axis(co, best, axis=1)
        src = np.repeat(np.arange(start, stop), k)
        keep = best_score.ravel() > 0  # only positively related books are recommendations
        out.append(
            pd.DataFrame(
                {
                    "src": src[keep],
                    "dst": best.ravel()[keep],
                    "score": best_score.ravel()[keep].astype(np.float32),
                    "co_raters": best_co.ravel()[keep].astype(np.int32),
                }
            )
        )
    cols = ["src", "dst", "score", "co_raters"]
    nb = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)
    nb["rank"] = nb.groupby("src").cumcount().astype(np.int16) + 1
    return nb


def popular(works: pd.DataFrame, ratings: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Bayesian average: (n * mean + m * global_mean) / (n + m)."""
    stats = ratings.groupby("work_id")["rating"].agg(n="size", mean="mean").reset_index()
    stats = stats[stats["n"] >= p.popular_min_ratings]
    m, global_mean = p.popular_prior, ratings["rating"].mean()
    stats["score"] = (stats["n"] * stats["mean"] + m * global_mean) / (stats["n"] + m)
    top = stats.nlargest(p.popular_top, "score").reset_index(drop=True)
    top["rank"] = np.arange(1, len(top) + 1, dtype=np.int16)
    return top[["rank", "work_id", "score", "n"]].astype({"score": np.float32})


def train(works: pd.DataFrame, ratings: pd.DataFrame, p: Params) -> dict[str, pd.DataFrame]:
    """Everything the API needs, as tables keyed by output file name."""
    r = filter_ratings(ratings, p)
    log.info("train: %s ratings, %s users, %s works after filters", f"{len(r):,}",
             f"{r['user_id'].nunique():,}", f"{r['work_id'].nunique():,}")  # fmt: skip
    centred, rated, work_ids = build_matrix(r)
    nb = top_neighbours(centred, rated, p)
    recs = pd.DataFrame(
        {
            "work_id": work_ids[nb["src"].to_numpy(dtype=np.int64)],
            "rank": nb["rank"].to_numpy(),
            "rec_work_id": work_ids[nb["dst"].to_numpy(dtype=np.int64)],
            "score": nb["score"].to_numpy(),
            "co_raters": nb["co_raters"].to_numpy(),
        }
    )
    index = works[["work_id", "title", "author", "year", "image_url", "n_ratings", "avg_rating"]]
    index = index.assign(has_recs=index["work_id"].isin(set(recs["work_id"])))
    return {
        "recommendations": recs,
        "books_index": index.reset_index(drop=True),
        "popular": popular(works, ratings, p),
    }


def check_outputs(tables: dict[str, pd.DataFrame], p: Params) -> list[str]:
    """Problems that must block publishing. Empty list = fine."""
    recs, index, pop = tables["recommendations"], tables["books_index"], tables["popular"]
    known = set(index["work_id"])
    problems = []
    if recs.empty:
        problems.append("no recommendations at all")
    if (recs["work_id"] == recs["rec_work_id"]).any():
        problems.append("a work recommends itself")
    if not set(recs["work_id"]).union(recs["rec_work_id"]) <= known:
        problems.append("recommendation refers to an unknown work")
    if not recs["score"].between(0, 1, inclusive="right").all():
        problems.append("score outside (0, 1]")
    if (recs["co_raters"] < p.min_co_raters).any():
        problems.append("neighbour below min_co_raters")
    if recs.duplicated(["work_id", "rank"]).any() or (recs["rank"] > p.top_n).any():
        problems.append("ranks not unique or above top_n")
    if pop.empty or not set(pop["work_id"]) <= known:
        problems.append("popular list empty or refers to an unknown work")
    if index["work_id"].duplicated().any():
        problems.append("duplicate work_id in books_index")
    return problems


def run_train(clean_run: Path, model_parent: Path, p: Params | None = None) -> Path:
    """Train on one clean run, publish data/model/<clean run>-<params hash>/ and LATEST."""
    p = p or Params()
    version = f"{clean_run.name}-{p.version_hash()}"  # same data + same params = same version
    works = pd.read_parquet(clean_run / "works.parquet")
    ratings = pd.read_parquet(clean_run / "ratings_explicit.parquet")
    tables = train(works, ratings, p)

    recs = tables["recommendations"]
    eligible = (works["n_ratings"] >= p.min_work_ratings).sum()
    report = {
        "version": version,
        "clean_run": str(clean_run),
        "params": asdict(p),
        "works_total": len(works),
        "works_eligible": int(eligible),
        "works_with_recs": int(recs["work_id"].nunique()),
        "works_with_full_top_n": int((recs.groupby("work_id").size() == p.top_n).sum()),
        "recommendation_rows": len(recs),
        "median_co_raters": float(recs["co_raters"].median()) if len(recs) else 0.0,
    }
    problems = check_outputs(tables, p)
    report["problems"] = problems

    with staging_dir(model_parent, version) as tmp:
        for name, df in tables.items():
            df.to_parquet(tmp / f"{name}.parquet", index=False)
        (tmp / "model_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if problems:
            raise ModelError("model checks failed: " + "; ".join(problems))
        out = publish(tmp, model_parent / version)

    log.info("train: %s of %s eligible works have recommendations (%s with a full top %s)",
             f"{report['works_with_recs']:,}", f"{eligible:,}",
             f"{report['works_with_full_top_n']:,}", p.top_n)  # fmt: skip
    log.info("train: published %s", out)
    return out
