"""The fitted models behind the app: build once, save to disk, answer for one visitor at a time.

The evaluation fits on train only. The app fits the same frozen configurations on every rating, because at
serving time there is nothing left to hold out and more data can only help the visitor. No metric is ever
computed from these fits; the numbers shown in the app are read from results/experiments/.
"""

import hashlib
import json
import logging
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.data import CONFIG, PROCESSED_DIR, PROJECT_ROOT, RAW_DIR
from src.models import (
    TrainingData,
    content_neighbours,
    explain_score,
    fit_model,
    fuse,
    profiles_from_picks,
    score_model,
)
from src.recommenders import top_k_recommendations

logger = logging.getLogger(__name__)

ENGINE_FILE = PROCESSED_DIR / "engine.npz"
CONFIG_FILE = (
    PROJECT_ROOT
    / CONFIG["paths"]["results_dir"]
    / "experiments"
    / "selected_config.json"
)
ENGINE_VERSION = 1  # raise when the fitted arrays change meaning
APP_MODELS = ("popularity", "content", "svd", "pure_svd", "item_knn", "ease", "als")


@dataclass(frozen=True)
class Engine:
    movie_ids: np.ndarray
    n_likes: np.ndarray
    global_mean: float
    configs: dict
    fitted: dict[str, dict]
    position: dict[int, int] = field(init=False, repr=False)

    def __post_init__(self):
        lookup = {int(movie_id): i for i, movie_id in enumerate(self.movie_ids)}
        object.__setattr__(self, "position", lookup)

    @property
    def deployed(self) -> str:
        return self.configs["selection"]["deployed"]

    @property
    def models(self) -> list[str]:
        return [*self.fitted, "hybrid"]


@dataclass(frozen=True)
class Reason:
    movie_id: int
    share: float  # of everything that speaks for the recommendation


@dataclass(frozen=True)
class Recommendation:
    movie_id: int
    reasons: tuple[Reason, ...] = ()


@dataclass(frozen=True)
class RecommendationList:
    items: tuple[Recommendation, ...]
    model: str  # the model that really produced the list, which can be a fallback
    is_fallback: bool = False


def load_configs(path: Path = CONFIG_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_engine(
    ratings: pd.DataFrame, movies: pd.DataFrame, tags: pd.DataFrame, configs: dict
) -> Engine:
    movie_ids = sorted(movies.movieId.unique())
    data = TrainingData(
        ratings, movies, tags, movie_ids, sorted(ratings.userId.unique())
    )
    fitted = {}
    for name in APP_MODELS:
        logger.info("fitting %s", name)
        arrays = fit_model(name, configs["models"][name], data)
        # float32 before first use, so a freshly built engine and a reloaded one rank identically
        fitted[name] = {key: value.astype(np.float32) for key, value in arrays.items()}
    likes = ratings[
        ratings.rating >= CONFIG["relevant_threshold"]
    ].movieId.value_counts()
    return Engine(
        movie_ids=np.asarray(movie_ids),
        n_likes=likes.reindex(movie_ids).fillna(0).to_numpy(dtype=np.int64),
        global_mean=float(ratings.rating.mean()),
        configs=configs,
        fitted=fitted,
    )


# --- persistence ---------------------------------------------------------------------------------------


def data_fingerprint(raw_dir: Path = RAW_DIR, config_file: Path = CONFIG_FILE) -> str:
    """Changes whenever the data, the frozen configuration or the array layout does."""
    digest = hashlib.sha256(f"engine-{ENGINE_VERSION}".encode())
    for path in (
        *(raw_dir / name for name in ("ratings.csv", "movies.csv", "tags.csv")),
        config_file,
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save_engine(engine: Engine, path: Path, fingerprint: str) -> None:
    """Plain arrays and JSON in one .npz. No pickle, so loading a file can never run code."""
    header = {
        "fingerprint": fingerprint,
        "configs": engine.configs,
        "global_mean": engine.global_mean,
    }
    arrays = {
        "header": np.array(json.dumps(header)),
        "movie_ids": engine.movie_ids,
        "n_likes": engine.n_likes,
    }
    for model, parts in engine.fitted.items():
        for name, value in parts.items():
            key = f"{model}.{name}"
            if sparse.issparse(value):
                value = value.tocsr()
                arrays[f"{key}.data"] = value.data
                arrays[f"{key}.indices"] = value.indices
                arrays[f"{key}.indptr"] = value.indptr
                arrays[f"{key}.shape"] = np.array(value.shape)
            else:
                arrays[f"{key}.dense"] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)  # atomic: another process never sees half a file


def load_engine(path: Path, fingerprint: str) -> Engine | None:
    """The saved engine, or None if there is none, it is damaged, or it was built from something else."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            header = json.loads(str(archive["header"]))
            if header["fingerprint"] != fingerprint:
                logger.info("saved engine is out of date")
                return None
            fitted: dict[str, dict] = {}
            for key in archive.files:
                if key.count(".") != 2:
                    continue
                model, name, kind = key.split(".")
                if kind == "dense":
                    fitted.setdefault(model, {})[name] = archive[key]
                elif kind == "data":
                    prefix = f"{model}.{name}"
                    fitted.setdefault(model, {})[name] = sparse.csr_matrix(
                        tuple(
                            archive[f"{prefix}.{p}"]
                            for p in ("data", "indices", "indptr")
                        ),
                        shape=tuple(archive[f"{prefix}.shape"]),
                    )
            return Engine(
                movie_ids=archive["movie_ids"],
                n_likes=archive["n_likes"],
                global_mean=header["global_mean"],
                configs=header["configs"],
                fitted=fitted,
            )
    except FileNotFoundError:
        return None
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        logger.warning("saved engine is unreadable, rebuilding: %s", error)
        return None


def load_or_build_engine(ratings, movies, tags, path: Path = ENGINE_FILE) -> Engine:
    fingerprint = data_fingerprint()
    engine = load_engine(path, fingerprint)
    if engine is None:
        engine = build_engine(ratings, movies, tags, load_configs())
        try:
            save_engine(engine, path, fingerprint)
        except OSError as error:
            logger.warning("engine not saved, it will be rebuilt next time: %s", error)
    return engine


# --- serving -------------------------------------------------------------------------------------------


def _indicator(engine: Engine, movie_ids) -> sparse.csr_matrix:
    columns = sorted({engine.position[m] for m in movie_ids if m in engine.position})
    return sparse.csr_matrix(
        (np.ones(len(columns)), (np.zeros(len(columns), dtype=int), columns)),
        shape=(1, len(engine.movie_ids)),
    )


def _score(engine: Engine, model: str, profiles, seen_mask) -> np.ndarray:
    if model == "hybrid":
        params = engine.configs["hybrid"]
        parts = {m: _score(engine, m, profiles, seen_mask) for m in params["members"]}
        return fuse(params, parts, profiles, seen_mask)
    return score_model(
        model, engine.configs["models"][model], engine.fitted[model], profiles
    )


def recommend(
    engine: Engine,
    likes,
    dislikes=(),
    model: str | None = None,
    n: int = CONFIG["top_k"],
    allowed=None,
) -> RecommendationList:
    """Top n for one visitor. Movies they already judged are never recommended.

    allowed: optional collection of movie ids to choose from (a genre, for example).
    Without likes every model falls back to popularity. With likes nobody in MovieLens shares, the
    collaborative models have nothing to go on, so the movies' content decides.
    """
    requested = model or engine.deployed
    if requested not in engine.models:
        raise ValueError(f"unknown model {requested!r}")
    liked = _indicator(engine, likes)
    disliked = _indicator(engine, set(dislikes) - set(likes))
    seen_mask = (liked + disliked).toarray() > 0
    if allowed is not None:
        seen_mask |= ~np.isin(engine.movie_ids, list(allowed))[None, :]
    profiles = profiles_from_picks(liked, engine.global_mean, disliked)

    used = requested if liked.nnz else "popularity"
    scores = _score(engine, used, profiles, seen_mask)
    if used not in ("popularity", "content") and not _has_signal(engine, liked):
        used = "content"
        scores = _score(engine, used, profiles, seen_mask)

    ranked = top_k_recommendations(scores, engine.movie_ids, [0], seen_mask, k=n)[0]
    items = tuple(Recommendation(m, explain(engine, used, profiles, m)) for m in ranked)
    return RecommendationList(items, model=used, is_fallback=used != requested)


def _has_signal(engine: Engine, liked) -> bool:
    return bool(engine.n_likes[liked.indices].sum())


def explain(engine: Engine, model: str, profiles, movie_id: int, n: int = 3):
    """The likes that speak for this movie, strongest first, from the model's own arithmetic."""
    if model == "hybrid":
        model = engine.configs["hybrid"]["members"][0]
    parts = explain_score(
        model,
        engine.configs["models"][model],
        engine.fitted[model],
        profiles,
        engine.position[movie_id],
    )
    total = parts[parts > 0].sum()
    if total <= 0:
        return ()
    strongest = np.argsort(-parts, kind="stable")[:n]
    return tuple(
        Reason(int(engine.movie_ids[i]), float(parts[i] / total))
        for i in strongest
        if parts[i] > 0
    )


def similar_movies(engine: Engine, movie_id: int, n: int = 6) -> list[int]:
    """Movies liked by the same people, topped up with the closest content if there are too few."""
    movie = engine.position[movie_id]
    fans_too = engine.fitted["item_knn"]["similarity"][:, [movie]].toarray().ravel()
    order = np.argsort(-fans_too, kind="stable")[:n]
    picked = [int(i) for i in order if fans_too[i] > 0]
    vectors = engine.fitted["content"]["vectors"]
    for i in content_neighbours(vectors, movie, 2 * n, tie_break=engine.n_likes):
        if len(picked) >= n:
            break
        if int(i) not in picked:
            picked.append(int(i))
    return [int(engine.movie_ids[i]) for i in picked]


def explain_movie(engine: Engine, movie_id: int, likes, dislikes=()) -> Recommendation:
    """What the deployed model holds in favour of any movie, recommended or not. A movie the visitor
    already likes is explained by their other likes."""
    others = [m for m in likes if m != movie_id]
    liked, disliked = _indicator(engine, others), _indicator(engine, dislikes)
    profiles = profiles_from_picks(liked, engine.global_mean, disliked)
    return Recommendation(
        movie_id, explain(engine, engine.deployed, profiles, movie_id)
    )
