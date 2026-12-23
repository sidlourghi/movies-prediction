"""One way to fit and score every recommender, shared by the experiments and the app.

fit_model returns a plain dict of arrays (so it can be saved without pickle) and score_model turns those
arrays plus some user profiles into scores. Because the app calls the same two functions as the evaluation,
the model behind the interface is the model behind the published numbers.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

from src import collaborative as cf
from src import fusion
from src.data import CONFIG
from src.recommenders import (
    build_movie_text,
    centered_ratings,
    fit_content_vectors,
    fit_structured_content_vectors,
    popularity_scores,
)

COLLABORATIVE = ("svd", "pure_svd", "item_knn", "ease", "als")
FAMILIES = ("popularity", "content_v1", "content", *COLLABORATIVE)


@dataclass(frozen=True)
class TrainingData:
    train: pd.DataFrame
    movies: pd.DataFrame
    tags: pd.DataFrame
    movie_ids: list
    user_ids: list


@dataclass(frozen=True)
class Profiles:
    """What is known about some users, one row each, in the three forms the models need."""

    liked: sparse.csr_matrix  # 1 where rating >= threshold
    rated: sparse.csr_matrix  # 1 where rated at all
    centered: sparse.csr_matrix  # rating minus the user's mean


def profiles_from_ratings(train: pd.DataFrame, movie_ids, user_ids) -> Profiles:
    return Profiles(
        liked=cf.interaction_matrix(train, movie_ids, user_ids, "liked"),
        rated=cf.interaction_matrix(train, movie_ids, user_ids, "rated"),
        centered=centered_ratings(train, movie_ids, user_ids),
    )


def profiles_from_picks(
    liked: sparse.csr_matrix,
    global_mean: float,
    disliked: sparse.csr_matrix | None = None,
) -> Profiles:
    """New visitors only say like or dislike. A like becomes a 5-star rating around the global mean, a
    dislike the mirror image of it, because a visitor has no rating history to compute a mean from."""
    signed = liked if disliked is None else sparse.csr_matrix(liked - disliked)
    return Profiles(liked=signed, rated=signed, centered=signed * (5.0 - global_mean))


def fit_model(family: str, params: dict, data: TrainingData) -> dict:
    movie_ids, user_ids, train = data.movie_ids, data.user_ids, data.train
    if family == "popularity":
        return {"scores": popularity_scores(train, movie_ids)}
    if family == "content_v1":
        text = build_movie_text(data.movies, data.tags)
        return {"vectors": fit_content_vectors(text, movie_ids)[1].tocsr()}
    if family == "content":
        weights = {k: params[k] for k in ("tag_weight", "decade_weight")}
        vectors = fit_structured_content_vectors(
            data.movies, data.tags, movie_ids, **weights
        )
        return {"vectors": vectors}
    if family == "svd":
        svd = TruncatedSVD(
            n_components=params["n_components"], random_state=CONFIG["seed"]
        )
        svd.fit(centered_ratings(train, movie_ids, user_ids))
        return {"components": svd.components_}

    X = cf.interaction_matrix(
        train, movie_ids, user_ids, params.get("interactions", "liked")
    )
    if family == "pure_svd":
        return {"components": cf.fit_pure_svd(X, params["n_components"])}
    if family == "item_knn":
        return {
            "similarity": cf.fit_item_knn(X, params["n_neighbors"], params["shrink"])
        }
    if family == "ease":
        model = cf.fit_ease(X, params["reg"])
        return {"X": model.X, "K": model.K, "P_diag": model.P_diag}
    if family == "als":
        factors = cf.fit_implicit_als(
            X, params["n_factors"], params["confidence"], params["reg"]
        )
        return {"movie_factors": factors}
    raise ValueError(f"unknown model family {family!r}")


def score_model(
    family: str, params: dict, fitted: dict, profiles: Profiles
) -> np.ndarray:
    """(n_profiles, n_movies) scores. Only their order within a row is meaningful."""
    if family == "popularity":
        return np.tile(fitted["scores"], (profiles.liked.shape[0], 1))
    if family in ("content_v1", "content"):
        use_centered = params.get("profile", "liked") == "centered"
        taste = profiles.centered if use_centered else profiles.liked
        return cosine_similarity(taste @ fitted["vectors"], fitted["vectors"])
    if family == "svd":
        return cf.pure_svd_scores(fitted["components"], profiles.centered)

    history = (
        profiles.liked
        if params.get("interactions", "liked") == "liked"
        else profiles.rated
    )
    if family == "pure_svd":
        return cf.pure_svd_scores(fitted["components"], history)
    if family == "item_knn":
        return cf.item_knn_scores(fitted["similarity"], history)
    if family == "ease":
        return cf.ease_scores(ease_model(params, fitted), history)
    if family == "als":
        positive = history.maximum(0)  # the ALS objective has no notion of a dislike
        return cf.als_scores(
            fitted["movie_factors"], positive, params["confidence"], params["reg"]
        )
    raise ValueError(f"unknown model family {family!r}")


def explain_score(
    family: str, params: dict, fitted: dict, profiles: Profiles, movie: int
) -> np.ndarray:
    """How much each movie in a one-row profile adds to the score of `movie`.

    All these models are linear in the profile once it is fixed, so the parts sum to the real score (to a
    multiple of it for content, whose cosine divides by the profile's length). Popularity ignores the
    profile, so its answer is all zeros.
    """
    n_movies = profiles.liked.shape[1]
    if family == "popularity":
        return np.zeros(n_movies)
    if family == "svd":
        V = fitted["components"]
        return profiles.centered.toarray().ravel() * (V[:, movie] @ V)
    if family in ("content_v1", "content"):
        use_centered = params.get("profile", "liked") == "centered"
        taste = profiles.centered if use_centered else profiles.liked
        vectors = fitted["vectors"]
        similarity = (vectors @ vectors[movie].T).toarray().ravel()
        return taste.toarray().ravel() * similarity

    uses_likes = params.get("interactions", "liked") == "liked"
    history = (profiles.liked if uses_likes else profiles.rated).toarray().ravel()
    if family == "pure_svd":
        V = fitted["components"]
        return history * (V[:, movie] @ V)
    if family == "item_knn":
        return history * fitted["similarity"][:, [movie]].toarray().ravel()
    if family == "ease":
        return cf.ease_contributions(ease_model(params, fitted), history, movie)
    if family == "als":
        return cf.als_contributions(
            fitted["movie_factors"],
            history,
            movie,
            params["confidence"],
            params["reg"],
        )
    raise ValueError(f"unknown model family {family!r}")


def ease_model(params: dict, fitted: dict) -> cf.EaseModel:
    return cf.EaseModel(fitted["X"], fitted["K"], fitted["P_diag"], params["reg"])


def fuse(params: dict, scores: dict, profiles: Profiles, seen_mask) -> np.ndarray:
    """Combine per-family score matrices. params["members"][0] is the main model, [1] the side model."""
    members = [scores[name] for name in params["members"]]
    method = params["method"]
    if method == "rrf":
        return fusion.reciprocal_rank_fusion(members, seen_mask, params["rrf_k"])
    main, side = members[0], members[1]
    if method == "weighted":
        return fusion.weighted_fusion(main, side, params["side_weight"], seen_mask)
    if method == "adaptive":
        n_likes = np.asarray((profiles.liked > 0).sum(axis=1)).ravel()
        weight = fusion.adaptive_side_weight(n_likes, params["c"])
        return fusion.weighted_fusion(main, side, weight, seen_mask)
    if method == "rerank":
        return fusion.rerank_candidates(
            main, side, seen_mask, params["n_candidates"], params["side_weight"]
        )
    raise ValueError(f"unknown fusion method {method!r}")


def content_neighbours(vectors, movie: int, n: int, tie_break=None) -> np.ndarray:
    """Positions of the n movies with the most similar content, best first, excluding the movie itself.
    Many movies share exactly the same genres; tie_break (higher is better) decides between those."""
    similarity = (vectors @ vectors[movie].T).toarray().ravel()
    similarity[movie] = -np.inf
    tie_break = np.zeros(len(similarity)) if tie_break is None else tie_break
    return np.lexsort((-np.asarray(tie_break), -np.round(similarity, 6)))[:n]
