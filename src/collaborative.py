"""Collaborative models that learn from which movies people liked, not from predicting star ratings.

SVD in recommenders.py reconstructs ratings, but the evaluation asks a different question: which movies
belong in a top 10? The models here work on a 0/1 user x movie matrix instead. Each one can also score a
"profile" row it was not fitted on, which is how the app serves a visitor who is not in MovieLens.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits

from src.data import CONFIG

RELEVANT_THRESHOLD = CONFIG["relevant_threshold"]


def interaction_matrix(
    train: pd.DataFrame, movie_ids, user_ids, interactions: str = "liked"
) -> sparse.csr_matrix:
    """0/1 user x movie matrix. "liked": rating >= threshold. "rated": any rating, however low."""
    if interactions not in ("liked", "rated"):
        raise ValueError(
            f"interactions must be 'liked' or 'rated', got {interactions!r}"
        )
    if interactions == "liked":
        train = train[train.rating >= RELEVANT_THRESHOLD]
    movie_pos = pd.Series(range(len(movie_ids)), index=movie_ids)
    user_pos = pd.Series(range(len(user_ids)), index=user_ids)
    train = train[
        train.movieId.isin(movie_pos.index) & train.userId.isin(user_pos.index)
    ]
    positions = (user_pos.loc[train.userId].values, movie_pos.loc[train.movieId].values)
    return sparse.csr_matrix(
        (np.ones(len(train)), positions), shape=(len(user_ids), len(movie_ids))
    )


# --- PureSVD on 0/1 data -------------------------------------------------------------------------------


def fit_pure_svd(X, n_components: int, seed: int = CONFIG["seed"]) -> np.ndarray:
    """Movie factors, shape (n_components, n_movies). Scores for any profile x are x @ V.T @ V."""
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    svd.fit(X)
    return svd.components_


def pure_svd_scores(components: np.ndarray, profiles) -> np.ndarray:
    return np.asarray(profiles @ components.T) @ components


# --- Item-item nearest neighbours ----------------------------------------------------------------------


def fit_item_knn(
    X, n_neighbors: int, shrink: float = 0.0, block_size: int = 1000
) -> sparse.csr_matrix:
    """Movie x movie similarity, keeping each movie's n_neighbors most similar others.

    Cosine between the sets of people who liked each movie. `shrink` is added to the denominator so that two
    obscure movies sharing their single fan do not count as a perfect match.
    """
    n_movies = X.shape[1]
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
    X_by_movie = X.T.tocsr()
    rows, cols, values = [], [], []
    for start in range(0, n_movies, block_size):
        block = np.arange(start, min(start + block_size, n_movies))
        overlap = (X_by_movie[block] @ X).toarray()
        similarity = overlap / (np.outer(norms[block], norms) + shrink + 1e-12)
        similarity[np.arange(len(block)), block] = (
            0.0  # a movie is not its own neighbour
        )
        keep = min(n_neighbors, n_movies - 1)
        top = np.argpartition(-similarity, keep - 1, axis=1)[:, :keep]
        top_values = np.take_along_axis(similarity, top, axis=1)
        positive = top_values > 0
        rows.append(np.repeat(block, positive.sum(axis=1)))
        cols.append(top[positive])
        values.append(top_values[positive])
    return sparse.csr_matrix(
        (np.concatenate(values), (np.concatenate(cols), np.concatenate(rows))),
        shape=(n_movies, n_movies),
    )


def item_knn_scores(similarity, profiles) -> np.ndarray:
    """Score of movie j = summed similarity between j and the profile movies among j's neighbours."""
    scores = profiles @ similarity
    return scores.toarray() if sparse.issparse(scores) else np.asarray(scores)


# --- EASE ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EaseModel:
    """EASE (Steck 2019): the linear item-item model B, with zero diagonal, minimising
    ||X - XB||^2 + reg * ||B||^2. Closed form: P = (X'X + reg*I)^-1, B_ij = -P_ij / P_jj.

    P is movies x movies: 9,500^2 numbers, about 700 MB. With only 610 users it never has to be built,
    because the Woodbury identity gives P = (I - X' K X) / reg with K = (XX' + reg*I)^-1, users x users.
    """

    X: sparse.csr_matrix
    K: np.ndarray
    P_diag: np.ndarray
    reg: float


def fit_ease(X, reg: float) -> EaseModel:
    if reg <= 0:
        raise ValueError("reg must be positive")
    gram = (X @ X.T).toarray()
    K = np.linalg.inv(gram + reg * np.eye(gram.shape[0]))
    KX = (X.T @ K).T  # users x movies
    P_diag = (1.0 - np.asarray(X.multiply(KX).sum(axis=0)).ravel()) / reg
    return EaseModel(X=X.tocsr(), K=K, P_diag=P_diag, reg=reg)


def ease_scores(model: EaseModel, profiles) -> np.ndarray:
    """profiles @ B, computed without B. The zero diagonal means a movie never recommends itself."""
    dense = profiles.toarray() if sparse.issparse(profiles) else np.asarray(profiles)
    through_users = (model.X @ dense.T).T @ model.K
    profile_P = (dense - (model.X.T @ through_users.T).T) / model.reg
    return dense - profile_P / model.P_diag


def ease_contributions(model: EaseModel, profile: np.ndarray, movie: int) -> np.ndarray:
    """How much each profile movie adds to the score of `movie`. Sums exactly to the EASE score, so the
    app's "because you liked..." is the model's real reasoning and not a story added afterwards."""
    column = np.asarray(model.X[:, [movie]].todense()).ravel()
    P_column = -(model.X.T @ (model.K @ column)) / model.reg
    weights = -P_column / model.P_diag[movie]
    weights[movie] = 0.0
    return profile * weights


# --- Implicit-feedback ALS -----------------------------------------------------------------------------


def fit_implicit_als(
    X,
    n_factors: int,
    confidence: float,
    reg: float,
    n_iterations: int = 10,
    seed: int = CONFIG["seed"],
) -> np.ndarray:
    """Weighted matrix factorisation (Hu, Koren & Volinsky 2008). Returns movie factors.

    Every empty cell counts as a weak "no" with weight 1, every like as a "yes" with weight 1 + confidence.
    """
    rng = np.random.default_rng(seed)
    movie_factors = rng.normal(scale=0.01, size=(X.shape[1], n_factors))
    X, X_by_movie = X.tocsr(), X.T.tocsr()
    for _ in range(n_iterations):
        user_factors = als_solve(X, movie_factors, confidence, reg)
        movie_factors = als_solve(X_by_movie, user_factors, confidence, reg)
    return movie_factors


@threadpool_limits.wrap(limits=1, user_api="blas")
def als_solve(rows, fixed: np.ndarray, confidence: float, reg: float) -> np.ndarray:
    """Best factor for each row of a 0/1 matrix while the other side stays fixed (one ridge problem each).

    With L the fixed factors of a row's m likes and A = fixed'fixed + reg*I, the solution is
    (A + c L'L)^-1 (1 + c) L'1. Most movies have only a few likes, so for m <= n_factors it is much cheaper
    to solve the equivalent m x m system, and rows with the same m can be solved together.

    One thread on purpose. These are thousands of tiny solves, and spreading each one over all cores makes the
    cores wait for each other: with other programs running, 5 seconds became more than a minute.
    """
    n_factors = fixed.shape[1]
    A = fixed.T @ fixed + reg * np.eye(n_factors)
    fixed_A_inv = np.linalg.solve(A, fixed.T).T
    n_likes = np.diff(rows.indptr)
    solved = np.zeros((rows.shape[0], n_factors))
    for m in np.unique(n_likes[n_likes > 0]):
        same_size = np.flatnonzero(n_likes == m)
        for start in range(0, len(same_size), 1000):
            batch = same_size[start : start + 1000]
            items = rows.indices[rows.indptr[batch][:, None] + np.arange(m)]
            L = fixed[items]  # (batch, m, n_factors)
            if m <= n_factors:
                L_A_inv = fixed_A_inv[items]
                system = np.eye(m) + confidence * L_A_inv @ L.transpose(0, 2, 1)
                weights = np.linalg.solve(system, np.ones((len(batch), m, 1)))
                solution = L_A_inv.transpose(0, 2, 1) @ weights
            else:
                system = A + confidence * L.transpose(0, 2, 1) @ L
                solution = np.linalg.solve(system, L.sum(axis=1)[:, :, None])
            solved[batch] = (1 + confidence) * solution[:, :, 0]
    return solved


def als_scores(movie_factors, profiles, confidence: float, reg: float) -> np.ndarray:
    profiles = sparse.csr_matrix(profiles)
    return als_solve(profiles, movie_factors, confidence, reg) @ movie_factors.T


@threadpool_limits.wrap(limits=1, user_api="blas")
def als_contributions(
    movie_factors, history, movie: int, confidence: float, reg: float
) -> np.ndarray:
    """How much each liked movie adds to the score of `movie`. The parts sum to the score."""
    history = np.maximum(history, 0)
    liked = movie_factors[history > 0]
    system = movie_factors.T @ movie_factors + reg * np.eye(movie_factors.shape[1])
    system += confidence * liked.T @ liked
    weights = np.linalg.solve(system, movie_factors[movie])
    return (1 + confidence) * history * (movie_factors @ weights)
