"""Top-k accuracy, beyond-accuracy metrics and paired statistics, all computed per user first."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src.data import CONFIG
from src.recommenders import top_k_recommendations

RELEVANT_THRESHOLD = CONFIG["relevant_threshold"]


def relevant_movies_per_user(eval_df: pd.DataFrame, user_ids) -> dict:
    """movieId set of held-out movies rated >= RELEVANT_THRESHOLD, per user. Empty set if none."""
    relevant = eval_df[eval_df.rating >= RELEVANT_THRESHOLD]
    grouped = relevant.groupby("userId").movieId.apply(set)
    return {user_id: grouped.get(user_id, set()) for user_id in user_ids}


def build_seen_mask(seen_df: pd.DataFrame, movie_ids, user_ids):
    """Boolean (n_users, n_movies) array, True where that user already rated that movie in seen_df."""
    movie_pos = pd.Series(range(len(movie_ids)), index=movie_ids)
    user_pos = pd.Series(range(len(user_ids)), index=user_ids)
    seen_df = seen_df[
        seen_df.movieId.isin(movie_pos.index) & seen_df.userId.isin(user_pos.index)
    ]
    rows = user_pos.loc[seen_df.userId].values
    cols = movie_pos.loc[seen_df.movieId].values
    mask = np.zeros((len(user_ids), len(movie_ids)), dtype=bool)
    mask[rows, cols] = True
    return mask


def per_user_metrics(
    recommendations: dict, relevant_per_user: dict, k: int = CONFIG["top_k"]
) -> pd.DataFrame:
    """One row per user who has at least one relevant held-out movie. Relevance is yes/no.

    ndcg_at_k: a hit at rank r is worth 1/log2(r + 1), divided by the best total this user allows.
    map_at_k (column holds each user's average precision): precision at every hit's rank, averaged over
    min(number of relevant movies, k).
    """
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    rows = {}
    for user_id, relevant in relevant_per_user.items():
        if not relevant:
            continue
        hits = np.zeros(k)
        for rank, movie_id in enumerate(recommendations[user_id][:k]):
            hits[rank] = movie_id in relevant
        best_possible = min(len(relevant), k)
        precision_at_rank = np.cumsum(hits) / np.arange(1, k + 1)
        rows[user_id] = {
            "precision_at_k": hits.sum() / k,
            "recall_at_k": hits.sum() / len(relevant),
            "ndcg_at_k": (hits @ discounts) / discounts[:best_possible].sum(),
            "map_at_k": (precision_at_rank @ hits) / best_possible,
        }
    columns = ["precision_at_k", "recall_at_k", "ndcg_at_k", "map_at_k"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns).astype(float)


def precision_recall_at_k(
    recommendations: dict, relevant_per_user: dict, k: int = CONFIG["top_k"]
) -> dict:
    """Mean Precision@k and Recall@k over users who have at least one relevant held-out movie."""
    per_user = per_user_metrics(recommendations, relevant_per_user, k)
    return {
        "precision_at_k": float(per_user.precision_at_k.mean())
        if len(per_user)
        else 0.0,
        "recall_at_k": float(per_user.recall_at_k.mean()) if len(per_user) else 0.0,
        "n_users_evaluated": len(per_user),
        "n_users_skipped": len(relevant_per_user) - len(per_user),
    }


def coverage(recommendations: dict, movie_ids) -> float:
    """Share of candidate movies that were recommended to at least one user."""
    recommended = set()
    for recs in recommendations.values():
        recommended.update(recs)
    return len(recommended) / len(movie_ids)


def genre_vectors(movies: pd.DataFrame, movie_ids) -> np.ndarray:
    """0/1 genre vectors, L2-normalised. Used only to measure diversity, never as a model input."""
    genres = movies.set_index("movieId").genres.reindex(movie_ids).fillna("")
    return normalize(genres.str.get_dummies("|").to_numpy(dtype=float))


def beyond_accuracy_metrics(
    recommendations: dict, movie_ids, train: pd.DataFrame, genres: np.ndarray
) -> dict:
    """What the lists look like, whether or not they contain hits.

    diversity: mean over users of 1 - average genre cosine between two movies of the same list.
    novelty: mean of -log2(share of train users who rated the movie). One bit more = half as well known.
    avg_popularity: mean number of train ratings of a recommended movie.
    head_share: share of recommendations taken by the most-rated movies that together hold half of all
    train ratings.
    """
    movie_pos = {movie_id: i for i, movie_id in enumerate(movie_ids)}
    counts = train.movieId.value_counts().reindex(movie_ids).fillna(0).to_numpy()
    n_users = train.userId.nunique()
    self_information = -np.log2((counts + 1) / (n_users + 1))
    by_popularity = np.argsort(-counts, kind="stable")
    n_head = np.searchsorted(np.cumsum(counts[by_popularity]), counts.sum() / 2) + 1
    is_head = np.zeros(len(counts), dtype=bool)
    is_head[by_popularity[:n_head]] = True

    diversities, recommended = [], []
    for recs in recommendations.values():
        positions = [movie_pos[m] for m in recs]
        recommended.extend(positions)
        if len(positions) > 1:
            similarity = genres[positions] @ genres[positions].T
            pairs = np.triu_indices(len(positions), k=1)
            diversities.append(1.0 - similarity[pairs].mean())
    return {
        "coverage": coverage(recommendations, movie_ids),
        "diversity": float(np.mean(diversities)),
        "novelty": float(self_information[recommended].mean()),
        "avg_popularity": float(counts[recommended].mean()),
        "head_share": float(is_head[recommended].mean()),
    }


def run_evaluation(
    scores,
    movie_ids,
    user_ids,
    seen_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    k: int = CONFIG["top_k"],
):
    """scores: (n_users, n_movies) array aligned to movie_ids/user_ids. seen_df: ratings to exclude from recs."""
    seen_mask = build_seen_mask(seen_df, movie_ids, user_ids)
    recommendations = top_k_recommendations(scores, movie_ids, user_ids, seen_mask, k=k)
    relevant = relevant_movies_per_user(eval_df, user_ids)
    metrics = precision_recall_at_k(recommendations, relevant, k=k)
    metrics["coverage"] = coverage(recommendations, movie_ids)
    return metrics, recommendations


def bootstrap_mean_ci(
    values, n_samples: int, seed: int = CONFIG["seed"], level: float = 0.95
) -> tuple[float, float]:
    """Percentile interval of the mean, resampling users with replacement."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_samples)
    for start in range(0, n_samples, 1000):
        size = (min(1000, n_samples - start), len(values))
        sample = rng.integers(0, len(values), size=size)
        means[start : start + size[0]] = values[sample].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def paired_permutation_pvalue(
    differences, n_samples: int, seed: int = CONFIG["seed"]
) -> float:
    """Two-sided test that the mean per-user difference is zero. If two models were interchangeable, the
    sign of each user's difference would be a coin flip, so flip them and see how often chance does as well."""
    differences = np.asarray(differences, dtype=float)
    differences = differences[differences != 0]  # a flipped zero is still zero
    if len(differences) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    observed = abs(differences.sum())
    at_least_as_large = 0
    for start in range(0, n_samples, 1000):
        size = (min(1000, n_samples - start), len(differences))
        signs = rng.choice([-1.0, 1.0], size=size)
        at_least_as_large += int(
            (np.abs(signs @ differences) >= observed - 1e-12).sum()
        )
    return (at_least_as_large + 1) / (n_samples + 1)


def holm_adjust(p_values) -> np.ndarray:
    """Holm correction: comparing many models against one baseline finds "winners" by luck alone."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    factors = len(p_values) - np.arange(len(p_values))
    adjusted = np.minimum(np.maximum.accumulate(p_values[order] * factors), 1.0)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result
