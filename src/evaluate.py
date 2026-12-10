"""Precision@k, Recall@k, catalog coverage, and run_evaluation to tie scores to a held-out split."""

import numpy as np
import pandas as pd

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


def precision_recall_at_k(
    recommendations: dict, relevant_per_user: dict, k: int = CONFIG["top_k"]
) -> dict:
    """Mean Precision@k and Recall@k over users who have at least one relevant held-out movie."""
    precisions, recalls = [], []
    n_skipped = 0
    for user_id, relevant in relevant_per_user.items():
        if not relevant:
            n_skipped += 1
            continue
        recs = recommendations[user_id][:k]
        hits = len(set(recs) & relevant)
        precisions.append(hits / k)
        recalls.append(hits / len(relevant))
    return {
        "precision_at_k": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "n_users_evaluated": len(precisions),
        "n_users_skipped": n_skipped,
    }


def coverage(recommendations: dict, movie_ids) -> float:
    """Share of candidate movies that were recommended to at least one user."""
    recommended = set()
    for recs in recommendations.values():
        recommended.update(recs)
    return len(recommended) / len(movie_ids)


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
