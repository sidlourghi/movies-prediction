"""Ways to combine several score matrices into one ranking. Seen movies are always left out first, so a
movie that can never be recommended does not influence the scale or the ranks of the ones that can."""

import numpy as np

NOT_RANKED = np.inf


def rank_matrix(scores, seen_mask, depth: int = 200) -> np.ndarray:
    """Rank (1 = best) of every unseen movie within each user's top `depth`, NOT_RANKED elsewhere."""
    masked = np.where(seen_mask, -np.inf, scores)
    depth = min(depth, masked.shape[1])
    top = np.argpartition(-masked, depth - 1, axis=1)[:, :depth]
    top_scores = np.take_along_axis(masked, top, axis=1)
    order = np.argsort(-top_scores, axis=1, kind="stable")
    top = np.take_along_axis(top, order, axis=1)
    ranks = np.full(masked.shape, NOT_RANKED)
    np.put_along_axis(ranks, top, np.arange(1, depth + 1, dtype=float)[None, :], axis=1)
    ranks[seen_mask] = NOT_RANKED
    return ranks


def reciprocal_rank_fusion(
    score_matrices, seen_mask, rrf_k: int = 60, depth: int = 200
):
    """Sum of 1 / (rrf_k + rank) over the models (Cormack et al. 2009). Ignores score scales entirely."""
    return sum(
        1.0 / (rrf_k + rank_matrix(scores, seen_mask, depth))
        for scores in score_matrices
    )


def standardize_unseen(scores, seen_mask) -> np.ndarray:
    """Per user z-score over unseen movies. Puts models with very different spreads on one scale."""
    scores = np.asarray(scores, dtype=float)
    unseen = ~seen_mask
    n_unseen = np.maximum(unseen.sum(axis=1, keepdims=True), 1)
    mean = (scores * unseen).sum(axis=1, keepdims=True) / n_unseen
    centered = scores - mean
    std = np.sqrt((centered**2 * unseen).sum(axis=1, keepdims=True) / n_unseen)
    std[std < 1e-12] = 1.0
    return centered / std


def weighted_fusion(main_scores, side_scores, side_weight, seen_mask) -> np.ndarray:
    """(1 - w) * main + w * side on standardised scores. side_weight: one number, or one per user."""
    weight = np.broadcast_to(
        np.asarray(side_weight, dtype=float).reshape(-1, 1), (len(main_scores), 1)
    )
    return (1 - weight) * standardize_unseen(main_scores, seen_mask) + (
        weight * standardize_unseen(side_scores, seen_mask)
    )


def adaptive_side_weight(n_likes, c: float) -> np.ndarray:
    """Weight c / (n_likes + c): lean on the side model for new users, on the main one as likes add up."""
    return c / (np.asarray(n_likes, dtype=float) + c)


def rerank_candidates(
    main_scores, side_scores, seen_mask, n_candidates: int, side_weight: float
):
    """Two stages: the main model picks n_candidates per user, a blend re-orders only those."""
    ranks = rank_matrix(main_scores, seen_mask, depth=n_candidates)
    blended = weighted_fusion(main_scores, side_scores, side_weight, seen_mask)
    return np.where(ranks == NOT_RANKED, -np.inf, blended)
