import numpy as np
import pytest

from src.evaluate import build_seen_mask
from src.fusion import (
    adaptive_side_weight,
    rank_matrix,
    reciprocal_rank_fusion,
    rerank_candidates,
    standardize_unseen,
    weighted_fusion,
)
from src.recommenders import top_k_recommendations

NOTHING_SEEN = np.zeros((1, 5), dtype=bool)


def test_top_k_orders_by_score_and_excludes_seen():
    scores = np.array([[0.9, 0.8, 0.7, 0.6]])
    seen = np.array([[True, False, False, False]])
    assert top_k_recommendations(scores, [10, 20, 30, 40], [1], seen, k=2) == {
        1: [20, 30]
    }


def test_top_k_never_pads_with_seen_movies():
    seen = np.array([[True, True, True, False]])
    recs = top_k_recommendations(np.ones((1, 4)), [10, 20, 30, 40], [1], seen, k=3)
    assert recs == {1: [40]}


def test_ties_are_reproducible_and_do_not_favour_low_movie_ids():
    ids = list(range(1000))
    seen = np.zeros((1, 1000), dtype=bool)
    first = top_k_recommendations(np.zeros((1, 1000)), ids, [1], seen, k=10)[1]
    # differences far below any real signal must not change the order either
    noise = np.random.default_rng(0).normal(scale=1e-13, size=(1, 1000))
    second = top_k_recommendations(noise, ids, [1], seen, k=10)[1]
    assert first == second
    assert first != ids[:10]
    assert np.mean(first) > 100


def test_seen_mask_ignores_unknown_users_and_movies(ratings):
    mask = build_seen_mask(ratings, [1, 3], [1, 4])
    assert mask.tolist() == [[True, True], [False, True]]


def test_rank_matrix_skips_seen_movies():
    seen = np.array([[True, False, False, False, False]])
    ranks = rank_matrix(np.array([[9.0, 1.0, 3.0, 2.0, 0.0]]), seen, depth=3)
    assert ranks.tolist() == [[np.inf, 3.0, 1.0, 2.0, np.inf]]


def test_rrf_matches_hand_calculation():
    a = np.array([[5.0, 4.0, 3.0, 2.0, 1.0]])
    b = np.array([[1.0, 5.0, 4.0, 3.0, 2.0]])
    fused = reciprocal_rank_fusion([a, b], NOTHING_SEEN, rrf_k=60)
    assert fused[0, 0] == pytest.approx(1 / 61 + 1 / 65)
    assert fused[0, 1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0].argmax() == 1


def test_standardize_uses_unseen_movies_only():
    seen = np.array([[True, False, False, False, False]])
    scores = np.array([[1000.0, 1.0, 2.0, 3.0, 4.0]])
    z = standardize_unseen(scores, seen)[0, 1:]
    assert z.mean() == pytest.approx(0)
    assert z.std() == pytest.approx(1)


def test_weighted_fusion_endpoints_are_the_two_models():
    main = np.array([[1.0, 5.0, 2.0, 4.0, 3.0]])
    side = -main
    assert weighted_fusion(main, side, 0.0, NOTHING_SEEN)[0].argmax() == 1
    assert weighted_fusion(main, side, 1.0, NOTHING_SEEN)[0].argmax() == 0


def test_adaptive_weight_falls_as_likes_grow():
    weights = adaptive_side_weight([0, 5, 95], c=5)
    assert weights.tolist() == [1.0, 0.5, 0.05]


def test_rerank_cannot_promote_a_movie_outside_the_candidates():
    main = np.array([[5.0, 4.0, 3.0, 2.0, 1.0]])
    side = np.array([[0.0, 0.0, 1.0, 0.0, 100.0]])
    result = rerank_candidates(
        main, side, NOTHING_SEEN, n_candidates=3, side_weight=1.0
    )
    assert result[0].argmax() == 2
    assert np.isneginf(result[0, 3:]).all()
