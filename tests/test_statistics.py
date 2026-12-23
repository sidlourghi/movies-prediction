import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    beyond_accuracy_metrics,
    bootstrap_mean_ci,
    genre_vectors,
    holm_adjust,
    paired_permutation_pvalue,
    per_user_metrics,
)


def test_rank_metrics_by_hand():
    # hits at ranks 1 and 3; three relevant movies, so the best list has hits at 1, 2, 3
    result = per_user_metrics({1: ["a", "x", "b", "y"]}, {1: {"a", "b", "c"}}, k=4).loc[
        1
    ]
    ideal = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert result.precision_at_k == 0.5
    assert result.recall_at_k == pytest.approx(2 / 3)
    assert result.ndcg_at_k == pytest.approx((1 + 1 / np.log2(4)) / ideal)
    assert result.map_at_k == pytest.approx((1 / 1 + 2 / 3) / 3)


def test_rank_metrics_reward_early_hits():
    early = per_user_metrics({1: ["a", "x", "y"]}, {1: {"a"}}, k=3).loc[1]
    late = per_user_metrics({1: ["x", "y", "a"]}, {1: {"a"}}, k=3).loc[1]
    assert early.ndcg_at_k == early.map_at_k == 1.0
    assert late.ndcg_at_k == 0.5
    assert early.precision_at_k == late.precision_at_k


def test_short_lists_and_users_without_relevant_movies():
    result = per_user_metrics(
        {1: ["a"], 2: ["a"], 3: []}, {1: {"a"}, 2: set(), 3: {"z"}}, k=10
    )
    assert result.index.tolist() == [1, 3]
    assert result.precision_at_k.tolist() == [0.1, 0.0]


def test_beyond_accuracy(movies):
    train = pd.DataFrame(
        {"userId": [1, 2, 3, 1], "movieId": [1, 1, 1, 3], "rating": 4.0}
    )
    ids = [1, 2, 3, 4]
    genres = genre_vectors(movies, ids)
    same_genre = beyond_accuracy_metrics({1: [1, 2]}, ids, train, genres)
    mixed = beyond_accuracy_metrics({1: [1, 3]}, ids, train, genres)
    assert same_genre["diversity"] == pytest.approx(0)
    assert mixed["diversity"] == pytest.approx(1)
    assert mixed["coverage"] == 0.5
    assert mixed["avg_popularity"] == 2.0
    assert mixed["head_share"] == 0.5  # movie 1 alone holds over half of the ratings
    assert same_genre["novelty"] == pytest.approx(
        (0 + 2) / 2
    )  # log2(4/4) and log2(4/1)


def test_bootstrap_interval_covers_the_mean_and_is_reproducible():
    values = np.random.default_rng(0).normal(5, 1, 400)
    low, high = bootstrap_mean_ci(values, 2000)
    assert low < values.mean() < high
    assert high - low == pytest.approx(2 * 1.96 / 20, rel=0.15)
    assert (low, high) == bootstrap_mean_ci(values, 2000)


def test_permutation_test_separates_signal_from_noise():
    rng = np.random.default_rng(0)
    assert paired_permutation_pvalue(rng.normal(0.5, 1, 200), 2000) < 0.01
    assert paired_permutation_pvalue(np.tile([1.0, -1.0], 50), 2000) > 0.9
    assert paired_permutation_pvalue(np.zeros(10), 2000) == 1.0


def test_holm_adjustment_by_hand():
    assert holm_adjust([0.04, 0.01, 0.03]).tolist() == pytest.approx([0.06, 0.03, 0.06])
    assert holm_adjust([0.9, 0.8]).tolist() == [1.0, 1.0]
