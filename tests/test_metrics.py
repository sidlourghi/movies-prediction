import pandas as pd

from src.evaluate import coverage, precision_recall_at_k, relevant_movies_per_user


def test_precision_recall_known_case():
    # user 1: 3 of the 10 recommended are relevant, out of 5 relevant total -> precision 0.3, recall 0.6
    # user 2: no relevant held-out movies -> skipped
    recommendations = {
        1: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        2: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    }
    relevant_per_user = {
        1: {1, 2, 3, 100, 101},  # 1, 2, 3 are in the recommendations: 3 hits
        2: set(),
    }
    result = precision_recall_at_k(recommendations, relevant_per_user, k=10)
    assert result["precision_at_k"] == 0.3
    assert result["recall_at_k"] == 0.6
    assert result["n_users_evaluated"] == 1
    assert result["n_users_skipped"] == 1


def test_precision_recall_perfect_and_zero():
    recommendations = {1: [1, 2, 3], 2: [4, 5, 6]}
    relevant_per_user = {1: {1, 2, 3}, 2: {7, 8}}
    result = precision_recall_at_k(recommendations, relevant_per_user, k=3)
    # user 1: 3/3 hits -> precision 1.0, recall 1.0 ; user 2: 0 hits -> precision 0, recall 0
    assert result["precision_at_k"] == 0.5
    assert result["recall_at_k"] == 0.5
    assert result["n_users_skipped"] == 0


def test_coverage():
    recommendations = {1: [1, 2], 2: [2, 3]}
    # 3 distinct movies recommended (1, 2, 3) out of 5 candidate movies
    assert coverage(recommendations, movie_ids=[1, 2, 3, 4, 5]) == 3 / 5


def test_relevant_movies_per_user():
    eval_df = pd.DataFrame(
        {
            "userId": [1, 1, 2],
            "movieId": [10, 20, 30],
            "rating": [
                5.0,
                3.0,
                4.5,
            ],  # user 1's rating of movie 20 is below the 4.0 threshold
        }
    )
    relevant = relevant_movies_per_user(eval_df, user_ids=[1, 2, 3])
    assert relevant[1] == {10}
    assert relevant[2] == {30}
    assert relevant[3] == set()
