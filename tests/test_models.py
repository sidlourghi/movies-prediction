import numpy as np
import pytest
from scipy import sparse
from threadpoolctl import threadpool_info

from src.collaborative import (
    als_contributions,
    als_scores,
    als_solve,
    ease_contributions,
    ease_scores,
    fit_ease,
    fit_implicit_als,
    fit_item_knn,
    interaction_matrix,
)
from src.models import (
    COLLABORATIVE,
    FAMILIES,
    content_neighbours,
    fit_model,
    profiles_from_picks,
    profiles_from_ratings,
    score_model,
)

PARAMS = {
    "content": {"tag_weight": 1, "decade_weight": 0.3, "profile": "centered"},
    "svd": {"n_components": 2},
    "pure_svd": {"interactions": "liked", "n_components": 2},
    "item_knn": {"interactions": "liked", "n_neighbors": 3, "shrink": 0},
    "ease": {"interactions": "liked", "reg": 1.0},
    "als": {"n_factors": 2, "confidence": 5, "reg": 0.1},
}


@pytest.fixture
def random_likes():
    dense = np.random.default_rng(0).random((30, 50)) < 0.15
    return sparse.csr_matrix(dense.astype(float))


def test_ease_matches_the_dense_textbook_formula(random_likes):
    dense = random_likes.toarray()
    P = np.linalg.inv(dense.T @ dense + 7.0 * np.eye(50))
    B = -P / np.diag(P)
    np.fill_diagonal(B, 0)
    assert np.allclose(
        ease_scores(fit_ease(random_likes, 7.0), random_likes), dense @ B
    )


def test_ease_contributions_add_up_to_the_score(random_likes):
    model = fit_ease(random_likes, 7.0)
    profile = random_likes[3].toarray().ravel()
    scores = ease_scores(model, profile[None])[0]
    for movie in (0, 17, 49):
        parts = ease_contributions(model, profile, movie)
        assert parts.sum() == pytest.approx(scores[movie])
        assert (parts[profile == 0] == 0).all()


def test_als_solver_matches_direct_ridge_solution(random_likes):
    fixed = np.random.default_rng(1).normal(
        size=(50, 6)
    )  # rows have both fewer and more than 6 likes
    solved = als_solve(random_likes, fixed, confidence=4.0, reg=0.5)
    for row, likes in zip(solved, random_likes.toarray()):
        weights = 1 + 4.0 * likes
        system = (fixed * weights[:, None]).T @ fixed + 0.5 * np.eye(6)
        expected = np.linalg.solve(system, fixed.T @ (weights * likes))
        assert np.allclose(row, expected)


def test_als_solves_use_one_thread(random_likes, monkeypatch):
    """Many tiny solves spread over all cores wait for each other: minutes instead of seconds on a busy PC."""
    threads = set()
    solve = np.linalg.solve

    def recording_solve(*args):
        threads.update(
            lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"
        )
        return solve(*args)

    monkeypatch.setattr(np.linalg, "solve", recording_solve)
    factors = fit_implicit_als(random_likes, n_factors=3, confidence=1, reg=1)
    als_scores(factors, random_likes, confidence=1, reg=1)
    history = random_likes[0].toarray().ravel()
    als_contributions(factors, history, 0, confidence=1, reg=1)
    assert threads == {1}


def test_item_knn_similarity(random_likes):
    similarity = fit_item_knn(random_likes, n_neighbors=5, block_size=7)
    assert similarity.diagonal().sum() == 0
    assert (np.diff(similarity.tocsc().indptr) <= 5).all()
    a, b = random_likes[:, 0].toarray().ravel(), random_likes.toarray()
    cosine = b.T @ a / (np.linalg.norm(b, axis=0) * np.linalg.norm(a))
    column = similarity[:, 0].toarray().ravel()
    neighbours = np.flatnonzero(column)
    assert np.allclose(column[neighbours], cosine[neighbours])
    assert column.max() == pytest.approx(np.delete(cosine, 0).max())


def test_interaction_matrix_kinds(ratings):
    liked = interaction_matrix(ratings, [1, 2, 3, 4, 5, 6], [1], "liked").toarray()
    rated = interaction_matrix(ratings, [1, 2, 3, 4, 5, 6], [1], "rated").toarray()
    assert liked.tolist() == [[1, 1, 0, 0, 0, 0]]
    assert rated.tolist() == [[1, 1, 1, 0, 1, 0]]
    with pytest.raises(ValueError):
        interaction_matrix(ratings, [1], [1], "watched")


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_scores_known_users_and_empty_profiles(family, training_data):
    params = PARAMS.get(family, {})
    fitted = fit_model(family, params, training_data)
    users = profiles_from_ratings(
        training_data.train, training_data.movie_ids, training_data.user_ids
    )
    assert score_model(family, params, fitted, users).shape == (6, 6)
    nobody = profiles_from_picks(sparse.csr_matrix((1, 6)), 3.5)
    assert np.isfinite(score_model(family, params, fitted, nobody)).all()


@pytest.mark.parametrize("family", ["content_v1", "content", *COLLABORATIVE])
def test_a_new_visitor_who_likes_action_gets_the_other_action_movie(
    family, training_data
):
    params = PARAMS.get(family, {})
    fitted = fit_model(family, params, training_data)
    likes_alpha = sparse.csr_matrix(([1.0], ([0], [0])), shape=(1, 6))
    scores = score_model(family, params, fitted, profiles_from_picks(likes_alpha, 3.5))[
        0
    ]
    scores[0] = -np.inf
    assert scores.argmax() == 1


def test_a_dislike_lowers_similar_movies(training_data):
    fitted = fit_model("ease", PARAMS["ease"], training_data)
    likes = sparse.csr_matrix(([1.0], ([0], [0])), shape=(1, 6))
    dislikes = sparse.csr_matrix(([1.0], ([0], [2])), shape=(1, 6))
    neutral = score_model(
        "ease", PARAMS["ease"], fitted, profiles_from_picks(likes, 3.5)
    )
    informed = score_model(
        "ease", PARAMS["ease"], fitted, profiles_from_picks(likes, 3.5, dislikes)
    )
    assert informed[0, 3] < neutral[0, 3]


def test_genres_and_tags_stay_whole_tokens(training_data):
    """ "dark comedy" as a tag on an action movie must not make it look like a comedy."""
    params = {"tag_weight": 1, "decade_weight": 0}
    fitted = fit_model("content", params, training_data)
    similarity = (fitted["vectors"] @ fitted["vectors"].T).toarray()
    assert similarity[0, 2] == 0
    assert content_neighbours(fitted["vectors"], 0, 1).tolist() == [1]


def test_unknown_family_is_an_error(training_data):
    with pytest.raises(ValueError, match="unknown model family"):
        fit_model("oracle", {}, training_data)
