import numpy as np
import pytest
from scipy import sparse

from src.engine import (
    build_engine,
    explain_movie,
    load_engine,
    recommend,
    save_engine,
    similar_movies,
)


@pytest.fixture
def engine(ratings, movies, tags, engine_configs):
    return build_engine(ratings, movies, tags, engine_configs)


def _ids(found):
    return [item.movie_id for item in found.items]


def test_likes_bring_movies_from_the_same_taste(engine):
    assert _ids(recommend(engine, [1]))[0] == 2  # the other action film
    assert _ids(recommend(engine, [3]))[0] == 4  # the other comedy


def test_judged_movies_never_come_back(engine):
    for model in engine.models:
        found = _ids(recommend(engine, [1], [3], model=model))
        assert found and not {1, 3} & set(found), model
        assert len(found) == len(set(found)), model


def test_reloaded_engine_gives_identical_answers(engine, tmp_path):
    path = tmp_path / "engine.npz"
    save_engine(engine, path, "abc")
    loaded = load_engine(path, "abc")
    for name, arrays in engine.fitted.items():
        for key, value in arrays.items():
            other = loaded.fitted[name][key]
            if sparse.issparse(value):
                value, other = value.toarray(), other.toarray()
            assert np.array_equal(value, other), f"{name}.{key}"
    for model in engine.models:
        assert recommend(engine, [1, 3], model=model) == recommend(
            loaded, [1, 3], model=model
        )
    assert not list(tmp_path.glob("*.tmp*"))


def test_missing_damaged_or_outdated_files_are_not_used(engine, tmp_path):
    path = tmp_path / "engine.npz"
    assert load_engine(path, "abc") is None
    save_engine(engine, path, "abc")
    assert load_engine(path, "something else") is None
    path.write_bytes(path.read_bytes()[:500])
    assert load_engine(path, "abc") is None
    path.write_text("not an archive")
    assert load_engine(path, "abc") is None


def test_without_likes_everybody_gets_popularity(engine):
    found = recommend(engine, [])
    assert found.model == "popularity" and found.is_fallback
    assert all(not item.reasons for item in found.items)


def test_a_like_nobody_shares_falls_back_to_content(engine):
    # movie 5 was rated by everyone and liked by no one: collaborative models know nothing about it
    found = recommend(engine, [5])
    assert found.model == "content" and found.is_fallback
    assert _ids(found)[0] == 4  # the other romance


def test_unknown_movies_are_ignored_and_unknown_models_refused(engine):
    assert _ids(recommend(engine, [1, 999_999])) == _ids(recommend(engine, [1]))
    with pytest.raises(ValueError, match="unknown model"):
        recommend(engine, [1], model="magic")


def test_allowed_restricts_the_answer(engine):
    assert set(_ids(recommend(engine, [1], allowed=[3, 4]))) == {3, 4}


def test_reasons_are_the_visitors_own_likes_and_never_exceed_the_whole(engine):
    for item in recommend(engine, [1, 3], [5]).items:
        assert {r.movie_id for r in item.reasons} <= {1, 3}
        assert sum(r.share for r in item.reasons) <= 1 + 1e-6
        assert all(r.share > 0 for r in item.reasons)


def test_a_liked_movie_is_explained_by_the_other_likes(engine):
    explanation = explain_movie(engine, 2, [1, 2])
    assert [reason.movie_id for reason in explanation.reasons] == [1]
    assert explain_movie(engine, 2, [2]).reasons == ()


def test_similar_movies_exclude_the_movie_itself(engine):
    for movie_id in (1, 6):  # 6 has no ratings and no genres
        found = similar_movies(engine, movie_id, 3)
        assert movie_id not in found and len(found) == len(set(found)) == 3
    assert similar_movies(engine, 1, 1) == [2]
