import json

import pandas as pd
import pytest

from src import experiments
from src.data import time_split


@pytest.fixture
def toy_dataset(monkeypatch, movies, tags):
    """12 ratings per user, so each has 2 train, 5 validation and 5 test ratings."""
    rows = [
        (user, movie, 4.0, 1000 * user + movie)
        for user in (1, 2, 3)
        for movie in range(1, 13)
    ]
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    monkeypatch.setattr(experiments, "load_ratings", lambda: ratings)
    monkeypatch.setattr(experiments, "load_movies", lambda: movies)
    monkeypatch.setattr(experiments, "load_tags", lambda: tags)
    return time_split(ratings)


def _pairs(frame):
    return set(zip(frame.userId, frame.movieId))


def test_tuning_data_contains_no_test_rating(toy_dataset):
    train, val, test = toy_dataset
    data = experiments.load_validation_data()
    visible = _pairs(data.training.train) | _pairs(data.seen) | _pairs(data.held_out)
    assert visible == _pairs(train) | _pairs(val)
    assert visible.isdisjoint(_pairs(test))


def test_final_models_train_on_train_only_and_never_recommend_validation(toy_dataset):
    train, val, test = toy_dataset
    data = experiments.load_test_data()
    assert _pairs(data.training.train) == _pairs(train)
    assert _pairs(data.seen) == _pairs(train) | _pairs(val)
    assert _pairs(data.held_out) == _pairs(test)


def test_final_refuses_a_config_changed_after_the_test_run(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "OUT_DIR", tmp_path)
    monkeypatch.setattr(experiments, "FROZEN_CONFIG", tmp_path / "selected_config.json")
    with pytest.raises(SystemExit, match="No frozen config"):
        experiments.final()
    (tmp_path / "selected_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "test_run.json").write_text(
        json.dumps({"config_fingerprint": "something-else"}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="already used"):
        experiments.final()


def test_a_challenger_must_win_clearly():
    incumbent = pd.Series([0.1, 0.2, 0.3, 0.4] * 50)
    noise = pd.Series([0.05, -0.05] * 100)
    clear_win = experiments.choose("ease", "hybrid", incumbent + 0.1, incumbent)
    lucky_win = experiments.choose("ease", "hybrid", incumbent + noise, incumbent)
    assert clear_win["selected"] == "hybrid"
    assert lucky_win["selected"] == "ease"
