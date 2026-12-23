import pandas as pd
import pytest

from src.models import TrainingData


@pytest.fixture
def movies() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "movieId": [1, 2, 3, 4, 5, 6],
            "title": [
                "Alpha (1994)",
                "Matrix, The (1999)",
                "Beta (1999)",
                "Gamma (2010)",
                "Emma (1996)",
                "Emma (1996)",  # MovieLens really has two of these
            ],
            "genres": [
                "Action|Sci-Fi",
                "Action|Sci-Fi",
                "Comedy",
                "Comedy|Romance",
                "Romance",
                "(no genres listed)",
            ],
        }
    )


@pytest.fixture
def ratings() -> pd.DataFrame:
    """Users 1-3 like action (1, 2), users 4-6 like comedy (3, 4); everyone dislikes 5; 6 is unrated."""
    rows = []
    for user in (1, 2, 3):
        rows += [(user, 1, 5.0), (user, 2, 4.5), (user, 5, 1.0)]
    for user in (4, 5, 6):
        rows += [(user, 3, 5.0), (user, 4, 4.0), (user, 5, 1.5)]
    rows.append((1, 3, 2.0))
    frame = pd.DataFrame(rows, columns=["userId", "movieId", "rating"])
    frame["timestamp"] = range(100, 100 + len(frame))
    return frame


@pytest.fixture
def tags() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "userId": [1, 4, 4],
            "movieId": [1, 3, 4],
            "tag": ["Dark Comedy", "funny", "Funny"],
            "timestamp": [100, 109, 110],
        }
    )


@pytest.fixture
def training_data(ratings, movies, tags) -> TrainingData:
    return TrainingData(
        train=ratings,
        movies=movies,
        tags=tags,
        movie_ids=[1, 2, 3, 4, 5, 6],
        user_ids=[1, 2, 3, 4, 5, 6],
    )


@pytest.fixture
def engine_configs() -> dict:
    """The real layout of selected_config.json with settings small enough for six movies."""
    return {
        "models": {
            "popularity": {},
            "content": {"tag_weight": 0, "decade_weight": 0.3, "profile": "liked"},
            "svd": {"n_components": 2},
            "pure_svd": {"interactions": "liked", "n_components": 2},
            "item_knn": {"interactions": "liked", "n_neighbors": 3, "shrink": 0},
            "ease": {"interactions": "liked", "reg": 1.0},
            "als": {"n_factors": 2, "confidence": 5, "reg": 0.1},
        },
        "hybrid": {
            "method": "weighted",
            "members": ["ease", "content"],
            "side_weight": 0.02,
        },
        "selection": {"deployed": "ease"},
    }
