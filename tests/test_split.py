import pandas as pd

from src.data import time_split


def _toy_ratings() -> pd.DataFrame:
    # user 1: 12 ratings, timestamps 0..11 (in random csv order, split must sort first)
    # user 2: 10 ratings, timestamps 100..109
    rows = []
    for ts in [5, 0, 3, 11, 7, 2, 9, 4, 1, 10, 6, 8]:
        rows.append({"userId": 1, "movieId": ts, "rating": 4.0, "timestamp": ts})
    for ts in range(100, 110):
        rows.append({"userId": 2, "movieId": ts, "rating": 3.0, "timestamp": ts})
    return pd.DataFrame(rows)


def test_no_overlap_between_splits():
    train, val, test = time_split(_toy_ratings())
    train_keys = set(zip(train.userId, train.movieId))
    val_keys = set(zip(val.userId, val.movieId))
    test_keys = set(zip(test.userId, test.movieId))
    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(test_keys)
    assert val_keys.isdisjoint(test_keys)


def test_time_order_per_user():
    train, val, test = time_split(_toy_ratings())
    for user_id in (1, 2):
        user_train = train[train.userId == user_id]
        user_val = val[val.userId == user_id]
        user_test = test[test.userId == user_id]
        if len(user_train) and len(user_val):
            assert user_train.timestamp.max() <= user_val.timestamp.min()
        if len(user_val) and len(user_test):
            assert user_val.timestamp.max() <= user_test.timestamp.min()


def test_split_sizes():
    train, val, test = time_split(_toy_ratings())
    # user 1 has 12 ratings: 5 test, 5 val, 2 train
    assert len(test[test.userId == 1]) == 5
    assert len(val[val.userId == 1]) == 5
    assert len(train[train.userId == 1]) == 2
    # user 2 has 10 ratings: 5 test, 5 val, 0 train
    assert len(test[test.userId == 2]) == 5
    assert len(val[val.userId == 2]) == 5
    assert len(train[train.userId == 2]) == 0
