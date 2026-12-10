"""Load MovieLens ratings/movies/tags, build the time-based per-user split, save to data/processed/."""

from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text())
RAW_DIR = PROJECT_ROOT / CONFIG["paths"]["raw_dir"]
PROCESSED_DIR = PROJECT_ROOT / CONFIG["paths"]["processed_dir"]


def load_ratings(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "ratings.csv")


def load_movies(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "movies.csv")


def load_tags(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "tags.csv")


def time_split(
    ratings: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per user, sorted by time: last 5 ratings -> test, the 5 before -> validation, rest -> train."""
    sorted_ratings = ratings.sort_values(["userId", "timestamp", "movieId"])
    # position counted from the most recent rating (0 = most recent)
    rank_from_end = sorted_ratings.groupby("userId").cumcount(ascending=False)
    test = sorted_ratings[rank_from_end < 5]
    val = sorted_ratings[(rank_from_end >= 5) & (rank_from_end < 10)]
    train = sorted_ratings[rank_from_end >= 10]
    return train, val, test


def save_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    out_dir: Path = PROCESSED_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)


def main() -> None:
    ratings = load_ratings()
    train, val, test = time_split(ratings)
    save_splits(train, val, test)
    print(
        f"train: {len(train)}  val: {len(val)}  test: {len(test)}  users: {ratings.userId.nunique()}"
    )


if __name__ == "__main__":
    main()
