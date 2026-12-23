"""Download MovieLens, load it, build the time-based per-user split, save to data/processed/."""

import argparse
import hashlib
import io
import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests
import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
RAW_DIR = PROJECT_ROOT / CONFIG["paths"]["raw_dir"]
PROCESSED_DIR = PROJECT_ROOT / CONFIG["paths"]["processed_dir"]
RAW_FILES = ("ratings.csv", "movies.csv", "tags.csv", "links.csv")


class DatasetError(RuntimeError):
    """The dataset is missing, could not be downloaded, or is not the expected version."""


def dataset_available(raw_dir: Path = RAW_DIR) -> bool:
    return all((raw_dir / name).is_file() for name in RAW_FILES)


def download_dataset(raw_dir: Path = RAW_DIR) -> None:
    """Download the zip over verified HTTPS, check its SHA-256, extract only the files we use.

    The checksum matters because GroupLens calls this dataset "latest": if they ever replace it, every
    number in results/ would silently stop being reproducible. Better to fail loudly.
    """
    url = CONFIG["dataset"]["url"]
    logger.info("downloading %s", url)
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.RequestException as error:
        raise DatasetError(f"could not download {url}: {error}") from error
    extract_dataset(response.content, CONFIG["dataset"]["sha256"], raw_dir)


def extract_dataset(content: bytes, expected_sha256: str, raw_dir: Path) -> None:
    digest = hashlib.sha256(content).hexdigest()
    if digest != expected_sha256:
        raise DatasetError(
            f"unexpected dataset checksum {digest}; the published results were produced with "
            f"{expected_sha256}"
        )
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for name in RAW_FILES:
            # fixed member names, so nothing in the archive can choose where it is written
            (raw_dir / name).write_bytes(archive.read(f"ml-latest-small/{name}"))


def load_ratings(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "ratings.csv")


def load_movies(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "movies.csv")


def load_tags(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "tags.csv")


def load_links(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """IMDb / TMDB ids per movie. IMDb ids need their leading zeros, so they are read as text."""
    return pd.read_csv(
        raw_dir / "links.csv", dtype={"imdbId": "string", "tmdbId": "Int64"}
    )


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


def training_tags(
    tags: pd.DataFrame, train: pd.DataFrame, held_out: pd.DataFrame
) -> pd.DataFrame:
    """Only the tags that were knowable at training time.

    Tags carry timestamps too. A tag a user wrote after their last train rating, or on one of their own
    held-out movies, tells the content model about the very interactions it is evaluated on. Both go.
    """
    last_train_time = train.groupby("userId").timestamp.max()
    in_time = tags.timestamp <= tags.userId.map(last_train_time)
    held_out_pairs = pd.MultiIndex.from_frame(held_out[["userId", "movieId"]])
    on_held_out = pd.MultiIndex.from_frame(tags[["userId", "movieId"]]).isin(
        held_out_pairs
    )
    return tags[in_time & ~on_held_out]


def global_time_split(
    ratings: pd.DataFrame, train_share: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One calendar cut-off for everybody: ratings up to it are train, everything later is held out.

    Stricter than time_split, where user A's train ratings may be newer than user B's test ratings.
    """
    cutoff = ratings.timestamp.quantile(train_share)
    return ratings[ratings.timestamp <= cutoff], ratings[ratings.timestamp > cutoff]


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="fetch the dataset if it is missing"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.download and not dataset_available():
        download_dataset()
    if not dataset_available():
        raise SystemExit("Dataset not found. Run: python -m src.data --download")

    ratings = load_ratings()
    train, val, test = time_split(ratings)
    save_splits(train, val, test)
    print(
        f"train: {len(train)}  val: {len(val)}  test: {len(test)}  users: {ratings.userId.nunique()}"
    )


if __name__ == "__main__":
    main()
