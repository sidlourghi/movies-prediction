import hashlib
import io
import zipfile

import pandas as pd
import pytest
import requests

from src import data
from src.data import (
    RAW_FILES,
    DatasetError,
    dataset_available,
    download_dataset,
    extract_dataset,
    global_time_split,
    load_links,
    training_tags,
)


def _archive(extra: dict | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in RAW_FILES:
            archive.writestr(
                f"ml-latest-small/{name}",
                "movieId,imdbId,tmdbId\n1,0114709,862\n2,0113497,\n",
            )
        for name, text in (extra or {}).items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_extract_writes_only_the_expected_files(tmp_path):
    content = _archive({"../evil.txt": "x", "ml-latest-small/README.txt": "y"})
    target = tmp_path / "raw"
    extract_dataset(content, hashlib.sha256(content).hexdigest(), target)
    assert dataset_available(target)
    assert {p.name for p in tmp_path.rglob("*") if p.is_file()} == set(RAW_FILES)


def test_extract_rejects_a_different_dataset_version(tmp_path):
    with pytest.raises(DatasetError, match="checksum"):
        extract_dataset(_archive(), "0" * 64, tmp_path)
    assert not dataset_available(tmp_path)


def test_download_failure_is_reported_as_dataset_error(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise requests.ConnectionError("no network")

    monkeypatch.setattr(data.requests, "get", offline)
    with pytest.raises(DatasetError, match="could not download"):
        download_dataset(tmp_path)


def test_links_keep_leading_zeros_and_missing_ids(tmp_path):
    content = _archive()
    extract_dataset(content, hashlib.sha256(content).hexdigest(), tmp_path)
    links = load_links(tmp_path).set_index("movieId")
    assert links.imdbId[1] == "0114709"
    assert links.tmdbId[1] == 862
    assert pd.isna(links.tmdbId[2])


def test_training_tags_drops_everything_from_the_future():
    train = pd.DataFrame(
        {"userId": [1, 1], "movieId": [10, 11], "rating": 4.0, "timestamp": [5, 9]}
    )
    held_out = pd.DataFrame(
        {"userId": [1], "movieId": [12], "rating": 5.0, "timestamp": [20]}
    )
    tags = pd.DataFrame(
        [
            (1, 10, "kept", 6),
            (1, 10, "written after the last train rating", 15),
            (1, 12, "early, but on a held-out movie", 7),
            (2, 10, "user without any train rating", 1),
        ],
        columns=["userId", "movieId", "tag", "timestamp"],
    )
    assert training_tags(tags, train, held_out).tag.tolist() == ["kept"]


def test_global_split_has_no_train_rating_newer_than_a_held_out_one(ratings):
    train, later = global_time_split(ratings, 0.8)
    assert len(train) + len(later) == len(ratings)
    assert train.timestamp.max() < later.timestamp.min()
