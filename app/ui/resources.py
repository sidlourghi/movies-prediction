"""Things that are slow to make and the same for every visitor. Built once per server process."""

import os

import pandas as pd
import streamlit as st

from src.catalog import all_genres, build_catalog, picker_labels
from src.data import (
    CONFIG,
    PROJECT_ROOT,
    load_links,
    load_movies,
    load_ratings,
    load_tags,
)
from src.engine import Engine, load_or_build_engine
from src.i18n.exchange import ExchangeRateService
from src.metadata import MetadataService

RESULTS_DIR = PROJECT_ROOT / CONFIG["paths"]["results_dir"] / "experiments"


@st.cache_resource(show_spinner=False)
def get_catalog() -> pd.DataFrame:
    return build_catalog(load_movies(), load_ratings(), load_links())


@st.cache_resource(show_spinner=False)
def get_genres() -> list[str]:
    return all_genres(get_catalog())


@st.cache_resource(show_spinner=False)
def get_labels() -> dict[int, str]:
    """Movie id -> text for the search boxes, most liked first."""
    catalog = get_catalog().sort_values("n_likes", ascending=False, kind="stable")
    return picker_labels(catalog).to_dict()


@st.cache_resource(show_spinner=False)
def get_engine() -> Engine:
    return load_or_build_engine(load_ratings(), load_movies(), load_tags())


@st.cache_resource(show_spinner=False)
def get_exchange_rates() -> ExchangeRateService:
    return ExchangeRateService()


@st.cache_resource(show_spinner=False)
def get_metadata() -> MetadataService:
    return MetadataService(tmdb_key=_tmdb_key())


def _tmdb_key() -> str | None:
    """Environment variable first, then .streamlit/secrets.toml (git-ignored). Missing is normal."""
    if key := os.environ.get("TMDB_API_KEY"):
        return key
    try:
        return st.secrets.get("TMDB_API_KEY")
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def get_results(name: str) -> pd.DataFrame:
    """One results table written by src/experiments.py. The app never computes a metric itself."""
    return pd.read_csv(RESULTS_DIR / f"{name}.csv")
