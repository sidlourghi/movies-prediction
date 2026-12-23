"""The movie list as people browse it: readable titles, years, genres, rating statistics, search."""

import re

import numpy as np
import pandas as pd

from src.data import CONFIG
from src.text import fold

NO_GENRES = "(no genres listed)"
PRIOR_RATINGS = 20  # a movie's average is pulled towards the global mean as if it had this many ratings

_YEAR = re.compile(r"\s*\((\d{4})(?:\s*[-–]\s*\d{0,4})?\)\s*$")
_ALTERNATIVES = re.compile(r"^(.+?)\s+\((.+)\)$")
_ARTICLE = re.compile(
    r"^(.*), (The|An?|Les?|La|L'|Une?|Il|Lo|Gli|I|El|Los|Las|Das|Der|Die|Ein|Eine|Den|Det|De|O|Os|As|Uma?)$",
    re.IGNORECASE,
)
SORT_OPTIONS = ("popular", "rating", "newest", "oldest", "title")


def move_article(title: str) -> str:
    """MovieLens files "Matrix, The" under M. People read "The Matrix"."""
    match = _ARTICLE.match(title.strip())
    if not match:
        return title.strip()
    name, article = match.groups()
    return f"{article}{name}" if article.endswith("'") else f"{article} {name}"


def parse_title(raw: str) -> tuple[str, str | None, int | None]:
    """ "City of Lost Children, The (Cité des enfants perdus, La) (1995)" ->
    ("The City of Lost Children", "La Cité des enfants perdus", 1995)."""
    raw = raw.strip()
    year = _YEAR.search(raw)
    name = _YEAR.sub("", raw) if year else raw
    alternative = None
    match = _ALTERNATIVES.match(name)
    if match:
        name, inside = match.groups()
        inside = inside.split(") (")[-1]
        alternative = move_article(
            re.sub(r"^a\.?k\.?a\.? ", "", inside, flags=re.IGNORECASE)
        )
    return move_article(name), alternative, int(year.group(1)) if year else None


def build_catalog(
    movies: pd.DataFrame, ratings: pd.DataFrame, links: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per movie, indexed by movieId."""
    catalog = movies.set_index("movieId")
    parsed = [parse_title(title) for title in catalog.title]
    result = pd.DataFrame(index=catalog.index)
    result["title"] = [title for title, _, _ in parsed]
    result["alternative_title"] = [alternative or "" for _, alternative, _ in parsed]
    result["year"] = pd.array([year for _, _, year in parsed], dtype="Int64")
    result["genres"] = [
        () if text == NO_GENRES else tuple(text.split("|")) for text in catalog.genres
    ]

    by_movie = ratings.groupby("movieId").rating
    result["n_ratings"] = by_movie.size().reindex(result.index).fillna(0).astype(int)
    result["mean_rating"] = by_movie.mean().reindex(result.index)
    liked = ratings[ratings.rating >= CONFIG["relevant_threshold"]]
    n_likes = liked.groupby("movieId").size()
    result["n_likes"] = n_likes.reindex(result.index).fillna(0).astype(int)
    prior = PRIOR_RATINGS * ratings.rating.mean()
    total = result.n_ratings * result.mean_rating.fillna(0)
    result["weighted_rating"] = (total + prior) / (result.n_ratings + PRIOR_RATINGS)
    result["search_text"] = [
        fold(f"{title} {alternative} {raw}")
        for title, alternative, raw in zip(
            result.title, result.alternative_title, catalog.title
        )
    ]
    if links is not None:
        result = result.join(links.set_index("movieId")[["imdbId", "tmdbId"]])
    return result


def all_genres(catalog: pd.DataFrame) -> list[str]:
    return sorted({genre for genres in catalog.genres for genre in genres})


def search_catalog(
    catalog: pd.DataFrame,
    query: str = "",
    genres: tuple[str, ...] | list[str] = (),
    years: tuple[int, int] | None = None,
    sort: str = "popular",
) -> pd.DataFrame:
    """Every word of the query must appear somewhere in the title, and every chosen genre in the genres."""
    if sort not in SORT_OPTIONS:
        raise ValueError(f"sort must be one of {SORT_OPTIONS}, got {sort!r}")
    keep = np.ones(len(catalog), dtype=bool)
    for word in fold(query).split():
        keep &= catalog.search_text.str.contains(word, regex=False).to_numpy()
    if genres:
        wanted = set(genres)
        keep &= np.array([wanted <= set(g) for g in catalog.genres], dtype=bool)
    if years:
        keep &= catalog.year.between(*years).fillna(False).to_numpy(dtype=bool)
    found = catalog[keep]
    if sort == "title":
        return (
            found.assign(key=found.title.map(fold))
            .sort_values("key")
            .drop(columns="key")
        )
    columns = {
        "popular": (["n_likes", "weighted_rating"], [False, False]),
        "rating": (["weighted_rating", "n_ratings"], [False, False]),
        "newest": (["year", "n_likes"], [False, False]),
        "oldest": (["year", "n_likes"], [True, False]),
    }[sort]
    return found.sort_values(columns[0], ascending=columns[1], kind="stable")


def picker_labels(catalog: pd.DataFrame) -> pd.Series:
    """One distinct text per movie for search boxes. Five MovieLens titles belong to two movies each, with
    the same year; those also show their genres, and their id if even the genres are the same."""
    years = [f" ({year})" if pd.notna(year) else "" for year in catalog.year]
    others = [f" / {title}" if title else "" for title in catalog.alternative_title]
    labels = catalog.title + years + others
    for detail in (catalog.genres.map(", ".join), catalog.index.map(str)):
        repeated = labels.duplicated(keep=False)
        labels = labels.where(~repeated, labels + " – " + detail)
    return labels
