import pandas as pd
import pytest

from src.catalog import (
    all_genres,
    build_catalog,
    parse_title,
    picker_labels,
    search_catalog,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Matrix, The (1999)", ("The Matrix", None, 1999)),
        (
            "City of Lost Children, The (Cité des enfants perdus, La) (1995)",
            ("The City of Lost Children", "La Cité des enfants perdus", 1995),
        ),
        ("Avventura, L' (Adventure, The) (1960)", ("L'Avventura", "The Adventure", 1960)),
        ("Babylon 5", ("Babylon 5", None, None)),
        ("Death Note: Desu nôto (2006–2007)", ("Death Note: Desu nôto", None, 2006)),
    ],
)  # fmt: skip
def test_titles_are_readable(raw, expected):
    assert parse_title(raw) == expected


def test_catalog_has_one_row_per_movie_and_real_counts(movies, ratings):
    catalog = build_catalog(movies, ratings)
    assert catalog.index.tolist() == movies.movieId.tolist()
    assert catalog.n_ratings.to_dict() == {1: 3, 2: 3, 3: 4, 4: 3, 5: 6, 6: 0}
    assert catalog.n_likes[3] == 3  # the 2.0 is a rating, not a like
    assert catalog.genres[6] == ()
    assert pd.isna(catalog.mean_rating[6])


def test_a_single_top_rating_does_not_beat_many_good_ones(movies):
    ratings = pd.DataFrame(
        [(user, 1, 4.5) for user in range(50)]
        + [(user, 3, 2.0) for user in range(50)]
        + [(99, 2, 5.0)],
        columns=["userId", "movieId", "rating"],
    )
    found = search_catalog(build_catalog(movies, ratings), sort="rating")
    assert found.index[0] == 1


def test_search_ignores_case_accents_and_word_order(movies, ratings):
    movies.loc[2, "title"] = "Amélie (Fabuleux destin d'Amélie Poulain, Le) (2001)"
    catalog = build_catalog(movies, ratings)
    assert search_catalog(catalog, "the matrix").index.tolist() == [2]
    assert search_catalog(catalog, "MATRIX the").index.tolist() == [2]
    assert search_catalog(catalog, "poulain amelie").index.tolist() == [3]
    assert (
        search_catalog(catalog, "(").shape[0] >= 0
    )  # not read as a regular expression
    assert search_catalog(catalog, "no such film").empty


def test_filters_combine(movies, ratings):
    catalog = build_catalog(movies, ratings)
    assert set(search_catalog(catalog, genres=["Comedy"]).index) == {3, 4}
    assert set(search_catalog(catalog, genres=["Comedy", "Romance"]).index) == {4}
    assert set(search_catalog(catalog, years=(1996, 1999)).index) == {2, 3, 5, 6}
    oldest = search_catalog(catalog, sort="oldest")
    assert oldest.year.is_monotonic_increasing
    with pytest.raises(ValueError):
        search_catalog(catalog, sort="best")


def test_two_movies_with_the_same_title_stay_distinguishable(movies, ratings):
    labels = picker_labels(build_catalog(movies, ratings))
    assert labels.is_unique
    assert labels[5].startswith("Emma (1996)") and labels[6].startswith("Emma (1996)")


def test_genres_leave_out_the_placeholder(movies, ratings):
    genres = all_genres(build_catalog(movies, ratings))
    assert genres == ["Action", "Comedy", "Romance", "Sci-Fi"]
