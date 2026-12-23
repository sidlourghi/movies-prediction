import re
from urllib.parse import unquote

import pytest

from app.ui.components import plain
from app.ui.cookies import (
    MAX_JUDGED,
    MAX_RECENT,
    Settings,
    Taste,
    decode_settings,
    decode_taste,
    encode_settings,
    encode_taste,
)
from app.ui.posters import INKS, main_genre, poster_art, poster_html, title_size

MOVIES, GENRES = set(range(1, 200_000)), ["Drama", "Film-Noir", "Sci-Fi"]


def test_settings_survive_the_cookie():
    settings = Settings(country="DZ", language="ar", online=False)
    assert decode_settings(encode_settings(settings)) == settings
    assert decode_settings(encode_settings(Settings())) == Settings()


def test_taste_survives_the_cookie():
    taste = Taste([1, 2571], [3], ["Sci-Fi", "Film-Noir"], [3, 1])
    assert decode_taste(encode_taste(taste), MOVIES, GENRES) == taste
    assert decode_taste(encode_taste(Taste()), MOVIES, GENRES) == Taste()


@pytest.mark.parametrize("bad", [None, "", "~~~", "9~DZ~ar~1", "<script>", "1~DZ"])
def test_unreadable_cookies_give_the_defaults(bad):
    assert decode_settings(bad) == Settings()
    assert decode_taste(bad, MOVIES, GENRES) == Taste()


def test_unknown_values_in_a_cookie_are_dropped():
    assert decode_settings("1~XX~klingon~1") == Settings()
    value = "1~1.1.-5.abc.²~1.2~Drama.Nope~7.999999999"
    expected = Taste([1], [2], ["Drama"], [7])
    assert decode_taste(value, MOVIES, GENRES) == expected


def test_a_full_cookie_fits_into_what_browsers_accept():
    ids = list(range(193_000, 193_000 + 5 * MAX_JUDGED))
    taste = Taste(
        ids[:MAX_JUDGED], ids[-MAX_JUDGED:], list(INKS), ids[400 : 400 + MAX_RECENT]
    )
    value = encode_taste(taste)
    assert len(value) < 4000
    assert re.fullmatch(r"[\w.~-]*", value)  # needs no escaping in a cookie


def test_the_rarer_genre_decides_the_poster():
    assert main_genre(("Drama", "War")) == "War"
    assert main_genre(()) is None


@pytest.mark.parametrize("genre", [*INKS, None])
def test_posters_are_stable_and_differ_between_movies(genre):
    genres = (genre,) if genre else ()
    assert poster_art(1, genres) == poster_art(1, genres)
    drawings = {poster_art(movie_id, genres)[0] for movie_id in range(20)}
    assert len(drawings) > 1 or genre is None
    svg = unquote(poster_art(1, genres)[0])
    assert "<svg" in svg and "nan" not in svg


def test_poster_text_is_escaped():
    html = poster_html(1, '<img src=x onerror="x">', ("Drama",), "1999")
    assert "<img" not in html
    html = poster_html(1, "X", (), image_url="https://example.org/');x:url('")
    assert "');x" not in html


def test_long_titles_get_smaller_letters():
    long = "The Assassination of Jesse James by the Coward Robert Ford"
    assert title_size(long) < title_size("Up")


def test_titles_are_not_read_as_markdown():
    assert plain("M*A*S*H") == r"M\*A\*S\*H"
    assert plain("$9.99") == r"\$9.99"
