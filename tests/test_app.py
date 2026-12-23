"""Every page of the app, run headlessly on a small made-up catalogue: no dataset, no network."""

import pandas as pd
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.data
from app.ui import resources
from src.data import PROJECT_ROOT
from src.engine import build_engine
from src.i18n.exchange import ExchangeRateService, Rates
from src.i18n.translator import LANGUAGES, Translator
from src.metadata import MetadataService, MovieDetails

SCRIPT = str(PROJECT_ROOT / "app" / "streamlit_app.py")
PAGES = (
    "home",
    "discover",
    "movie",
    "taste",
    "compare",
    "insights",
    "settings",
    "about",
)
STAR_WARS, EMPIRE, MATRIX, EMMA, MASH = 260, 1196, 2571, 838, 5060


@pytest.fixture
def demo(monkeypatch, tmp_path, engine_configs):
    """The app with ten films, twelve people, working exchange rates and no internet."""
    films = {
        STAR_WARS: ("Star Wars: Episode IV - A New Hope (1977)", "Action|Sci-Fi"),
        EMPIRE: ("Star Wars: Episode V (1980)", "Action|Sci-Fi"),
        MATRIX: ("Matrix, The (1999)", "Action|Sci-Fi|Thriller"),
        EMMA: ("Emma (1996)", "Comedy|Drama|Romance"),
        MASH: ("M*A*S*H (a.k.a. MASH) (1970)", "Comedy|Drama|War"),
        6: ("Alien (1979)", "Horror|Sci-Fi"),
        7: ("Clueless (1995)", "Comedy|Romance"),
        8: ("Notting Hill (1999)", "Comedy|Romance"),
        9: ("Untitled Film", "(no genres listed)"),
        10: ("Nobody Rated This (2001)", "Drama"),
    }
    movies = pd.DataFrame(
        [(i, *film) for i, film in films.items()],
        columns=["movieId", "title", "genres"],
    ).sort_values("movieId", ignore_index=True)
    action, romance = [STAR_WARS, EMPIRE, MATRIX, 6], [EMMA, 7, 8, MASH]
    rows = []
    for user in range(1, 13):
        own, other = (action, romance) if user % 2 else (romance, action)
        rows += [(user, movie, 4.5) for movie in own if (user + movie) % 5]
        rows += [(user, movie, 2.0) for movie in other[:2]]
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating"])
    ratings["timestamp"] = range(len(ratings))
    tags = pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])
    links = pd.DataFrame({"movieId": movies.movieId})
    links["imdbId"] = pd.array(["0076759"] * len(links), dtype="string")
    links["tmdbId"] = pd.array([11] * len(links), dtype="Int64")

    tables = {"movies": movies, "ratings": ratings, "tags": tags, "links": links}
    for name, table in tables.items():
        for module in (src.data, resources):
            monkeypatch.setattr(module, f"load_{name}", lambda table=table: table)
    monkeypatch.setattr(src.data, "dataset_available", lambda: True)
    monkeypatch.setattr(
        resources,
        "load_or_build_engine",
        lambda r, m, t: build_engine(r, m, t, engine_configs),
    )
    monkeypatch.delenv("TMDB_API_KEY", raising=False)

    def offline(*args, **kwargs):
        raise requests.ConnectionError

    rates = Rates("USD", {"USD": 1.0, "DZD": 130.0}, 1_700_000_000, 9_999_999_999)
    services = {
        "get": offline,
        "rates": ExchangeRateService(tmp_path / "rates.json", lambda: rates),
    }
    monkeypatch.setattr(
        resources,
        "MetadataService",
        lambda tmdb_key: MetadataService(None, tmp_path, services["get"]),
    )
    monkeypatch.setattr(resources, "ExchangeRateService", lambda: services["rates"])
    st.cache_resource.clear()
    st.cache_data.clear()
    yield services
    st.cache_resource.clear()
    st.cache_data.clear()


def _open(page="home", settings="1~US~en~1", taste=None, query=None) -> AppTest:
    at = AppTest.from_file(SCRIPT, default_timeout=30)
    at.run()
    _healthy(at)
    from app.ui.cookies import decode_settings, decode_taste

    at.session_state["settings"] = decode_settings(settings)
    if taste:
        known = set(resources.get_catalog().index)
        at.session_state["taste"] = decode_taste(taste, known, resources.get_genres())
    for name, value in (query or {}).items():
        at.query_params[name] = value
    at.switch_page(f"views/{page}.py").run()
    _healthy(at)
    return at


def _healthy(at: AppTest) -> None:
    assert not at.exception, [error.value for error in at.exception]
    assert not at.error, [error.value for error in at.error]


def _texts(at: AppTest) -> str:
    kinds = (at.title, at.header, at.subheader, at.markdown, at.caption, at.info)
    return "\n".join(str(element.value) for kind in kinds for element in kind)


def _button(at: AppTest, key: str):
    return next(button for button in at.button if button.key == key)


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("taste", ["1~~~~", "1~2571.260~838~Comedy~2571"])
def test_every_page_in_every_language(demo, language, taste, caplog):
    t = Translator(language)
    titles = {"home": None, "movie": "The Matrix"}
    for page in PAGES:
        query = {"id": str(MATRIX)} if page == "movie" else None
        at = _open(page, f"1~DZ~{language}~1", taste, query)
        expected = titles.get(page, t(f"nav.{page}"))
        if expected:
            assert at.title[0].value == expected
    assert "text for" not in caplog.text  # the translator logs every missing text


def test_first_visit_then_like_then_take_it_back(demo):
    at = _open()
    t = Translator("en")
    assert at.title[0].value == t("home.welcome")
    _button(at, f"like_off_popular_{MATRIX}").click().run()
    _healthy(at)
    assert at.session_state["taste"].likes == [MATRIX]
    assert at.title[0].value.startswith("Watch ")
    at.switch_page("views/taste.py").run()
    _button(at, f"like_on_liked_{MATRIX}").click().run()
    assert at.session_state["taste"].likes == []


def test_a_dislike_replaces_a_like(demo):
    at = _open("taste", taste=f"1~{MATRIX}~~~")
    _button(at, f"dislike_off_liked_{MATRIX}").click().run()
    _healthy(at)
    taste = at.session_state["taste"]
    assert (taste.likes, taste.dislikes) == ([], [MATRIX])


def test_search_box_adds_a_like(demo):
    at = _open("taste")
    box = next(box for box in at.selectbox if box.key == "picker_taste")
    box.set_value(EMMA).run()
    _healthy(at)
    assert at.session_state["taste"].likes == [EMMA]


def test_choosing_a_country_changes_currency_but_not_recommendations(demo):
    def shown(at):
        return [b.key for b in at.button if str(b.key).startswith("like_off_for_taste")]

    at = _open("taste", taste=f"1~{MATRIX}~~~")
    before = shown(at)
    box = next(box for box in at.selectbox if box.key == "country_header")
    box.set_value("DZ").run()
    _healthy(at)
    assert at.session_state["settings"].country == "DZ"
    assert before and shown(at) == before
    # the language is offered, never switched
    assert at.session_state["settings"].language == "en"
    _button(at, "offer_header").click().run()
    assert at.session_state["settings"].language == "ar"
    assert at.title[0].value == Translator("ar")("nav.taste")


def test_discover_filters_and_empty_result(demo):
    at = _open("discover")
    t = Translator("en")
    at.text_input[0].set_value("matrix").run()
    assert "1 film" in _texts(at)
    at.text_input[0].set_value("no such film").run()
    _healthy(at)
    assert t("discover.none") in _texts(at)


@pytest.mark.parametrize("bad", ["abc", "-1", "999999", "²", "<script>"])
def test_a_wrong_film_address_gets_an_explanation(demo, bad):
    at = _open("movie", query={"id": bad})
    assert at.title[0].value == Translator("en")("movie.not_found")


def test_film_page_works_offline_and_escapes_markdown(demo):
    at = _open("movie", query={"id": str(MASH)})
    assert at.title[0].value == r"M\*A\*S\*H"
    assert Translator("en")("movie.no_description") in _texts(at)
    assert at.session_state["taste"].recent == [MASH]


def test_turning_the_internet_off_sends_nothing(demo):
    def fail(*args, **kwargs):
        raise AssertionError("a request was sent")

    demo["get"] = fail
    at = _open("movie", "1~US~en~0", query={"id": str(EMMA)})
    assert Translator("en")("movie.offline_setting") in _texts(at)


def test_budget_is_converted_only_on_request(demo, monkeypatch):
    details = MovieDetails(
        "wikipedia", "Text", "en", "https://example.org", budget_usd=63_000_000
    )
    monkeypatch.setattr(MetadataService, "details", lambda *args: details)
    at = _open("movie", "1~DZ~en~1", query={"id": str(MATRIX)})
    assert at.metric[0].value == "US$\u00a063.000.000"
    at.toggle[0].set_value(True).run()
    _healthy(at)
    assert "8.190.000.000" in at.metric[0].value
    assert "63.000.000" in _texts(at)  # the original stays visible
    assert "exchangerate-api.com" in _texts(at)


def test_without_rates_the_original_amount_stays(demo, monkeypatch, tmp_path):
    def offline():
        raise requests.ConnectionError

    demo["rates"] = ExchangeRateService(tmp_path / "none.json", offline)
    details = MovieDetails(
        "wikipedia", "Text", "en", "https://example.org", budget_usd=100
    )
    monkeypatch.setattr(MetadataService, "details", lambda *args: details)
    at = _open("movie", "1~DZ~en~1", query={"id": str(MATRIX)})
    at.toggle[0].set_value(True).run()
    _healthy(at)
    assert at.metric[0].value == "US$\u00a0100"
    assert at.warning


def test_forget_everything(demo):
    at = _open("settings", "1~DZ~en~0", f"1~{MATRIX}~{EMMA}~Comedy~{MATRIX}")
    forget = next(
        b for b in at.button if b.label == Translator("en")("settings.forget")
    )
    forget.click().run()
    _healthy(at)
    assert at.session_state["settings"].country is None
    assert at.session_state["taste"].likes == []


def test_a_failing_page_shows_a_message_not_a_traceback(demo, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("private detail")

    monkeypatch.setattr("src.engine.recommend", broken)
    at = AppTest.from_file(SCRIPT, default_timeout=30).run()
    at.switch_page("views/compare.py").run()
    assert not at.exception
    assert at.error[0].value == Translator("en")("error.page")
    assert "private detail" not in _texts(at)


def test_missing_dataset_explains_the_download(demo, monkeypatch):
    monkeypatch.setattr(src.data, "dataset_available", lambda: False)
    at = AppTest.from_file(SCRIPT, default_timeout=30).run()
    assert not at.exception
    assert at.code[0].value == "python -m src.data --download"
