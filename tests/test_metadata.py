import logging

import pytest
import requests

from src.metadata import MetadataService

KEY = "secret-key-123"


class Response:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} for url ?api_key={KEY}")


class Web:
    """Answers by the first part of the URL that matches. An exception is raised instead of returned."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, url, params=None, headers=None, timeout=None):
        assert timeout, "a request without a timeout can hang the page"
        self.calls.append((url, params, headers))
        for part, answer in self.answers:
            if part in url or part in str(params):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise AssertionError(f"unexpected request {url} {params}")


def _claim(value, rank="normal", qualifiers=None):
    snak = {"snaktype": "value", "datavalue": {"value": value}}
    return {"rank": rank, "mainsnak": snak, "qualifiers": qualifiers or {}}


def _amount(number, unit):
    return {"amount": f"+{number}", "unit": f"http://www.wikidata.org/entity/{unit}"}


def _day(day, precision=11):
    return {"time": f"+{day}T00:00:00Z", "precision": precision}


WORLDWIDE = {
    "P3005": [{"snaktype": "value", "datavalue": {"value": {"id": "Q13780930"}}}]
}


def _wikidata(claims, links=("fr", "en")):
    sitelinks = {f"{code}wiki": {"title": f"The Matrix {code}"} for code in links}
    return [
        ("haswbstatement", Response({"query": {"search": [{"title": "Q1"}]}})),
        (
            "wbgetentities",
            Response({"entities": {"Q1": {"sitelinks": sitelinks, "claims": claims}}}),
        ),
    ]


def _page(language):
    url = {"desktop": {"page": f"https://{language}.wikipedia.org/wiki/X"}}
    return Response({"extract": f"text in {language}", "content_urls": url})


CLAIMS = {
    "P577": [_claim(_day("1999-06-23")), _claim(_day("1999-03-31")), _claim(_day("1999-00-00", 9))],
    "P2047": [_claim(_amount(136, "Q7727"))],
    "P2130": [_claim(_amount(63_000_000, "Q4917")), _claim(_amount(9, "Q4916"))],
    "P2142": [_claim(_amount(171, "Q4917")), _claim(_amount(466, "Q4917"), qualifiers=WORLDWIDE)],
}  # fmt: skip


def test_wikipedia_details_in_the_visitors_language(tmp_path):
    web = Web([*_wikidata(CLAIMS), ("fr.wikipedia", _page("fr"))])
    found = MetadataService(None, tmp_path, web).details("0133093", 603, "fr", "FR")
    assert (found.source, found.description) == ("wikipedia", "text in fr")
    assert found.release_date == "1999-03-31"
    assert found.runtime_minutes == 136
    assert found.budget_usd == 63_000_000
    assert found.revenue_usd == 466  # worldwide, not one country's
    assert found.poster_url == ""


def test_description_falls_back_to_english_and_says_so(tmp_path):
    web = Web([*_wikidata({}, links=("en",)), ("en.wikipedia", _page("en"))])
    found = MetadataService(None, tmp_path, web).details("0133093", None, "ar", "DZ")
    assert found.description_language == "en"
    assert (found.release_date, found.budget_usd) == ("", None)


def test_conflicting_figures_are_left_out(tmp_path):
    claims = {"P2130": [_claim(_amount(1, "Q4917")), _claim(_amount(2, "Q4917"))]}
    web = Web([*_wikidata(claims), ("en.wikipedia", _page("en"))])
    found = MetadataService(None, tmp_path, web).details("1", None, "en", "US")
    assert found.budget_usd is None


def test_answers_are_cached_on_disk(tmp_path):
    answers = [*_wikidata(CLAIMS), ("en.wikipedia", _page("en"))]
    first = MetadataService(None, tmp_path, Web(answers)).details("1", None, "en", "US")
    silent = Web([])
    second = MetadataService(None, tmp_path, silent).details("1", None, "en", "US")
    assert first == second and silent.calls == []


def test_offline_gives_nothing_and_pauses(tmp_path):
    clock = [1000.0]
    web = Web([("", requests.ConnectionError())])
    service = MetadataService(None, tmp_path, web, now=lambda: clock[0])
    assert service.details("1", None, "en", "US") is None
    assert service.details("2", None, "en", "US") is None
    assert len(web.calls) == 1  # the second film does not wait for another timeout
    clock[0] += 3600
    service.details("1", None, "en", "US")
    assert len(web.calls) == 2  # a failure is never remembered as "no details"


@pytest.mark.parametrize("payload", [{}, [], None, {"query": {}}, "text"])
def test_unexpected_answers_are_not_errors(tmp_path, payload):
    web = Web([("", Response(payload))])
    assert MetadataService(None, tmp_path, web).details("1", None, "en", "US") is None


TMDB = {
    "overview": "Un pirate informatique.",
    "poster_path": "/x.jpg",
    "release_date": "1999-03-31",
    "runtime": 136,
    "budget": 0,
    "revenue": 463,
    "release_dates": {
        "results": [
            {
                "iso_3166_1": "FR",
                "release_dates": [{"release_date": "1999-06-23T00:00:00.000Z"}],
            }
        ]
    },
}


def test_tmdb_is_used_first_when_there_is_a_key(tmp_path):
    web = Web([("themoviedb", Response(TMDB))])
    found = MetadataService(KEY, tmp_path, web).details("1", 603, "fr", "FR")
    assert found.source == "tmdb"
    assert found.poster_url.endswith("/x.jpg")
    assert (found.release_date, found.release_country) == ("1999-06-23", "FR")
    assert found.budget_usd is None  # TMDB's 0 means unknown
    assert KEY not in "".join(p.read_text() for p in tmp_path.iterdir())


def test_a_v4_token_travels_in_a_header(tmp_path):
    web = Web([("themoviedb", Response(TMDB))])
    MetadataService("eyJtoken", tmp_path, web).details("1", 603, "fr", "FR")
    _, params, headers = web.calls[0]
    assert "api_key" not in params and headers["Authorization"] == "Bearer eyJtoken"


def test_a_rejected_key_falls_back_and_is_never_logged(tmp_path, caplog):
    web = Web(
        [
            ("themoviedb", Response({}, 401)),
            *_wikidata(CLAIMS),
            ("en.wikipedia", _page("en")),
        ]
    )
    with caplog.at_level(logging.DEBUG):
        found = MetadataService(KEY, tmp_path, web).details("1", 603, "en", "US")
    assert found.source == "wikipedia"
    assert "tmdb lookup failed" in caplog.text
    assert KEY not in caplog.text


def test_only_the_movie_number_and_language_leave_the_computer(tmp_path):
    web = Web([*_wikidata(CLAIMS), ("en.wikipedia", _page("en"))])
    MetadataService(None, tmp_path, web).details("0133093", 603, "en", "DZ")
    agents = {headers["User-Agent"] for _, _, headers in web.calls}
    assert agents == {"movie-recommender-demo/1.0"}
    assert "DZ" not in str(web.calls)
