"""Descriptions, dates and posters from the internet. Optional: without it the app shows MovieLens data only.

Two sources, asked in this order:
- TMDB, if TMDB_API_KEY is set: poster, translated description, release date per country, budget, revenue.
- Wikidata + Wikipedia, no key needed: description in the visitor's language, release date, length, and
  budget and box office where Wikidata has them. No posters: Wikipedia's film posters are non-free images.

Answers are cached on disk. Every failure ends in "no details", never in an error for the visitor.
"""

import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote

import requests

from src.data import CONFIG, PROJECT_ROOT

logger = logging.getLogger(__name__)

SETTINGS = CONFIG["metadata"]
US_DOLLAR = "Q4917"
WORLDWIDE = "Q13780930"
MINUTE = "Q7727"
TMDB_URL = "https://api.themoviedb.org/3/movie/"
TMDB_IMAGES = "https://image.tmdb.org/t/p/w500"
WIKIDATA_URL = "https://www.wikidata.org/w/api.php"


@dataclass(frozen=True)
class MovieDetails:
    source: str  # "tmdb" or "wikipedia"
    description: str = ""
    description_language: str = ""
    page_url: str = ""
    poster_url: str = ""
    release_date: str = ""  # ISO date
    release_country: str = ""  # empty: first release anywhere
    runtime_minutes: int | None = None
    budget_usd: int | None = None
    revenue_usd: int | None = None


class MetadataService:
    def __init__(
        self,
        tmdb_key: str | None = None,
        cache_dir: Path = PROJECT_ROOT / SETTINGS["cache_dir"],
        get: Callable = requests.get,
        now: Callable[[], float] = time.time,
    ):
        self._tmdb_key = tmdb_key
        self._cache_dir = cache_dir
        self._get = get
        self._now = now
        self._paused_until = float("-inf")

    @property
    def has_posters(self) -> bool:
        return bool(self._tmdb_key)

    def details(
        self, imdb_id: str | None, tmdb_id: int | None, language: str, country: str
    ) -> MovieDetails | None:
        """Details of one movie, or None if no source has any or none can be reached."""
        sources = []
        if self._tmdb_key and tmdb_id:
            sources.append(("tmdb", self._from_tmdb, (int(tmdb_id), language, country)))
        if imdb_id:
            sources.append(("wikipedia", self._from_wikipedia, (imdb_id, language)))
        for name, fetch, arguments in sources:
            found = self._cached(name, fetch, arguments)
            if found:
                return found
        return None

    def _cached(self, name: str, fetch: Callable, arguments: tuple):
        key = hashlib.sha256(json.dumps([name, *arguments]).encode()).hexdigest()[:24]
        path = self._cache_dir / f"{name}-{key}.json"
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            if self._now() - entry["fetched_at"] < SETTINGS["cache_days"] * 86400:
                return MovieDetails(**entry["details"]) if entry["details"] else None
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if self._now() < self._paused_until:
            return None
        try:
            details = fetch(*arguments)
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
        ) as error:
            # Only the kind of error: the message can contain the request URL, and with it the API key.
            logger.warning("%s lookup failed: %s", name, type(error).__name__)
            if isinstance(error, (requests.ConnectionError, requests.Timeout)):
                self._paused_until = self._now() + SETTINGS["pause_seconds"]
            return None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "fetched_at": self._now(),
                "details": asdict(details) if details else None,
            }
            path.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        except OSError as error:
            logger.warning("metadata not cached: %s", error)
        return details

    def _json(self, url: str, params: dict | None = None, headers: dict | None = None):
        response = self._get(
            url,
            params=params,
            headers={"User-Agent": SETTINGS["user_agent"], **(headers or {})},
            timeout=SETTINGS["timeout_seconds"],
        )
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()

    # --- TMDB ---

    def _from_tmdb(
        self, tmdb_id: int, language: str, country: str
    ) -> MovieDetails | None:
        params = {
            "language": f"{language}-{country}",
            "append_to_response": "release_dates",
        }
        headers = {}
        if self._tmdb_key.startswith("eyJ"):  # v4 read token
            headers["Authorization"] = f"Bearer {self._tmdb_key}"
        else:
            params["api_key"] = self._tmdb_key
        movie = self._json(f"{TMDB_URL}{tmdb_id}", params, headers)
        if movie is None:
            return None
        description, description_language = movie.get("overview") or "", language
        if not description and language != "en":
            english = self._json(
                f"{TMDB_URL}{tmdb_id}", {**params, "language": "en"}, headers
            )
            description, description_language = (
                (english or {}).get("overview") or "",
                "en",
            )
        local_date = _tmdb_release_date(movie, country)
        return MovieDetails(
            source="tmdb",
            description=description,
            description_language=description_language if description else "",
            page_url=f"https://www.themoviedb.org/movie/{tmdb_id}",
            poster_url=TMDB_IMAGES + movie["poster_path"]
            if movie.get("poster_path")
            else "",
            release_date=local_date or movie.get("release_date") or "",
            release_country=country if local_date else "",
            runtime_minutes=movie.get("runtime") or None,
            budget_usd=movie.get("budget") or None,  # TMDB writes 0 for "unknown"
            revenue_usd=movie.get("revenue") or None,
        )

    # --- Wikidata + Wikipedia ---

    def _from_wikipedia(self, imdb_id: str, language: str) -> MovieDetails | None:
        search = self._json(
            WIKIDATA_URL,
            {
                "action": "query",
                "list": "search",
                "srsearch": f"haswbstatement:P345=tt{imdb_id}",
                "format": "json",
            },
        )
        if not search["query"]["search"]:
            return None
        item = search["query"]["search"][0]["title"]
        entity = self._json(
            WIKIDATA_URL,
            {
                "action": "wbgetentities",
                "ids": item,
                "props": "sitelinks|claims",
                "sitefilter": f"{language}wiki|enwiki",
                "format": "json",
            },
        )["entities"][item]

        description, used_language, page_url = "", "", ""
        for candidate in dict.fromkeys((language, "en")):
            link = entity.get("sitelinks", {}).get(f"{candidate}wiki")
            if not link:
                continue
            title = quote(link["title"].replace(" ", "_"), safe="")
            page = self._json(
                f"https://{candidate}.wikipedia.org/api/rest_v1/page/summary/{title}"
            )
            if page and page.get("extract"):
                description, used_language = page["extract"], candidate
                page_url = page["content_urls"]["desktop"]["page"]
                break
        claims = entity.get("claims", {})
        return MovieDetails(
            source="wikipedia",
            description=description,
            description_language=used_language,
            page_url=page_url or f"https://www.wikidata.org/wiki/{item}",
            release_date=_first_release(claims),
            runtime_minutes=_quantity(claims, "P2047", MINUTE),
            budget_usd=_quantity(claims, "P2130", US_DOLLAR),
            revenue_usd=_quantity(claims, "P2142", US_DOLLAR, place=WORLDWIDE),
        )


def _tmdb_release_date(movie: dict, country: str) -> str:
    for entry in movie.get("release_dates", {}).get("results", []):
        if entry["iso_3166_1"] == country:
            return min(d["release_date"] for d in entry["release_dates"])[:10]
    return ""


def _statements(claims: dict, property_id: str) -> list[dict]:
    usable = [
        s
        for s in claims.get(property_id, [])
        if s["rank"] != "deprecated" and s["mainsnak"]["snaktype"] == "value"
    ]
    return [s for s in usable if s["rank"] == "preferred"] or usable


def _first_release(claims: dict) -> str:
    """Earliest release known to the day (precision 11). A bare year would be shown as January 1st."""
    dates = [
        s["mainsnak"]["datavalue"]["value"]["time"][1:11]
        for s in _statements(claims, "P577")
        if s["mainsnak"]["datavalue"]["value"]["precision"] == 11
    ]
    return min(dates, default="")


def _quantity(
    claims: dict, property_id: str, unit: str, place: str | None = None
) -> int | None:
    """One number in one unit. Conflicting statements give None: better no figure than a wrong one."""
    values = set()
    for statement in _statements(claims, property_id):
        value = statement["mainsnak"]["datavalue"]["value"]
        if not value["unit"].endswith(f"/{unit}"):
            continue
        places = [
            q["datavalue"]["value"]["id"]
            for q in statement.get("qualifiers", {}).get("P3005", [])
            if q["snaktype"] == "value"
        ]
        if place is None or place in places:
            values.add(round(float(value["amount"])))
    return values.pop() if len(values) == 1 else None
