"""Settings and taste as two short cookie values, so they survive a closed browser without any account.

A cookie comes back from outside, so decoding trusts nothing: unknown countries, languages, genres and movie
ids are dropped, and anything unreadable gives the defaults.
"""

from dataclasses import dataclass, field

from src.i18n.countries import countries
from src.i18n.translator import DEFAULT_LANGUAGE, LANGUAGES

SETTINGS_COOKIE = "mm_settings"
TASTE_COOKIE = "mm_taste"
VERSION = "1"
MAX_JUDGED = (
    200  # likes and dislikes each; keeps the cookie below the 4 KB browsers allow
)
MAX_RECENT = 12


@dataclass
class Settings:
    country: str | None = None  # None: never chosen
    language: str = DEFAULT_LANGUAGE
    online: bool = True


@dataclass
class Taste:
    likes: list[int] = field(default_factory=list)
    dislikes: list[int] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    recent: list[int] = field(default_factory=list)


def encode_settings(settings: Settings) -> str:
    return "~".join(
        (VERSION, settings.country or "", settings.language, str(int(settings.online)))
    )


def decode_settings(value: str | None) -> Settings:
    parts = (value or "").split("~")
    if len(parts) != 4 or parts[0] != VERSION:
        return Settings()
    _, country, language, online = parts
    return Settings(
        country=country if country in countries() else None,
        language=language if language in LANGUAGES else DEFAULT_LANGUAGE,
        online=online != "0",
    )


def encode_taste(taste: Taste) -> str:
    return "~".join(
        (
            VERSION,
            ".".join(map(str, taste.likes)),
            ".".join(map(str, taste.dislikes)),
            ".".join(taste.genres),
            ".".join(map(str, taste.recent)),
        )
    )


def decode_taste(value: str | None, movie_ids, genres) -> Taste:
    parts = (value or "").split("~")
    if len(parts) != 5 or parts[0] != VERSION:
        return Taste()

    def movies(text: str, limit: int) -> list[int]:
        numbers = [int(p) for p in text.split(".") if p.isascii() and p.isdigit()]
        return list(dict.fromkeys(n for n in numbers if n in movie_ids))[:limit]

    likes = movies(parts[1], MAX_JUDGED)
    return Taste(
        likes=likes,
        dislikes=[m for m in movies(parts[2], MAX_JUDGED) if m not in likes],
        genres=[g for g in dict.fromkeys(parts[3].split(".")) if g in genres],
        recent=movies(parts[4], MAX_RECENT),
    )
