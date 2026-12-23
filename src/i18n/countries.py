"""Countries, flags and currencies. The country list comes from ISO 3166-1 (pycountry), names and currencies
from Unicode CLDR (Babel), so nothing here is typed in by hand except the exceptions documented below."""

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import pycountry
from babel import Locale
from babel.core import get_global
from babel.numbers import (
    get_currency_name,
    get_currency_symbol,
    get_territory_currencies,
)

from src.text import fold

DEFAULT_COUNTRY = "US"

# Seven territories have two legal tenders and CLDR's order between them is not a ranking (it lists the
# rupee before Bhutan's own ngultrum). The rule: a territory's own currency first, the others shown as
# "also used". Palestine has no currency of its own; the shekel is the one in everyday use.
PRIMARY_WHEN_SEVERAL = {
    "BT": "BTN",
    "HT": "HTG",
    "LS": "LSL",
    "NA": "NAD",
    "PA": "PAB",
    "PS": "ILS",
    "ZW": "ZWG",
}

# CLDR uses the name a country prefers today. People also search for the older common English name.
SEARCH_ALIASES = {
    "CI": "Ivory Coast",
    "CV": "Cape Verde",
    "CZ": "Czech Republic",
    "MM": "Burma",
    "SZ": "Swaziland",
    "TL": "East Timor",
    "TR": "Turkey",
}


@dataclass(frozen=True)
class Country:
    code: str  # ISO 3166-1 alpha-2
    currency: str | None  # ISO 4217; None only for Antarctica
    other_currencies: tuple[str, ...] = ()

    @property
    def flag(self) -> str:
        """Regional indicator letters: D + Z is displayed as the Algerian flag."""
        return "".join(chr(0x1F1E6 + ord(letter) - ord("A")) for letter in self.code)


def current_currencies(code: str, on: date) -> tuple[str, ...]:
    """Legal tender on a given day, primary currency first."""
    tender = get_territory_currencies(code, start_date=on, tender=True)
    primary = PRIMARY_WHEN_SEVERAL.get(code)
    if primary in tender:
        return (primary, *(c for c in tender if c != primary))
    return tuple(tender)


@lru_cache(maxsize=8)
def countries(on: date | None = None) -> dict[str, Country]:
    """All officially assigned ISO 3166-1 countries and territories, by alpha-2 code."""
    on = on or date.today()
    result = {}
    for entry in pycountry.countries:
        tender = current_currencies(entry.alpha_2, on)
        result[entry.alpha_2] = Country(
            entry.alpha_2, tender[0] if tender else None, tender[1:]
        )
    return result


def get_country(code: str | None) -> Country:
    """The country for a stored or user-supplied code; the default one if the code is not valid."""
    known = countries()
    return known.get(str(code).upper(), known[DEFAULT_COUNTRY])


@lru_cache(maxsize=2048)
def country_name(code: str, language: str) -> str:
    return Locale.parse(language).territories[code]


def currency_name(currency: str, language: str) -> str:
    return get_currency_name(currency, locale=language)


def currency_symbol(currency: str, language: str) -> str:
    return get_currency_symbol(currency, locale=language)


@lru_cache(maxsize=2048)
def country_label(code: str, language: str) -> str:
    """One line for the selector, e.g. "🇩🇿 Algeria — DZD (Algerian Dinar)".

    The selector filters on this text, so it also carries the English name (when the interface is in
    another language) and the alias: "Algeria" still finds الجزائر and "Turkey" finds Türkiye.
    """
    country = countries()[code]
    name = country_name(code, language)
    english = country_name(code, "en")
    also = []
    if fold(english) != fold(name):
        also.append(english)
    if code in SEARCH_ALIASES and fold(SEARCH_ALIASES[code]) != fold(name):
        also.append(SEARCH_ALIASES[code])
    label = f"{country.flag} {name}"
    if also:
        label += f" ({', '.join(also)})"
    if country.currency:
        label += f" — {country.currency} ({currency_name(country.currency, language)})"
    return label


@lru_cache(maxsize=8)
def country_codes_by_name(language: str) -> tuple[str, ...]:
    """Codes in alphabetical order of their name. Accents are ignored, so Åland is under A."""
    return tuple(
        sorted(countries(), key=lambda code: fold(country_name(code, language)))
    )


def suggest_country(timezone: str | None, browser_locale: str | None) -> str | None:
    """A guess from what the browser says about itself. No IP address, no request to anybody.

    The region of the browser language comes first ("ar-DZ" is Algeria), except en-US, which is the factory
    setting of browsers everywhere. Then the time zone. That one can be a neighbour: Windows has one zone
    for all of West Central Africa and calls it Africa/Lagos, also in Algiers. So this is only ever a
    suggestion, shown next to the full list.
    """
    known = countries()
    if browser_locale:
        parts = browser_locale.replace("_", "-").split("-")
        regions = [part.upper() for part in parts[1:] if len(part) == 2]
        if (
            regions
            and regions[0] in known
            and (parts[0].lower(), regions[0]) != ("en", "US")
        ):
            return regions[0]
    if timezone:
        zone = get_global("zone_aliases").get(timezone, timezone)
        territory = get_global("zone_territories").get(zone)
        if territory in known:
            return territory
    return None
