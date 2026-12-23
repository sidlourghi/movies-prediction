from datetime import date

import pycountry
import pytest

from src.i18n.countries import (
    countries,
    country_codes_by_name,
    country_label,
    country_name,
    current_currencies,
    get_country,
    suggest_country,
)
from src.i18n.translator import LANGUAGES

NAMED_IN_THE_BRIEF = {
    "DZ": "DZD", "IT": "EUR", "US": "USD", "GB": "GBP", "JP": "JPY", "CA": "CAD", "AU": "AUD", "CH": "CHF",
    "CN": "CNY", "IN": "INR", "BR": "BRL", "TR": "TRY", "SA": "SAR", "AE": "AED", "EG": "EGP", "MA": "MAD",
    "TN": "TND", "KW": "KWD", "ZA": "ZAR", "NG": "NGN", "KR": "KRW", "MX": "MXN",
}  # fmt: skip
EURO_AREA = [
    "AT",
    "BE",
    "BG",
    "HR",
    "CY",
    "EE",
    "FI",
    "FR",
    "DE",
    "GR",
    "IE",
    "IT",
    "LV",
    "LT",
    "LU",
    "MT",
    "NL",
    "PT",
    "SK",
    "SI",
    "ES",
]
SHARED = {
    "XOF": ["BF", "BJ", "CI", "GW", "ML", "NE", "SN", "TG"],
    "XAF": ["CF", "CG", "CM", "GA", "GQ", "TD"],
    "XCD": ["AG", "AI", "DM", "GD", "KN", "LC", "MS", "VC"],
    "USD": ["EC", "FM", "GU", "MH", "PR", "PW", "SV", "TL", "US", "VI"],
}


def test_every_iso_country_is_there():
    assert set(countries()) == {entry.alpha_2 for entry in pycountry.countries}
    assert len(countries()) == 249


@pytest.mark.parametrize(("code", "currency"), NAMED_IN_THE_BRIEF.items())
def test_primary_currencies(code, currency):
    assert countries()[code].currency == currency


def test_shared_currencies():
    known = countries(date(2026, 6, 1))
    assert {known[code].currency for code in EURO_AREA} == {"EUR"}
    for currency, members in SHARED.items():
        assert {known[code].currency for code in members} == {currency}


def test_only_antarctica_has_no_currency_and_codes_are_iso_4217():
    without = [code for code, country in countries().items() if not country.currency]
    assert without == ["AQ"]
    valid = {entry.alpha_3 for entry in pycountry.currencies}
    used = {c.currency for c in countries().values()} - {None}
    # Zimbabwe's 2024 currency can be newer than an installed ISO list
    assert used - valid <= {"ZWG"}


def test_second_currencies_are_kept_but_not_primary():
    bhutan, palestine = countries()["BT"], countries()["PS"]
    assert bhutan.currency == "BTN" and "INR" in bhutan.other_currencies
    assert palestine.currency == "ILS" and palestine.other_currencies


def test_currency_changes_follow_the_calendar():
    assert current_currencies("HR", date(2022, 12, 1))[0] == "HRK"
    assert current_currencies("HR", date(2023, 2, 1))[0] == "EUR"


def test_flags_are_regional_indicators():
    assert get_country("DZ").flag == "🇩🇿"
    assert get_country("IT").flag == "🇮🇹"


@pytest.mark.parametrize("bad", [None, "", "XX", "<script>", "DZA"])
def test_an_invalid_code_gives_the_default_country(bad):
    assert get_country(bad).code == "US"


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_country_has_a_unique_label_with_its_currency(language):
    labels = {code: country_label(code, language) for code in countries()}
    assert len(set(labels.values())) == len(labels)
    for code, label in labels.items():
        assert country_name(code, language) in label
        assert (countries()[code].currency or "") in label
    assert sorted(country_codes_by_name(language)) == sorted(countries())


def test_label_can_be_found_by_older_and_english_names():
    assert "Turkey" in country_label("TR", "en")
    assert "Ivory Coast" in country_label("CI", "en")
    assert "Algeria" in country_label("DZ", "ar") and "الجزائر" in country_label(
        "DZ", "ar"
    )


@pytest.mark.parametrize(
    ("timezone", "locale", "expected"),
    [
        ("Europe/Rome", "it-IT", "IT"),
        ("Africa/Lagos", "ar-DZ", "DZ"),  # Windows has no time zone for Algiers
        ("Africa/Algiers", "fr", "DZ"),
        ("Asia/Tokyo", "en-US", "JP"),  # en-US is what browsers ship with
        ("UTC", None, None),
        (None, None, None),
        ("Not/AZone", "xx-ZZ", None),
    ],
)
def test_suggestion_uses_only_what_the_browser_says(timezone, locale, expected):
    assert suggest_country(timezone, locale) == expected
