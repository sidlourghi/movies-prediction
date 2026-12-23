from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from src.i18n.countries import countries
from src.i18n.formatting import Region
from src.i18n.translator import LANGUAGES

NBSP = "\u00a0"


def test_decimals_follow_the_currency():
    region = Region("en", "US")
    assert region.money(1234.5) == "$1,234.50"
    assert region.money(1234.5, "JPY") == "¥1,234"  # half to even
    assert region.money(1234.5, "KWD", whole=True) == f"KWD{NBSP}1,234"
    assert region.money(1234.5, "KWD") == f"KWD{NBSP}1,234.500"


@pytest.mark.parametrize(
    ("language", "country", "expected"),
    [
        ("en", "US", "1,234,567.89"),
        ("en", "IN", "12,34,567.89"),
        ("de", "DE", "1.234.567,89"),
        ("de", "CH", "1’234’567.89"),
        ("it", "IT", "1.234.567,89"),
        ("en", "DZ", "1.234.567,89"),  # English words, Algerian numbers
        ("ar", "DZ", "1.234.567,89"),
        ("ar", "EG", "١٬٢٣٤٬٥٦٧٫٨٩"),
    ],
)
def test_numbers_follow_the_country(language, country, expected):
    assert Region(language, country).number(1234567.89, 2) == expected


def test_money_keeps_large_amounts_exact():
    amount = Decimal("9007199254740993.01")  # not representable as a float
    assert Region("en", "US").money(amount) == "$9,007,199,254,740,993.01"
    assert Region("en", "US").money(-5) == "-$5.00"


def test_dates_follow_language_and_country():
    day = date(2026, 3, 5)
    assert Region("en", "US").date(day) == "March 5, 2026"
    assert Region("en", "DZ").date(day) == "5 March 2026"
    assert Region("fr", "FR").date(day) == "5 mars 2026"
    assert Region("en", "US").date(day, "short") == "3/5/26"
    assert Region("de", "DE").date(day, "short") == "05.03.26"


def test_timestamps_use_the_browsers_zone_or_say_utc():
    moment = datetime(2026, 1, 1, 23, 30, tzinfo=UTC)
    region = Region("en", "GB")
    assert region.timestamp(moment).endswith("UTC")
    assert region.timestamp(moment, "Nowhere/Land").endswith("UTC")
    assert region.timestamp(moment, "Europe/Rome") == "2 Jan 2026, 00:30"


def test_week_start():
    assert Region("en", "US").first_weekday == "Sunday"
    assert Region("en", "IT").first_weekday == "Monday"
    assert Region("en", "DZ").first_weekday == "Saturday"


def test_a_country_without_currency_is_an_explicit_error():
    assert Region("en", "AQ").currency is None
    with pytest.raises(ValueError, match="AQ"):
        Region("en", "AQ").money(1)


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_country_formats_in_every_language(language):
    day, moment = date(2026, 12, 31), datetime(2026, 12, 31, 12, tzinfo=UTC)
    for code, country in countries().items():
        region = Region(language, code)
        digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
        plain = region.number(1234567.891, 2).translate(digits)
        assert "".join(c for c in plain if c.isdigit()) == "123456789", code
        assert region.date(day) and region.date(day, "short")
        assert region.timestamp(moment) and region.first_weekday
        assert region.percent(0.5)
        if country.currency:
            assert region.money(1234.5)
        for text in (region.number(0.5, 1), region.percent(0.25)):
            assert "¤" not in text and "#" not in text
