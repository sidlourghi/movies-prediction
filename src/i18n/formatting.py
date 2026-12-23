"""Numbers, money and dates for one visitor: words in their language, conventions of their country."""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import ROUND_HALF_EVEN, Decimal
from functools import lru_cache

from babel import Locale, UnknownLocaleError
from babel.dates import format_date, format_time, get_day_names, get_timezone
from babel.numbers import (
    format_decimal,
    get_currency_precision,
    get_decimal_symbol,
    get_group_symbol,
)

from src.i18n.countries import currency_symbol, get_country

ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
DIRECTION_MARKS = str.maketrans("", "", "\u200e\u200f\u061c")


@lru_cache(maxsize=1024)
def _exact_locale(language: str, country: str) -> Locale | None:
    """CLDR's own locale for this pair, if there is one (fr_DZ exists, en_DZ does not)."""
    try:
        return Locale.parse(f"{language}_{country}")
    except (UnknownLocaleError, ValueError):
        return None


@lru_cache(maxsize=512)
def _country_locale(country: str) -> Locale | None:
    """The locale most people in the country use, e.g. DZ -> ar_DZ."""
    try:
        return Locale.parse(f"und_{country}")
    except (UnknownLocaleError, ValueError):
        return None


@dataclass(frozen=True)
class Region:
    """A language and a country chosen independently. Currency always follows the country."""

    language: str
    country: str

    @property
    def currency(self) -> str | None:
        return get_country(self.country).currency

    @property
    def number_locale(self) -> Locale:
        """Where separators and digit grouping come from. When CLDR has no locale for the pair, the
        country decides: an English interface in Algeria writes 1.234,5 like the rest of the country."""
        return (
            _exact_locale(self.language, self.country)
            or _country_locale(self.country)
            or Locale.parse(self.language)
        )

    @property
    def text_locale(self) -> Locale:
        """Where month names and word order come from. This always follows the language."""
        exact = _exact_locale(self.language, self.country)
        # plain "en" means American order; everybody else writes the day first
        world = "en_001" if self.language == "en" else self.language
        return exact or Locale.parse(world)

    @property
    def uses_arabic_digits(self) -> bool:
        """٠١٢٣ only for Arabic text in countries that write it that way (Egypt does, Algeria does not)."""
        return (
            self.language == "ar"
            and self.number_locale.default_numbering_system == "arab"
        )

    def _digits(self, text: str) -> str:
        return text.translate(ARABIC_DIGITS) if self.uses_arabic_digits else text

    def number(self, value: float | Decimal, decimals: int = 0) -> str:
        """Digits grouped the local way: 1,234,567 or 12,34,567 or 1.234.567 or 1’234’567."""
        pattern = (
            self.number_locale.decimal_formats[None].pattern.split(";")[0].split(".")[0]
        )
        if decimals:
            pattern += "." + "0" * decimals
        # The separators are put in afterwards because Babel reads the Swiss apostrophe as a quote mark
        # and drops it.
        text = format_decimal(value, format=pattern, locale="en")
        return self._digits(
            text.translate(str.maketrans(dict(zip(",.", self.separators))))
        )

    @property
    def separators(self) -> tuple[str, str]:
        """(between thousands, before decimals)"""
        locale = self.number_locale
        system = "default" if self.uses_arabic_digits else "latn"
        group = get_group_symbol(locale, numbering_system=system).replace("'", "’")
        return group, get_decimal_symbol(locale, numbering_system=system)

    def percent(self, share: float, decimals: int = 0) -> str:
        number = self.number(share * 100, decimals)
        if self.language in ("fr", "es", "de"):
            return f"{number}\u00a0%"
        return f"{number}{'٪' if self.uses_arabic_digits else '%'}"

    def money(
        self,
        amount: float | Decimal,
        currency: str | None = None,
        whole: bool = False,
    ) -> str:
        """An amount with the decimals its currency really uses: yen none, dollar 2, dinar of Kuwait 3.

        whole: no decimals, for estimates such as film budgets where cents would pretend to be precise.
        """
        currency = currency or self.currency
        if currency is None:
            raise ValueError(f"{self.country} has no currency")
        decimals = 0 if whole else get_currency_precision(currency)
        rounded = Decimal(str(amount)).quantize(
            Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN
        )
        sign, number = ("-" if rounded < 0 else ""), self.number(abs(rounded), decimals)
        symbol = currency_symbol(currency, self.text_locale)
        pattern = self.text_locale.currency_formats["standard"].pattern.split(";")[0]
        if pattern.translate(DIRECTION_MARKS).strip().startswith("¤"):
            gap = "" if len(symbol) == 1 and not symbol.isalpha() else "\u00a0"
            return f"{sign}{symbol}{gap}{number}"
        return f"{sign}{number}\u00a0{symbol}"

    def date(self, value: date, style: str = "long") -> str:
        """style "long" or "medium": month in words. "short": digits only, in the country's order."""
        if style == "short":
            text = format_date(value, "short", self.number_locale)
            if self.language != "ar":
                text = text.translate(DIRECTION_MARKS)
        else:
            text = format_date(value, style, self.text_locale)
        return self._digits(text)

    def timestamp(self, value: datetime, timezone: str | None = None) -> str:
        """Date and time in the visitor's own time zone when the browser told us, UTC otherwise."""
        try:
            zone = get_timezone(timezone or "UTC")
        except LookupError:
            zone = get_timezone("UTC")
        locale = self.text_locale
        day = format_date(value.astimezone(zone), "medium", locale)
        clock = format_time(value, "short", tzinfo=zone, locale=locale)
        text = locale.datetime_formats["medium"].replace("'", "").format(clock, day)
        return self._digits(f"{text} {'UTC' if str(zone) == 'UTC' else ''}".strip())

    def year(self, value: int) -> str:
        return self._digits(str(value))

    @property
    def first_weekday(self) -> str:
        locale = _country_locale(self.country) or self.text_locale
        names = get_day_names("wide", "stand-alone", locale=self.text_locale)
        return names[locale.first_week_day]
