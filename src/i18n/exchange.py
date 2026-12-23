"""Exchange rates, fetched only when somebody asks for a conversion.

Rates come from ExchangeRate-API's open endpoint: no key, about 160 currencies, refreshed once a day, caching
allowed, attribution required (the app shows it next to every converted amount). Rates are never hardcoded:
with no cache and no network there is simply no conversion.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import requests

from src.data import CONFIG, PROJECT_ROOT

logger = logging.getLogger(__name__)

SETTINGS = CONFIG["exchange_rates"]
RETRY_AFTER_FAILURE = 300  # seconds


class RatesUnavailable(RuntimeError):
    """No usable rates: never fetched and offline, or the currency is not covered."""


@dataclass(frozen=True)
class Rates:
    base: str
    per_base: dict[str, float]  # units of each currency for one unit of base
    updated_at: int  # unix time, as published by the provider
    next_update_at: int

    @property
    def updated(self) -> datetime:
        return datetime.fromtimestamp(self.updated_at, tz=UTC)


@dataclass(frozen=True)
class Conversion:
    """Keeps the original next to the converted amount, so the interface can always show both."""

    amount: Decimal
    currency: str
    original_amount: Decimal
    original_currency: str
    rate: Decimal
    rates_updated: datetime
    is_stale: bool


def fetch_open_er_api() -> Rates:
    response = requests.get(SETTINGS["url"], timeout=SETTINGS["timeout_seconds"])
    response.raise_for_status()
    return parse_open_er_api(response.json())


def parse_open_er_api(payload: dict) -> Rates:
    if payload.get("result") != "success":
        raise ValueError(f"provider answered {payload.get('result')!r}")
    rates = {
        code: float(rate) for code, rate in payload["rates"].items() if float(rate) > 0
    }
    return Rates(
        base=payload["base_code"],
        per_base=rates,
        updated_at=int(payload["time_last_update_unix"]),
        next_update_at=int(payload["time_next_update_unix"]),
    )


class ExchangeRateService:
    """Rates from a provider function, cached in one file until the provider's next update.

    Another provider is another function returning Rates; nothing else changes.
    """

    def __init__(
        self,
        cache_file: Path = PROJECT_ROOT / SETTINGS["cache_file"],
        fetch: Callable[[], Rates] = fetch_open_er_api,
        now: Callable[[], float] = time.time,
    ):
        self._cache_file = cache_file
        self._fetch = fetch
        self._now = now
        self._last_failure = float("-inf")

    def rates(self) -> tuple[Rates, bool]:
        """(rates, is_stale). Old rates are better than none, as long as they are labelled as old."""
        cached = self._read_cache()
        if cached and self._now() < cached.next_update_at:
            return cached, False
        if self._now() - self._last_failure >= RETRY_AFTER_FAILURE:
            try:
                fresh = self._fetch()
            except (
                requests.RequestException,
                ValueError,
                KeyError,
                TypeError,
            ) as error:
                logger.warning("exchange rates not refreshed: %s", error)
                self._last_failure = self._now()
            else:
                self._write_cache(fresh)
                return fresh, False
        if cached:
            return cached, True
        raise RatesUnavailable("exchange rates could not be loaded")

    def convert(self, amount: Decimal | float, source: str, target: str) -> Conversion:
        rates, is_stale = self.rates()
        missing = [c for c in (source, target) if c not in rates.per_base]
        if missing:
            raise RatesUnavailable(f"no exchange rate for {', '.join(missing)}")
        amount = Decimal(str(amount))
        rate = Decimal(str(rates.per_base[target])) / Decimal(
            str(rates.per_base[source])
        )
        return Conversion(
            amount=amount * rate,
            currency=target,
            original_amount=amount,
            original_currency=source,
            rate=rate,
            rates_updated=rates.updated,
            is_stale=is_stale,
        )

    def _read_cache(self) -> Rates | None:
        try:
            return Rates(**json.loads(self._cache_file.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return None

    def _write_cache(self, rates: Rates) -> None:
        try:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            self._cache_file.write_text(json.dumps(rates.__dict__), encoding="utf-8")
        except OSError as error:
            logger.warning("exchange rates not cached: %s", error)
