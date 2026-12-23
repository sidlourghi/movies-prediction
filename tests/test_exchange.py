from datetime import UTC, datetime
from decimal import Decimal

import pytest
import requests

from src.i18n.exchange import (
    ExchangeRateService,
    Rates,
    RatesUnavailable,
    parse_open_er_api,
)

RATES = Rates("USD", {"USD": 1.0, "EUR": 0.5, "DZD": 130.0}, 1000, 2000)


class Provider:
    def __init__(self, answer=RATES):
        self.answer, self.calls = answer, 0

    def __call__(self):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class Clock:
    def __init__(self, now=1500.0):
        self.now = now

    def __call__(self):
        return self.now


def test_conversion_keeps_the_original(tmp_path):
    service = ExchangeRateService(tmp_path / "rates.json", Provider(), Clock())
    result = service.convert(100, "USD", "DZD")
    assert (result.amount, result.currency) == (Decimal(13000), "DZD")
    assert (result.original_amount, result.original_currency) == (Decimal(100), "USD")
    assert result.rates_updated == datetime.fromtimestamp(1000, UTC)
    assert not result.is_stale
    assert service.convert(10, "EUR", "DZD").amount == Decimal(2600)


def test_nothing_is_requested_until_somebody_converts(tmp_path):
    provider = Provider()
    ExchangeRateService(tmp_path / "rates.json", provider, Clock())
    assert provider.calls == 0


def test_one_request_until_the_provider_updates(tmp_path):
    provider, clock = Provider(), Clock()
    for _ in range(3):  # a new service, as after a restart, reads the same file
        service = ExchangeRateService(tmp_path / "rates.json", provider, clock)
        service.convert(1, "USD", "EUR")
    assert provider.calls == 1
    clock.now = 2001
    service.convert(1, "USD", "EUR")
    assert provider.calls == 2


def test_old_rates_are_used_but_labelled_when_offline(tmp_path):
    clock = Clock()
    ExchangeRateService(tmp_path / "rates.json", Provider(), clock).rates()
    clock.now = 5000
    offline = Provider(requests.ConnectionError())
    service = ExchangeRateService(tmp_path / "rates.json", offline, clock)
    assert service.convert(1, "USD", "EUR").is_stale
    service.convert(1, "USD", "EUR")
    assert offline.calls == 1  # no hammering
    clock.now += 301
    service.convert(1, "USD", "EUR")
    assert offline.calls == 2


@pytest.mark.parametrize(
    "failure",
    [requests.Timeout(), requests.HTTPError(), ValueError("bad json"), KeyError("x")],
)
def test_never_loaded_and_offline_is_an_explicit_error(tmp_path, failure):
    service = ExchangeRateService(tmp_path / "rates.json", Provider(failure), Clock())
    with pytest.raises(RatesUnavailable):
        service.convert(1, "USD", "EUR")


def test_a_currency_the_provider_does_not_cover(tmp_path):
    service = ExchangeRateService(tmp_path / "rates.json", Provider(), Clock())
    with pytest.raises(RatesUnavailable, match="KPW"):
        service.convert(1, "USD", "KPW")


def test_a_damaged_cache_is_fetched_again(tmp_path):
    (tmp_path / "rates.json").write_text("{broken")
    provider = Provider()
    ExchangeRateService(tmp_path / "rates.json", provider, Clock()).rates()
    assert provider.calls == 1


def test_provider_answer_is_checked():
    payload = {
        "result": "success",
        "base_code": "USD",
        "rates": {"USD": 1, "EUR": 0.9, "BAD": 0},
        "time_last_update_unix": 1,
        "time_next_update_unix": 2,
    }
    assert parse_open_er_api(payload).per_base == {"USD": 1.0, "EUR": 0.9}
    with pytest.raises(ValueError, match="error"):
        parse_open_er_api({"result": "error"})
