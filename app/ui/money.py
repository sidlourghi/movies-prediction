"""Real amounts in US dollars (film budgets, box office), converted only when the visitor asks."""

import streamlit as st

from app.ui import state
from app.ui.resources import get_exchange_rates
from src.i18n.exchange import Conversion, RatesUnavailable

PROVIDER = "[Rates By Exchange Rate API](https://www.exchangerate-api.com)"


def dollars(budget: int | None, revenue: int | None) -> None:
    amounts = [
        (name, value)
        for name, value in (("budget", budget), ("revenue", revenue))
        if value
    ]
    if not amounts:
        return
    t, region = state.translator(), state.region()
    convert = False
    if region.currency not in (None, "USD"):
        convert = st.toggle(
            t("money.show_in", currency=region.currency),
            key="convert_money",
            persist_state="session",
        )
    conversions: dict[str, Conversion] = {}
    if convert:
        try:
            service = get_exchange_rates()
            conversions = {
                n: service.convert(v, "USD", region.currency) for n, v in amounts
            }
        except RatesUnavailable:
            st.warning(t("money.unavailable", currency=region.currency))
    columns = st.columns(len(amounts))
    for column, (name, value) in zip(columns, amounts):
        with column:
            original = region.money(value, "USD", whole=True)
            converted = conversions.get(name)
            st.metric(
                t(f"money.{name}"),
                region.money(converted.amount, whole=True) if converted else original,
            )
            if converted:
                st.caption(t("money.original", amount=original))
    if conversions:
        rate_note(next(iter(conversions.values())))


def rate_note(conversion: Conversion) -> None:
    """When the rates are from, whose they are, and a warning if they could not be refreshed."""
    t, region = state.translator(), state.region()
    updated = region.timestamp(conversion.rates_updated, st.context.timezone)
    if conversion.is_stale:
        st.warning(t("money.stale", time=updated))
    st.caption(f"{t('money.updated', time=updated)} {PROVIDER}")
