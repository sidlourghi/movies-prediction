from datetime import date

import streamlit as st

from app.ui import state
from app.ui.components import country_select, language_offer, language_select
from app.ui.money import rate_note
from app.ui.resources import get_exchange_rates, get_metadata
from src.i18n.countries import country_name, currency_name, currency_symbol, get_country
from src.i18n.exchange import RatesUnavailable

t, region, settings = state.translator(), state.region(), state.settings()
country = get_country(region.country)
language = region.language

st.title(t("nav.settings"))
choose, preview = st.columns(2, gap="large")
with choose:
    st.header(t("settings.region"))
    country_select("settings")
    language_select("settings")
    language_offer("settings")
    st.caption(t("settings.region_note"))

with preview:
    st.header(f"{country.flag} {country_name(country.code, language)}")
    today = date.today()
    rows = []
    if country.currency:
        name, symbol = (
            currency_name(country.currency, language),
            currency_symbol(country.currency, language),
        )
        code = (
            country.currency
            if symbol == country.currency
            else f"{country.currency}, {symbol}"
        )
        rows.append((t("settings.currency"), f"{name} ({code})"))
        if country.other_currencies:
            others = [
                f"{currency_name(c, language)} ({c})" for c in country.other_currencies
            ]
            rows.append((t("settings.also_used"), t("list.separator").join(others)))
        rows.append((t("settings.amount_format"), region.money(1234.5)))
    else:
        rows.append((t("settings.currency"), t("settings.no_currency")))
    rows += [
        (t("settings.number_format"), region.number(1234567.891, 2)),
        (t("settings.long_date"), region.date(today)),
        (t("settings.short_date"), region.date(today, "short")),
        (t("settings.week"), region.first_weekday),
    ]
    cells = "".join(
        f"<dt>{name}</dt><dd><bdi>{value}</bdi></dd>" for name, value in rows
    )
    st.html(f'<dl class="mm-facts">{cells}</dl>')

st.header(t("settings.converter"))
if country.currency in (None, "USD"):
    st.markdown(t("settings.converter_not_needed"))
else:
    st.markdown(t("settings.converter_text", currency=country.currency))
    with st.form("converter", border=False):
        amount_column, button_column = st.columns([2, 3], vertical_alignment="bottom")
        amount = amount_column.number_input(
            t("settings.amount"), min_value=0.0, max_value=1e12, value=100.0, step=10.0
        )
        asked = button_column.form_submit_button(t("settings.convert"), type="primary")
    if asked:
        try:
            result = get_exchange_rates().convert(amount, "USD", country.currency)
        except RatesUnavailable:
            st.warning(t("money.unavailable", currency=country.currency))
        else:
            original = region.money(result.original_amount, "USD")
            st.markdown(
                f"### {original} = {region.money(result.amount)}".replace("$", "\\$")
            )
            rate_note(result)

st.header(t("settings.internet"))


def save_online() -> None:
    settings.online = st.session_state.online


st.session_state.online = settings.online
st.toggle(t("settings.online"), key="online", on_change=save_online)
st.caption(t("settings.online_note"))
st.caption(
    t("settings.posters_on")
    if get_metadata().has_posters
    else t("settings.posters_off")
)

st.header(t("settings.data"))
st.markdown(t("settings.data_text"))
st.button(
    t("settings.forget"), icon=":material/delete:", on_click=state.forget_everything
)
