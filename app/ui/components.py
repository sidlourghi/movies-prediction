"""The parts several pages share: header, country selector, film cards, film search box."""

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from app.ui import state
from app.ui.posters import poster_html
from app.ui.resources import get_catalog, get_labels
from src.engine import Recommendation
from src.i18n.countries import (
    DEFAULT_COUNTRY,
    country_codes_by_name,
    country_label,
    country_name,
    get_country,
)
from src.i18n.translator import LANGUAGES, is_rtl

MAIN_LANGUAGE = {
    **dict.fromkeys(("DZ", "AE", "BH", "EG", "IQ", "JO", "KW", "LB", "LY", "MA", "OM", "PS", "QA", "SA", "SD", "SY", "TN", "YE", "MR"), "ar"),
    **dict.fromkeys(("FR", "BE", "SN", "CI", "MC", "ML", "BF", "NE", "TG", "BJ", "GA", "CG", "CD", "GN", "HT", "LU"), "fr"),
    **dict.fromkeys(("ES", "MX", "AR", "CL", "CO", "PE", "VE", "EC", "BO", "PY", "UY", "CR", "PA", "GT", "HN", "NI", "SV", "CU", "DO", "PR"), "es"),
    **dict.fromkeys(("IT", "SM", "VA"), "it"),
    **dict.fromkeys(("DE", "AT", "CH", "LI"), "de"),
}  # fmt: skip


def apply_theme() -> None:
    css = (Path(__file__).parent / "theme.css").read_text(encoding="utf-8")
    if is_rtl(state.settings().language):
        # on <html>, so menus and pop-ups that Streamlit attaches to <body> turn around as well
        css += "\nhtml { direction: rtl; } .stApp { direction: rtl; }"
    st.html(f"<style>{css}</style>")


# --- country and language ------------------------------------------------------------------------------


def _choose_country(widget_key: str) -> None:
    set_country(st.session_state[widget_key])


def set_country(code: str) -> None:
    state.settings().country = code
    language = MAIN_LANGUAGE.get(code)
    offer = language if language != state.settings().language else None
    st.session_state.language_offer = offer


def _choose_language(widget_key: str) -> None:
    set_language(st.session_state[widget_key])


def set_language(language: str) -> None:
    state.settings().language = language
    st.session_state.language_offer = None


def country_select(where: str) -> None:
    """Searchable list of every ISO country: flag, name, currency. `where` keeps widget keys apart."""
    t, language = state.translator(), state.settings().language
    key = f"country_{where}"
    st.session_state[key] = state.settings().country or DEFAULT_COUNTRY
    st.selectbox(
        t("region.country"),
        country_codes_by_name(language),
        format_func=lambda code: country_label(code, language),
        key=key,
        on_change=_choose_country,
        args=(key,),
        help=t("region.country_help"),
        filter_mode="contains",
    )


def language_select(where: str) -> None:
    t = state.translator()
    key = f"language_{where}"
    st.session_state[key] = state.settings().language
    st.selectbox(
        t("region.language"),
        list(LANGUAGES),
        format_func=LANGUAGES.get,
        key=key,
        on_change=_choose_language,
        args=(key,),
    )


def language_offer(where: str) -> None:
    """After choosing a country whose language we have: offer it, never switch on our own."""
    offer = st.session_state.get("language_offer")
    if offer:
        st.button(
            state.translator()("region.switch_language", language=LANGUAGES[offer]),
            key=f"offer_{where}",
            icon=":material/translate:",
            on_click=set_language,
            args=(offer,),
        )


def country_suggestion() -> None:
    """Shown until a country is chosen or the message is closed. Nothing changes without a click."""
    code = state.suggested_country()
    if not code:
        return
    t, language = state.translator(), state.settings().language
    name = country_name(code, language)
    with st.container(
        key="mm_suggestion", horizontal=True, vertical_alignment="center", border=True
    ):
        st.markdown(
            f"{get_country(code).flag} {t('region.suggestion', country=name)}",
            width="content",
        )
        st.button(
            t("region.use", country=name),
            key="suggest_yes",
            type="primary",
            on_click=set_country,
            args=(code,),
        )
        with st.popover(t("region.choose_other")):
            country_select("suggestion")
        if st.button(t("region.not_now"), key="suggest_no", type="tertiary"):
            st.session_state.suggestion_closed = True
            st.rerun()


def header(pages: dict) -> None:
    t, settings = state.translator(), state.settings()
    with st.container(
        key="mm_header", horizontal=True, vertical_alignment="center", gap="medium"
    ):
        with st.container(key="mm_brand", width="content"):
            st.page_link(pages["home"], label="Movie Mind")
        with st.container(key="mm_nav", horizontal=True, gap="small", width="stretch"):
            for name in (
                "home",
                "discover",
                "taste",
                "compare",
                "insights",
                "settings",
                "about",
            ):
                st.page_link(pages[name], label=t(f"nav.{name}"))
        with st.container(key="mm_region", width="content"):
            country = get_country(settings.country)
            label = f"{country.flag} {country_name(country.code, settings.language)}"
            if country.currency:
                label += f" ({country.currency})"
            with st.popover(label, help=t("region.help")):
                country_select("header")
                language_select("header")
                language_offer("header")
    country_suggestion()


# --- films ---------------------------------------------------------------------------------------------


def film(movie_id: int):
    return get_catalog().loc[movie_id]


def year_text(movie) -> str:
    return "" if pd.isna(movie.year) else state.region().year(movie.year)


def genre_names(genres) -> str:
    t = state.translator()
    return t("list.separator").join(t(f"genre.{genre}") for genre in genres)


def verdict_buttons(movie_id: int, where: str, labels: bool = False) -> None:
    """Like and Not for me. Pressing an active one again takes it back."""
    t, taste = state.translator(), state.taste()
    with st.container(horizontal=True, gap="small"):
        for verdict, icon, chosen in (
            ("like", "favorite", movie_id in taste.likes),
            ("dislike", "thumb_down", movie_id in taste.dislikes),
        ):
            text = t(f"verdict.{verdict}_{'on' if chosen else 'off'}")
            st.button(
                text if labels else f":material/{icon}:",
                icon=f":material/{icon}:" if labels else None,
                help=None if labels else text,
                key=f"{verdict}_{'on' if chosen else 'off'}_{where}_{movie_id}",
                on_click=state.judge,
                args=(movie_id, verdict),
            )


def reason_text(recommendation: Recommendation) -> str:
    if not recommendation.reasons:
        return ""
    t = state.translator()
    titles = [t.isolate(film(r.movie_id).title) for r in recommendation.reasons[:2]]
    return t("card.because", titles=t("list.separator").join(titles))


def film_card(movie_id: int, where: str, reason: str = "", note: str = "") -> None:
    movie = film(movie_id)
    year = year_text(movie)
    meta = " ".join(filter(None, (year, genre_names(movie.genres[:2]))))
    with st.container(key=f"card_{where}_{movie_id}"):
        st.html(poster_html(movie_id, movie.title, movie.genres, year))
        st.page_link(
            "views/movie.py",
            label=plain(movie.title),
            query_params={"id": str(movie_id)},
        )
        lines = [f'<div class="mm-meta">{escape(meta)}</div>']
        if reason:
            lines.append(f'<div class="mm-reason">{escape(reason)}</div>')
        if note:
            lines.append(f'<div class="mm-only">{escape(note)}</div>')
        st.html("".join(lines))
        verdict_buttons(movie_id, where)


def film_grid(movie_ids, where: str) -> None:
    with st.container(key=f"grid_{where}"):
        for movie_id in movie_ids:
            film_card(int(movie_id), where)


def recommendation_grid(recommendations, where: str) -> None:
    with st.container(key=f"grid_{where}"):
        for item in recommendations:
            film_card(item.movie_id, where, reason=reason_text(item))


def why_bars(recommendation: Recommendation) -> None:
    """How much each like contributed, as computed by the model."""
    region = state.region()
    rows = "".join(
        f'<li><div class="mm-why-row"><span dir="auto">{escape(film(r.movie_id).title)}</span>'
        f"<span>{region.percent(r.share)}</span></div>"
        f'<div class="mm-why-track"><div class="mm-why-bar" style="width:{r.share * 100:.0f}%"></div></div></li>'
        for r in recommendation.reasons
    )
    st.html(f'<ul class="mm-why">{rows}</ul>')


def film_picker(where: str, label: str) -> None:
    """Search box over the whole catalogue. Choosing a film likes it and empties the box again."""
    t, labels, key = state.translator(), get_labels(), f"picker_{where}"

    def add() -> None:
        movie_id = st.session_state[key]
        if movie_id is not None and movie_id not in state.taste().likes:
            state.judge(movie_id, "like")
        st.session_state[key] = None

    st.selectbox(
        label,
        list(labels),
        index=None,
        format_func=labels.get,
        key=key,
        on_change=add,
        placeholder=t("picker.placeholder"),
        filter_mode="contains",
    )


def plain(text: str) -> str:
    """Headings and link labels are Markdown. Titles such as "M*A*S*H" are not."""
    for symbol in "\\`*_[]$:~<>#":
        text = text.replace(symbol, f"\\{symbol}")
    return text
