"""The visitor's settings and taste: loaded from cookies once, kept in the session, saved on every change."""

import streamlit as st

from app.ui.cookies import (
    MAX_JUDGED,
    MAX_RECENT,
    SETTINGS_COOKIE,
    TASTE_COOKIE,
    Settings,
    Taste,
    decode_settings,
    decode_taste,
    encode_settings,
    encode_taste,
)
from app.ui.resources import get_catalog, get_genres
from src.i18n.countries import DEFAULT_COUNTRY, suggest_country
from src.i18n.formatting import Region
from src.i18n.translator import Translator, is_rtl

# Runs in the page itself (not in an iframe): saves the cookies and tells the browser and screen readers
# which language the page is in.
_BROWSER_SYNC = """
export default function ({ data }) {
  for (const [name, value] of Object.entries(data.cookies)) {
    document.cookie = `${name}=${value}; path=/; max-age=31536000; SameSite=Lax`;
  }
  document.documentElement.lang = data.language;
  document.documentElement.dir = data.direction;
}
"""


def load() -> None:
    """First run of a session: read what this browser remembers."""
    if "settings" not in st.session_state:
        cookies = st.context.cookies
        st.session_state.settings = decode_settings(cookies.get(SETTINGS_COOKIE))
        st.session_state.taste = decode_taste(
            cookies.get(TASTE_COOKIE), set(get_catalog().index), get_genres()
        )


def save() -> None:
    """Last step of every run. The browser only gets a message when something changed."""
    sync = st.components.v2.component("browser_sync", js=_BROWSER_SYNC)
    sync(
        data={
            "cookies": {
                SETTINGS_COOKIE: encode_settings(settings()),
                TASTE_COOKIE: encode_taste(taste()),
            },
            "language": settings().language,
            "direction": "rtl" if is_rtl(settings().language) else "ltr",
        },
        key="browser_sync",
    )


def settings() -> Settings:
    return st.session_state.settings


def taste() -> Taste:
    return st.session_state.taste


def translator() -> Translator:
    return Translator(settings().language)


def region() -> Region:
    return Region(settings().language, settings().country or DEFAULT_COUNTRY)


def suggested_country() -> str | None:
    """Only until the visitor has chosen, and only if it differs from what they already have."""
    if settings().country or st.session_state.get("suggestion_closed"):
        return None
    code = suggest_country(st.context.timezone, st.context.locale)
    return code if code != DEFAULT_COUNTRY else None


def judge(movie_id: int, verdict: str) -> None:
    """verdict: "like" or "dislike". The same verdict twice takes it back."""
    chosen, other = (
        (taste().likes, taste().dislikes)
        if verdict == "like"
        else (taste().dislikes, taste().likes)
    )
    if movie_id in chosen:
        chosen.remove(movie_id)
        return
    if len(chosen) >= MAX_JUDGED:
        st.toast(translator()("taste.full", count=MAX_JUDGED))
        return
    if movie_id in other:
        other.remove(movie_id)
    chosen.append(movie_id)


def remember_opened(movie_id: int) -> None:
    recent = [m for m in taste().recent if m != movie_id]
    taste().recent = [movie_id, *recent][:MAX_RECENT]


def forget_everything() -> None:
    st.session_state.settings = Settings()
    st.session_state.taste = Taste()
    st.session_state.pop("suggestion_closed", None)
