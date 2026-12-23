from datetime import date
from html import escape

import pandas as pd
import streamlit as st

from app.ui import state
from app.ui.components import (
    film,
    film_grid,
    plain,
    verdict_buttons,
    why_bars,
    year_text,
)
from app.ui.money import dollars
from app.ui.posters import poster_html
from app.ui.resources import get_catalog, get_engine, get_metadata
from src.engine import explain_movie, similar_movies
from src.i18n.countries import country_name

t, taste, region = state.translator(), state.taste(), state.region()

requested = st.query_params.get("id", "")
movie_id = int(requested) if requested.isascii() and requested.isdigit() else None
if movie_id not in get_catalog().index:
    st.title(t("movie.not_found") if requested else t("movie.none_open"))
    st.page_link(
        "views/discover.py", label=t("movie.go_discover"), icon=":material/search:"
    )
    st.stop()

state.remember_opened(movie_id)
movie, engine = film(movie_id), get_engine()
year = year_text(movie)

left, right = st.columns([1, 2.4], gap="large")
poster = left.container(key="mm_lead").empty()
poster.html(poster_html(movie_id, movie.title, movie.genres, year))

with right:
    st.title(plain(movie.title))
    if movie.alternative_title:
        st.html(
            f'<div class="mm-muted" dir="auto">{escape(movie.alternative_title)}</div>'
        )
    if movie.genres:
        tags = "".join(f"<span>{escape(t(f'genre.{g}'))}</span>" for g in movie.genres)
        st.html(f'<div class="mm-genres">{tags}</div>')
    facts = [(t("movie.year"), year or t("movie.unknown"))]
    if movie.n_ratings:
        average = t(
            "movie.rating_value",
            rating=region.number(movie.mean_rating, 1),
            best=region.number(5),
        )
        votes = t(
            "movie.ratings",
            count=int(movie.n_ratings),
            shown=region.number(int(movie.n_ratings)),
        )
        facts.append((t("movie.rating"), f"{average} ({votes})"))
    else:
        facts.append((t("movie.rating"), t("movie.unrated")))
    facts_box = st.empty()
    verdict_buttons(movie_id, "details", labels=True)
    description_box = st.container()

    st.subheader(t("movie.why"))
    if not set(taste.likes) - {movie_id}:
        st.markdown(t("movie.why_no_likes"))
    else:
        explanation = explain_movie(engine, movie_id, taste.likes, taste.dislikes)
        if explanation.reasons:
            why_bars(explanation)
            st.caption(t("movie.why_note", model=t(f"model.{engine.deployed}")))
        else:
            st.markdown(t("movie.why_nothing"))


def show_facts(rows) -> None:
    cells = "".join(
        f"<dt>{escape(name)}</dt><dd>{escape(value)}</dd>" for name, value in rows
    )
    facts_box.html(f'<dl class="mm-facts">{cells}</dl>')


show_facts(facts)
st.header(t("movie.similar"))
film_grid(similar_movies(engine, movie_id, 6), "similar")

# Last, so that a slow or missing connection only delays this part and never the page.
with description_box:
    if not state.settings().online:
        st.caption(t("movie.offline_setting"))
        st.stop()
    with st.spinner(t("movie.loading")):
        details = get_metadata().details(
            None if pd.isna(movie.imdbId) else movie.imdbId,
            None if pd.isna(movie.tmdbId) else int(movie.tmdbId),
            state.settings().language,
            region.country,
        )
    if details is None:
        st.caption(t("movie.no_description"))
        st.stop()
    if details.poster_url:
        poster.html(
            poster_html(movie_id, movie.title, movie.genres, year, details.poster_url)
        )
    if details.release_date:
        name = (
            t(
                "movie.release_in",
                country=country_name(details.release_country, region.language),
            )
            if details.release_country
            else t("movie.release")
        )
        facts.append((name, region.date(date.fromisoformat(details.release_date))))
    if details.runtime_minutes:
        minutes = details.runtime_minutes
        facts.append(
            (
                t("movie.length"),
                t("movie.minutes", count=minutes, shown=region.number(minutes)),
            )
        )
    show_facts(facts)
    if details.description:
        foreign = details.description_language != region.language
        # both sources are open to edits by anyone, so their text is shown as text, never as markup
        direction = "rtl" if details.description_language == "ar" else "ltr"
        st.html(
            f'<p class="mm-prose" lang="{details.description_language}" dir="{direction}">'
            f"{escape(details.description)}</p>"
        )
        if foreign:
            st.caption(t("movie.only_english"))
    dollars(details.budget_usd, details.revenue_usd)
    st.caption(
        f"{t(f'source.{details.source}')} [{t('source.link')}]({details.page_url})"
    )
