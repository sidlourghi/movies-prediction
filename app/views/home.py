import streamlit as st

from app.ui import state
from app.ui.components import (
    film,
    film_grid,
    film_picker,
    genre_names,
    plain,
    recommendation_grid,
    verdict_buttons,
    why_bars,
    year_text,
)
from app.ui.posters import poster_html
from app.ui.resources import get_catalog, get_engine, get_genres
from src.catalog import search_catalog
from src.engine import recommend

t, taste, region = state.translator(), state.taste(), state.region()
catalog = get_catalog()
with st.spinner(t("loading.models")):
    engine = get_engine()


def first_visit() -> None:
    st.title(t("home.welcome"))
    n_ratings = region.number(int(catalog.n_ratings.sum()))
    st.markdown(t("home.welcome_text", ratings=n_ratings))
    film_picker("home", t("picker.label"))


def top_pick(item) -> None:
    movie = film(item.movie_id)
    year = year_text(movie)
    poster, text = st.columns([1, 2.4], gap="large", vertical_alignment="center")
    poster.container(key="mm_lead").html(
        poster_html(item.movie_id, movie.title, movie.genres, year)
    )
    with text:
        st.title(t("home.next_film", title=plain(movie.title)))
        st.markdown(" ".join(filter(None, (year, genre_names(movie.genres)))))
        if item.reasons:
            st.markdown(t("home.why"))
            why_bars(item)
        verdict_buttons(item.movie_id, "top", labels=True)
        st.page_link(
            "views/movie.py",
            label=t("home.open"),
            query_params={"id": str(item.movie_id)},
            icon=":material/movie:",
        )


if taste.likes:
    found = recommend(engine, taste.likes, taste.dislikes, n=13)
    if found.is_fallback:
        st.info(t("home.fallback"))
    top_pick(found.items[0])
    film_picker("home", t("picker.more"))
    st.header(t("home.for_you"))
    recommendation_grid(found.items[1:], "for_you")
else:
    first_visit()

st.header(t("home.popular"))
judged = set(taste.likes) | set(taste.dislikes)
popular = search_catalog(catalog, sort="popular")
film_grid(
    popular.index[~popular.index.isin(judged)][: 12 if not taste.likes else 6],
    "popular",
)

st.header(t("home.by_genre"))
genres = get_genres()
start = next((g for g in taste.genres if g in genres), "Sci-Fi")
genre = st.pills(
    t("home.by_genre"),
    genres,
    default=start,
    format_func=lambda g: t(f"genre.{g}"),
    label_visibility="collapsed",
    key="home_genre",
    persist_state="session",
)
if genre:
    in_genre = search_catalog(catalog, genres=[genre]).index
    picks = recommend(engine, taste.likes, taste.dislikes, n=6, allowed=in_genre)
    recommendation_grid(picks.items, "genre")

if taste.recent:
    st.header(t("home.recent"))
    film_grid(taste.recent[:6], "recent")
