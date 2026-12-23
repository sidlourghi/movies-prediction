import pandas as pd
import streamlit as st

from app.ui import charts, state
from app.ui.components import film, film_grid, film_picker, recommendation_grid
from app.ui.resources import get_catalog, get_engine, get_genres
from src.engine import recommend

t, taste, region = state.translator(), state.taste(), state.region()


def forget_judgements() -> None:
    taste.likes.clear()
    taste.dislikes.clear()


st.title(t("nav.taste"))
film_picker("taste", t("picker.label"))


def save_genres() -> None:
    taste.genres = list(st.session_state.taste_genres)


st.session_state.taste_genres = taste.genres
st.pills(
    t("taste.genres"),
    get_genres(),
    selection_mode="multi",
    format_func=lambda genre: t(f"genre.{genre}"),
    key="taste_genres",
    on_change=save_genres,
    help=t("taste.genres_help"),
)

st.header(t("taste.recommended"))
allowed = None
if not taste.likes and taste.genres:
    catalog, wanted = get_catalog(), set(taste.genres)
    allowed = catalog.index[[bool(wanted & set(genres)) for genres in catalog.genres]]
found = recommend(get_engine(), taste.likes, taste.dislikes, n=12, allowed=allowed)
if not taste.likes:
    st.markdown(t("taste.from_genres") if taste.genres else t("taste.from_everyone"))
elif found.is_fallback:
    st.info(t("home.fallback"))
recommendation_grid(found.items, "for_taste")

if taste.likes:
    st.header(t("taste.profile"))
    st.markdown(t("taste.profile_text"))
    counts = pd.Series(
        [g for m in taste.likes for g in film(m).genres], dtype=object
    ).value_counts()
    shares = (counts / len(taste.likes)).head(8)
    table = pd.DataFrame(
        {
            "name": [t(f"genre.{genre}") for genre in shares.index],
            "value": shares.to_numpy(),
            "label": [region.percent(share) for share in shares],
        }
    )
    st.altair_chart(
        charts.bars(table, t("taste.share"), region), width="stretch", theme=None
    )

st.header(t("taste.liked"))
if taste.likes:
    film_grid(reversed(taste.likes), "liked")
else:
    st.info(t("taste.nothing_liked"))
if taste.dislikes:
    st.header(t("taste.disliked"))
    film_grid(reversed(taste.dislikes), "disliked")
if taste.likes or taste.dislikes:
    st.button(t("taste.clear"), icon=":material/delete:", on_click=forget_judgements)
