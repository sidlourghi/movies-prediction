import streamlit as st

from app.ui import state
from app.ui.components import film_grid
from app.ui.resources import get_catalog, get_genres
from src.catalog import SORT_OPTIONS, search_catalog

PAGE_SIZE = 24
t, region, catalog = state.translator(), state.region(), get_catalog()
first_year, last_year = int(catalog.year.min()), int(catalog.year.max())


def clear() -> None:
    st.session_state.update(
        find_text="",
        find_genres=[],
        find_years=(first_year, last_year),
        find_sort="popular",
    )


st.title(t("nav.discover"))
search, order = st.columns([3, 1])
query = search.text_input(
    t("discover.search"),
    placeholder=t("discover.search_placeholder"),
    key="find_text",
    persist_state="session",
)
sort = order.selectbox(
    t("discover.sort"),
    SORT_OPTIONS,
    format_func=lambda option: t(f"sort.{option}"),
    key="find_sort",
    persist_state="session",
)
by_genre, by_year = st.columns(2, gap="large")
genres = by_genre.multiselect(
    t("discover.genres"),
    get_genres(),
    format_func=lambda genre: t(f"genre.{genre}"),
    placeholder=t("discover.any_genre"),
    key="find_genres",
    persist_state="session",
)
years = by_year.slider(
    t("discover.years"),
    first_year,
    last_year,
    (first_year, last_year),
    key="find_years",
    persist_state="session",
)

# films without a known year stay in the list until somebody actually narrows the years
limits = years if years != (first_year, last_year) else None
found = search_catalog(catalog, query, genres, limits, sort)

current = (query, tuple(genres), years, sort)
if st.session_state.get("find_last") != current:
    st.session_state.find_last = current
    st.session_state.find_shown = PAGE_SIZE

with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown(
        t("discover.found", count=len(found), shown=region.number(len(found))),
        width="content",
    )
    if query or genres or limits:
        st.button(
            t("discover.clear"),
            type="tertiary",
            icon=":material/close:",
            on_click=clear,
        )

if found.empty:
    st.info(t("discover.none"))
else:
    film_grid(found.index[: st.session_state.find_shown], "discover")
    if len(found) > st.session_state.find_shown and st.button(
        t("discover.more"), width="stretch"
    ):
        st.session_state.find_shown += PAGE_SIZE
        st.rerun()
