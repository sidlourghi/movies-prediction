import streamlit as st

from app.ui import state
from app.ui.resources import get_catalog
from src.data import load_ratings
from src.i18n.countries import countries
from src.i18n.translator import LANGUAGES

t, region = state.translator(), state.region()


@st.cache_data(show_spinner=False)
def n_users() -> int:
    return int(load_ratings().userId.nunique())


catalog = get_catalog()
st.title(t("nav.about"))
st.markdown(t("about.purpose"))

st.header(t("about.dataset"))
st.markdown(
    t(
        "about.dataset_text",
        ratings=region.number(int(catalog.n_ratings.sum())),
        users=region.number(n_users()),
        films=region.number(len(catalog)),
    )
)

st.header(t("about.method"))
for step in ("split", "tuning", "test", "statistics"):
    st.markdown(f"- {t(f'about.method_{step}')}")

st.header(t("about.international"))
st.markdown(
    t(
        "about.international_text",
        countries=region.number(len(countries())),
        languages=region.number(len(LANGUAGES)),
    )
)

st.header(t("about.built_with"))
st.markdown(t("about.built_with_text"))

st.header(t("about.references"))
st.markdown(
    """
- F. M. Harper, J. A. Konstan. [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). ACM TiiS, 2015.
- H. Steck. [Embarrassingly Shallow Autoencoders for Sparse Data](https://doi.org/10.1145/3308558.3313710). WWW, 2019.
- Y. Hu, Y. Koren, C. Volinsky. [Collaborative Filtering for Implicit Feedback Datasets](https://doi.org/10.1109/ICDM.2008.22). ICDM, 2008.
- P. Cremonesi, Y. Koren, R. Turrin. [Performance of Recommender Algorithms on Top-N Recommendation Tasks](https://doi.org/10.1145/1864708.1864721). RecSys, 2010.
- G. V. Cormack, C. L. A. Clarke, S. Büttcher. [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114). SIGIR, 2009.
"""
)
st.caption(t("about.credits"))
