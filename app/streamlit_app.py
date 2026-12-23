"""Movie Mind: entry point. Loads the visitor's settings, draws the header, runs the chosen page.

streamlit run app/streamlit_app.py
"""

import logging
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import dataset_available

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger("movie_mind")

st.set_page_config(page_title="Movie Mind", page_icon="🎬", layout="wide")

if not dataset_available():
    st.title("Movie Mind")
    st.error(
        "The MovieLens dataset is not on this computer yet. Download it once, then reload this page:"
    )
    st.code("python -m src.data --download", language="bash")
    st.stop()

from app.ui import state
from app.ui.components import apply_theme, header

state.load()
apply_theme()
t = state.translator()

PAGES = {
    name: st.Page(
        f"views/{name}.py",
        title=t(f"nav.{name}"),
        url_path=name,
        default=name == "home",
    )
    for name in (
        "home",
        "discover",
        "movie",
        "taste",
        "compare",
        "insights",
        "settings",
        "about",
    )
}
page = st.navigation(list(PAGES.values()), position="hidden")
header(PAGES)
try:
    page.run()
except Exception:
    logger.exception("page %r failed", page.url_path or "home")
    st.error(t("error.page"), icon=":material/error:")
finally:
    state.save()  # also when the page ended early with st.stop()
