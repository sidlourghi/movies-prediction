from functools import partial

import streamlit as st

from app.ui import state
from app.ui.components import film, film_card, plain
from app.ui.resources import get_engine, get_results
from src.engine import recommend

EXAMPLE_LIKES = (260, 1196, 2571)  # Star Wars IV, Star Wars V, The Matrix
N = 8
t, taste, region = state.translator(), state.taste(), state.region()
engine = get_engine()

st.title(t("nav.compare"))
likes, dislikes = taste.likes, taste.dislikes
if likes:
    st.markdown(t("compare.text", count=len(likes), shown=region.number(len(likes))))
else:
    likes, dislikes = list(EXAMPLE_LIKES), []
    titles = t("list.separator").join(t.isolate(plain(film(m).title)) for m in likes)
    st.markdown(t("compare.example", titles=titles))

chosen = st.multiselect(
    t("compare.models"),
    engine.models,
    default=[engine.deployed, "als", "svd", "popularity"],
    format_func=lambda name: t(f"model.{name}"),
    max_selections=4,
    key="compare_models",
    persist_state="session",
)
if not chosen:
    st.info(t("compare.choose"))
else:
    lists = {
        name: recommend(engine, likes, dislikes, model=name, n=N) for name in chosen
    }
    picks = {
        name: {item.movie_id for item in found.items} for name, found in lists.items()
    }
    for column, name in zip(st.columns(len(chosen), gap="medium"), chosen):
        with column:
            st.subheader(t(f"model.{name}"))
            st.caption(t(f"model.{name}.short"))
            if lists[name].is_fallback:
                st.caption(t("home.fallback"))
            elsewhere = set().union(*(p for other, p in picks.items() if other != name))
            if len(chosen) > 1:
                shared = len(picks[name] & elsewhere)
                st.markdown(
                    t(
                        "compare.shared",
                        shared=region.number(shared),
                        total=region.number(len(picks[name])),
                    )
                )
            with st.container(key=f"grid_compare_{name}"):
                for item in lists[name].items:
                    titles = [film(r.movie_id).title for r in item.reasons[:1]]
                    film_card(
                        item.movie_id,
                        f"compare_{name}",
                        reason=t("card.because", titles=titles[0]) if titles else "",
                        note=t("compare.only")
                        if len(chosen) > 1 and item.movie_id not in elsewhere
                        else "",
                    )

    st.header(t("compare.scores"))
    results = get_results("test_models").set_index("model")
    n_users = int(
        get_results("test_by_activity").query("model == 'popularity'").n_users.sum()
    )
    st.markdown(t("compare.scores_text", users=region.number(n_users)))
    metrics = {
        "ndcg_at_k": "NDCG@10",
        "precision_at_k": "Precision@10",
        "recall_at_k": "Recall@10",
        "map_at_k": "MAP@10",
        "coverage": t("metric.coverage"),
        "diversity": t("metric.diversity"),
        "novelty": t("metric.novelty"),
    }
    table = results.loc[chosen, list(metrics)].rename(columns=metrics)
    table.index = [t(f"model.{name}") for name in chosen]
    decimals = {"coverage": 1, "diversity": 2, "novelty": 2}
    formats = {
        title: partial(
            region.percent if metric == "coverage" else region.number,
            decimals=decimals.get(metric, 4),
        )
        for metric, title in metrics.items()
    }
    st.table(table.style.format(formats))
    st.page_link(
        "views/insights.py", label=t("compare.more"), icon=":material/insights:"
    )
