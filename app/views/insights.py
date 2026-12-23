import pandas as pd
import streamlit as st

from app.ui import charts, state
from app.ui.resources import get_engine, get_results

t, region = state.translator(), state.region()
deployed = get_engine().deployed
METRIC = "ndcg_at_k"


def named(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(
        name=[t(f"model.{m}") for m in table.model], value=table[METRIC]
    )


def show(chart) -> None:
    st.altair_chart(chart, width="stretch", theme=None)


results = named(get_results("test_models"))
against = get_results("test_comparisons")
against = against[against.metric == METRIC].set_index(["baseline", "model"])
gain, old_gain = (
    against.loc[("popularity", deployed)],
    against.loc[("popularity", "svd")],
)
scores = results.set_index("model").value

st.title(t("nav.insights"))
st.markdown(
    t(
        "insights.summary",
        model=t(f"model.{deployed}"),
        gain=region.percent(gain.difference / scores["popularity"]),
        p=region.number(gain.p_holm, 3),
        old_p=region.number(old_gain.p_holm, 2),
    )
)

st.header(t("insights.accuracy"))
rival = against.loc[(deployed, "als")]
st.markdown(
    t(
        "insights.accuracy_text",
        model=t(f"model.{deployed}"),
        rival=t("model.als"),
        p=region.number(rival.p_value, 2),
    )
)
intervals = results.rename(columns={f"{METRIC}_low": "low", f"{METRIC}_high": "high"})
show(charts.dots_with_intervals(intervals, deployed, "NDCG@10", region))

st.header(t("insights.new_users"))
st.markdown(t("insights.new_users_text"))
shown = [deployed, "als", "svd", "popularity"]
cold = named(get_results("test_cold_start").query("model in @shown"))
cold = cold.sort_values(
    "model", key=lambda column: column.map(shown.index), kind="stable"
)
show(charts.lines_by_size(cold, t("insights.n_likes"), "NDCG@10", region))

st.header(t("insights.variety"))
st.markdown(t("insights.variety_text"))
below = {"ease": 0, "hybrid": 16, "als": -14, "pure_svd": 4, "item_knn": 14}
points = results.assign(dy=[below.get(m, 0) for m in results.model], align="left")
points.loc[points.model.isin(["ease", "hybrid", "content_v1"]), "align"] = "right"
show(
    charts.accuracy_against_variety(
        points, deployed, t("metric.coverage"), "NDCG@10", region
    )
)

st.header(t("insights.old_hybrid"))
alpha = get_results("validation_alpha_diagnosis")
st.markdown(
    t(
        "insights.old_hybrid_text",
        svd=region.number(alpha.svd_spread[0], 3),
        content=region.number(alpha.content_spread[0], 3),
        factor=region.number(alpha.content_spread[0] / alpha.svd_spread[0], 1),
    )
)

st.header(t("insights.models"))
for name in (
    "popularity",
    "content",
    "svd",
    "pure_svd",
    "item_knn",
    "ease",
    "als",
    "hybrid",
):
    st.markdown(f"**{t(f'model.{name}')}**  \n{t(f'model.{name}.long')}")

st.header(t("insights.limits"))
for name in ("offline", "sessions", "others", "head", "size"):
    st.markdown(f"- {t(f'insights.limit_{name}')}")

with st.expander(t("insights.table")):
    columns = [
        "model", "precision_at_k", "recall_at_k", METRIC, "map_at_k", "coverage", "diversity", "novelty",
        "avg_popularity", "head_share",
    ]  # fmt: skip
    st.dataframe(get_results("test_models")[columns], hide_index=True)
    st.dataframe(get_results("test_comparisons"), hide_index=True)
    st.dataframe(get_results("test_by_activity"), hide_index=True)
