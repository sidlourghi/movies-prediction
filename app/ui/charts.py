"""Charts for the result tables. One accent for the model the app uses, quiet ink for the rest."""

import altair as alt
import pandas as pd

from src.i18n.formatting import ARABIC_DIGITS, Region

LAMP, QUIET = "#C98A1B", "#8FA8B3"
SERIES = ("#C98A1B", "#1FA0C9", "#DB6480", "#8F7EE0")  # validated for this background
INK, MUTED, LINE, SURFACE = "#F4EFE3", "#A9BDC4", "#2B4857", "#10212B"
FONT = "Alexandria, sans-serif"


def _styled(chart: alt.Chart, height: int, region: Region) -> alt.Chart:
    return (
        chart.properties(height=height, background="transparent")
        .configure(font=FONT, locale=alt.Locale(number=_number_locale(region)))
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=MUTED,
            titleColor=MUTED,
            gridColor=LINE,
            domain=False,
            ticks=False,
            labelFontSize=13,
            titleFontSize=13,
            titleFontWeight="normal",
            labelPadding=8,
            labelLimit=260,
        )
        .configure_legend(
            labelColor=INK,
            labelFontSize=13,
            title=None,
            orient="top",
            symbolType="circle",
        )
    )


def _number_locale(region: Region) -> alt.NumberLocale:
    """The same separators and digits in the charts as in the text around them."""
    thousands, decimal = region.separators
    digits = "0123456789"
    if region.uses_arabic_digits:
        digits = digits.translate(ARABIC_DIGITS)
    return alt.NumberLocale(
        decimal=decimal,
        thousands=thousands,
        grouping=[3],
        currency=["", ""],
        numerals=list(digits),
    )


def _accent(deployed: str) -> alt.Color:
    return alt.condition(alt.datum.model == deployed, alt.value(LAMP), alt.value(QUIET))


def dots_with_intervals(
    table: pd.DataFrame, deployed: str, x_title: str, region: Region
) -> alt.Chart:
    """One row per model: the estimate as a dot, its 95% interval as a line. Columns: model, name, value,
    low, high."""
    order = table.sort_values("value", ascending=False).name.tolist()
    y = alt.Y("name:N", sort=order, title=None)
    tooltip = [
        alt.Tooltip("name:N", title=" "),
        alt.Tooltip("value:Q", format=".4f", title=x_title),
        alt.Tooltip("low:Q", format=".4f", title="95% −"),
        alt.Tooltip("high:Q", format=".4f", title="95% +"),
    ]
    base = alt.Chart(table)
    interval = base.mark_rule(strokeWidth=2, strokeCap="round").encode(
        x=alt.X("low:Q", title=x_title, scale=alt.Scale(zero=True)),
        x2="high:Q",
        y=y,
        color=_accent(deployed),
    )
    dots = base.mark_circle(size=130, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
        x="value:Q", y=y, color=_accent(deployed), tooltip=tooltip
    )
    labels = base.mark_text(dy=-13, color=INK, fontSize=12).encode(
        x="value:Q", y=y, text=alt.Text("value:Q", format=".3f")
    )
    return _styled(interval + dots + labels, 46 * len(table) + 40, region)


def lines_by_size(
    table: pd.DataFrame, x_title: str, y_title: str, region: Region
) -> alt.Chart:
    """Columns: name, n_picks, value. At most four models, in a fixed colour order."""
    names = list(dict.fromkeys(table.name))
    color = alt.Color(
        "name:N", scale=alt.Scale(domain=names, range=list(SERIES[: len(names)]))
    )
    x = alt.X("n_picks:O", title=x_title, axis=alt.Axis(labelAngle=0, grid=False))
    y = alt.Y("value:Q", title=y_title, axis=alt.Axis(tickCount=4))
    tooltip = [
        alt.Tooltip("name:N", title=" "),
        alt.Tooltip("n_picks:O", title=x_title),
        alt.Tooltip("value:Q", format=".4f", title=y_title),
    ]
    base = alt.Chart(table)
    lines = base.mark_line(strokeWidth=2).encode(x=x, y=y, color=color)
    dots = base.mark_circle(size=90, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
        x=x, y=y, color=color, tooltip=tooltip
    )
    return _styled(lines + dots, 320, region)


def accuracy_against_variety(
    table: pd.DataFrame, deployed: str, x_title: str, y_title: str, region: Region
) -> alt.Chart:
    """Columns: model, name, coverage, value, dy, align (label placement, set by the caller)."""
    # drawn last, because another model can sit on exactly the same spot
    table = table.sort_values("model", key=lambda m: m == deployed, kind="stable")
    tooltip = [
        alt.Tooltip("name:N", title=" "),
        alt.Tooltip("coverage:Q", format=".1%", title=x_title),
        alt.Tooltip("value:Q", format=".4f", title=y_title),
    ]
    base = alt.Chart(table)
    x = alt.X(
        "coverage:Q",
        title=x_title,
        axis=alt.Axis(format="%", tickCount=5),
        scale=alt.Scale(domain=[0, 0.16]),
    )
    y = alt.Y(
        "value:Q",
        title=y_title,
        axis=alt.Axis(tickCount=4),
        scale=alt.Scale(domain=[0, table.value.max() * 1.1]),
    )
    layers = [
        base.mark_circle(size=130, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
            x=x, y=y, color=_accent(deployed), tooltip=tooltip
        )
    ]
    for (dy, align), group in table.groupby(["dy", "align"]):
        layers.append(
            alt.Chart(group)
            .mark_text(
                align=align,
                dx=11 if align == "left" else -11,
                dy=dy,
                color=INK,
                fontSize=12,
            )
            .encode(x=x, y=y, text="name:N")
        )
    return _styled(alt.layer(*layers), 380, region)


def bars(table: pd.DataFrame, x_title: str, region: Region) -> alt.Chart:
    """Horizontal bars of one measure. Columns: name, value (a share), label."""
    y = alt.Y("name:N", sort=None, title=None)
    x = alt.X("value:Q", title=x_title, axis=None)
    base = alt.Chart(table)
    bar = base.mark_bar(size=18, cornerRadiusEnd=4, color=LAMP).encode(
        x=x,
        y=y,
        tooltip=[
            alt.Tooltip("name:N", title=" "),
            alt.Tooltip("label:N", title=x_title),
        ],
    )
    text = base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(
        x=x, y=y, text="label:N"
    )
    return _styled(bar + text, 30 * len(table) + 20, region)
