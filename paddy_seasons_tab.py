"""
paddy_seasons_tab.py
====================
Dashboard page "Paddy seasons": drought in Maha (October to March) and Yala (April to September).

Uses only the index tables the dashboard already loads (pages_extra.bundle) and the season rules of
season_summary.py, so the numbers are the same as season_outputs/season_drought_summary.csv.
Nothing in the existing pages is changed; dashboard.py registers this page with two lines (see the report).

    page_paddy_seasons()   the whole page: selectors, Maha/Yala bars, time series with season bands, map
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common
import index_data as D
import pages_extra as PX
import season_summary as SS
import ui
from seasons import MAHA_MONTHS, SEASONS

SEASON_COLOURS = {"Maha": ui.SECONDARY, "Yala": ui.WARNING}    # wet-season blue, dry-season amber (theme.py)
SEASON_SHADE = {"Maha": "rgba(33,113,181,0.16)", "Yala": "rgba(227,162,26,0.22)"}
HOW_TO = [
    "**Maha** is the main paddy season, October to March (north-east monsoon). **Yala** is the second season, "
    "April to September. A Maha season is named by the year it starts: October 2005 to March 2006 is Maha 2005/06.",
    "A month is **dry** when the index is -1 or lower (for MSDI: below the paper's Table 4 dry cut-off). The bars "
    "show how often that happened in each season since 1984.",
    "In the time series, blue bands are Maha and amber bands are Yala.",
    "The map shows the same share for every district; switch between Maha, Yala and all months.",
]


@st.cache_data(show_spinner=False)
def _season_table(index: str, scale: int, version: float) -> pd.DataFrame:
    """All districts' months of one index with season, season_year and dry columns."""
    return SS.with_dry(PX.bundle()["tables"], index, scale)


def season_table(index: str, scale: int) -> pd.DataFrame:
    """The cached season table for the current inputs."""
    return _season_table(index, scale, D.sources_mtime())


def _dry_share(t: pd.DataFrame, which: str) -> pd.DataFrame:
    """% of months dry per district for Maha, Yala or all months."""
    g = t if which == "All months" else t[t["season"] == which]
    return (g.groupby("District")["dry"].apply(lambda x: 100 * x.astype(float).mean())
            .rename("value").reset_index())


def season_bars(t: pd.DataFrame, district: str, label: str):
    """Maha and Yala dry-month share for the district, beside the average of all 25 districts."""
    s = SS.season_stats(t)
    mine = s[s["district"] == district].set_index("season")["% of months dry"]
    avg = s.groupby("season")["% of months dry"].mean()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(SEASONS), y=[mine.get(x) for x in SEASONS], name=district,
                         marker_color=[SEASON_COLOURS[x] for x in SEASONS], text=[f"{mine.get(x):.0f}%" for x in SEASONS],
                         textposition="outside", hovertemplate="%{x}: %{y:.1f}% of months dry<extra>" + district + "</extra>"))
    fig.add_trace(go.Bar(x=list(SEASONS), y=[avg.get(x) for x in SEASONS], name="average of 25 districts",
                         marker_color=ui.NEUTRAL, text=[f"{avg.get(x):.0f}%" for x in SEASONS], textposition="outside",
                         hovertemplate="%{x}: %{y:.1f}% of months dry<extra>all districts</extra>"))
    top = max([v for v in list(mine.values) + list(avg.values) if pd.notna(v)] + [10])
    fig.update_layout(title=f"How often {label} was dry, by season", barmode="group", yaxis_range=[0, top * 1.25])
    return ui.style_fig(fig, 360, x_title="season", y_title="months dry (%)")


def season_timeseries(t: pd.DataFrame, district: str, label: str, years, cut: float | None):
    """The district's index month by month, Maha and Yala shaded, dry line dotted."""
    s = t[t["District"] == district].sort_values("Date")
    if years:
        s = s[(s["Year"] >= years[0]) & (s["Year"] <= years[1])]
    fig = go.Figure(go.Scatter(x=s["Date"], y=s["value"], mode="lines", name=label,
                               line=dict(color=D.INDEX_INFO[label.split("-")[0]]["colour"], width=1.6),
                               customdata=s["season_label"],
                               hovertemplate="%{x|%b %Y} (%{customdata}): %{y:.2f}<extra></extra>"))
    for y in range(int(s["Year"].min()) - 1, int(s["Year"].max()) + 1):
        fig.add_vrect(x0=f"{y}-10-01", x1=f"{y + 1}-04-01", fillcolor=SEASON_SHADE["Maha"], line_width=0, layer="below")
        fig.add_vrect(x0=f"{y + 1}-04-01", x1=f"{y + 1}-10-01", fillcolor=SEASON_SHADE["Yala"], line_width=0, layer="below")
    if cut is not None:
        fig.add_hline(y=cut, line_dash="dot", line_color=ui.DRY_LINE, annotation_text="dry line",
                      annotation_position="bottom left", annotation_font_size=ui.SIZE_S)
    lo, hi = s["Date"].min(), s["Date"].max()
    fig.update_layout(title=f"{label}, {district}: blue = Maha, amber = Yala", xaxis_range=[lo, hi], showlegend=False)
    return ui.style_fig(fig, 380, legend=False, x_title="Year", y_title=f"{label} (index value)")


def page_paddy_seasons():
    """The Paddy seasons page."""
    sel = ui.selection()
    ui.page_header("Paddy seasons: Maha and Yala",
                   "How often each district was in drought during the two cultivation seasons, 1984-2025.")
    with st.expander("How to read this page", icon=":material/help:"):
        st.markdown("\n".join(f"- {x}" for x in HOW_TO))
    import paddy_validation_tab                     # Validation evidence (saved paddy_validation outputs only)
    paddy_validation_tab.render_validation_evidence()
    districts = D.list_districts()
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    district = c1.selectbox("District", districts, index=districts.index(sel["district"]), key="ps_district",
                            help="Starts at the sidebar district.")
    index = c2.segmented_control("Index", ["SPI", "SSI", "MSDI"], default="SPI", key="ps_index",
                                 format_func=lambda i: D.INDEX_INFO[i]["name"],
                                 help="Rainfall, soil moisture, or rainfall + heat.") or "SPI"
    scale = c3.segmented_control("Time window", list(common.SCALES), default=sel["scale"], key="ps_scale",
                                 format_func=lambda k: f"{k} mo", help="3 months matches one cultivation season.") or 3
    label = f"{index}-{scale}"
    t = season_table(index, scale)
    rule = SS.dry_rule(index, scale)
    if t["dry"].isna().all():
        st.info(f"{label}: {rule}, so there are no dry months to count. Choose a 3- or 6-month window for MSDI.")
        return
    cut = common.DRY_THRESHOLD if index != "MSDI" else float(rule.split("<= ")[1].split(" ")[0])
    st.caption(f"Dry month: {rule}. Maha months: {', '.join(str(m) for m in MAHA_MONTHS)}; Yala: 4 to 9. "
               "A 3- or 6-month window counts in the season of the month it ends in.")

    b1, b2 = st.columns([1, 1.6])
    with b1:
        ui.show_chart(season_bars(t, district, label), "Share of months at or below the dry line in each season, "
                      "for this district and on average over all districts.", key="ps_bars")
    with b2:
        ui.show_chart(season_timeseries(t, district, label, sel["years"], cut),
                      "Years shown follow the sidebar. Dips below the dotted line are dry months.", key="ps_ts")

    st.subheader("Across Sri Lanka")
    which = st.segmented_control("Season on the map", ["Maha", "Yala", "All months"], default="Maha", key="ps_map_season",
                                 help="Maha: October to March. Yala: April to September.") or "Maha"
    share = _dry_share(t, which)
    lo, hi = float(share["value"].min()), float(share["value"].max())
    fig = ui.district_map(share, colour_by="value", value_label="% dry", continuous_scale="YlOrBr",
                          value_range=(lo, hi if hi > lo else lo + 1), height=620,
                          title=f"{label}: % of {which if which != 'All months' else 'all'} months dry, 1984-2025")
    ui.show_map(fig, key="ps_map", caption=f"Darker = more often dry in that season. The colours run from the lowest district ({lo:.0f}%) to the "
                                          f"highest ({hi:.0f}%). Hover a district for its value.")
