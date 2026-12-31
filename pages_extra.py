"""
pages_extra.py
==============
Dashboard pages built on the shared index tables (index_data.py) and the
shared look (ui.py).

Where it sits in the pipeline:

    index_data.load_tables  ->  this module  ->  dashboard.py (navigation)

    page_overview        headline status, the map, then national details
    national_map_tab     one GIS map tab, reused by the SPI, SSI and MSDI pages
    ssi_events_tab       SSI drought events only, with no copula or return periods
    page_ssi             the soil-moisture page
    page_compare         SPI vs SSI vs MSDI for a district and nationally

The sidebar (ui.sidebar_controls) supplies district, index, time window and
date range; every function here reads them with ui.selection().

SPI and SSI are dry at or below -1. The published MSDI is not standardised, so
its dry months come from its cut-offs: every table here carries a class and a
dry column, and the pages use those rather than a fixed line.
"""
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import common
import compare_indices as CI
import events_panel
import index_data as D
import thresholds as TH
import ui
import ui_maps
import ui_theme

INDEX_COLOURS = {k: v["colour"] for k, v in D.INDEX_INFO.items()}
MAIN_INDICES = ("SPI", "SSI", "MSDI")
BIG_MAP_ZOOM = 6.85              # the full-width national maps (760 px high): the island fills the height

# Approximate district -> agro-climatic zone (orientation only)
CLIMATE_ZONE = {
    "Colombo": "Wet", "Gampaha": "Wet", "Kalutara": "Wet", "Galle": "Wet", "Matara": "Wet",
    "Kandy": "Wet", "Nuwara Eliya": "Wet", "Ratnapura": "Wet", "Kegalle": "Wet",
    "Kurunegala": "Intermediate", "Matale": "Intermediate", "Badulla": "Intermediate",
    "Moneragala": "Intermediate", "Hambantota": "Intermediate",
    "Jaffna": "Dry", "Kilinochchi": "Dry", "Mannar": "Dry", "Vavuniya": "Dry", "Mullaitivu": "Dry",
    "Trincomalee": "Dry", "Batticaloa": "Dry", "Ampara": "Dry", "Polonnaruwa": "Dry",
    "Anuradhapura": "Dry", "Puttalam": "Dry",
}
ZONE_COLOURS = {"Wet": ui.CLASS_COLOURS["Very wet"], "Intermediate": ui.CLASS_COLOURS["Moderately wet"],
                "Dry": ui.CLASS_COLOURS["Severely dry"]}


# ============================================================================= data access

@st.cache_resource(show_spinner="Preparing drought indices for all 25 districts (first run only)...")
def _bundle(version: float) -> dict:
    """Index tables for this version of the inputs (rebuilt when a source file changes)."""
    return D.load_tables()


def bundle() -> dict:
    """The current index tables bundle (see index_data.build_tables)."""
    return _bundle(D.sources_mtime())


@st.cache_resource(show_spinner=False)
def _classified(index: str, scale: int, version: float) -> pd.DataFrame:
    """One table with its classes, for this version of the inputs."""
    return D.classified_table(bundle()["tables"][(index, scale)], index, scale)


def table(index: str, scale: int) -> pd.DataFrame | None:
    """Long table of one index and scale for all districts, or None if missing."""
    if (index, scale) not in bundle()["tables"]:
        return None
    return _classified(index, scale, D.sources_mtime())


def class_order(index: str) -> list[str]:
    """The classes of one index, driest first."""
    return ui.MSDI_CLASS_ORDER if index == "MSDI" else ui.CLASS_ORDER


def latest_date(index: str = "SPI", scale: int = 1) -> pd.Timestamp:
    """Last month with data."""
    return table(index, scale).dropna(subset=["value"])["Date"].max()


def snapshot(index: str, scale: int, year: int, month: int) -> pd.DataFrame | None:
    """All districts for one month: District, value, class."""
    t = table(index, scale)
    if t is None:
        return None
    return t[(t["Year"] == year) & (t["Month"] == month)].dropna(subset=["value"])


def district_series(index: str, scale: int, district: str) -> pd.DataFrame:
    """Date, Year, Month and value of one index for one district."""
    t = table(index, scale)
    return t[t["District"] == district][["Date", "Year", "Month", "value"]]


def month_controls(key: str, show_colour: bool = True):
    """Year, month (and colour mode) in one row. Returns (year, month, colour)."""
    last = latest_date()
    years = list(range(common.START_YEAR, last.year + 1))
    cols = st.columns([1, 1, 1.4] if show_colour else [1, 1])
    year = cols[0].selectbox("Year", years, index=len(years) - 1, key=f"{key}_y")
    month = cols[1].selectbox("Month", list(range(1, 13)), index=last.month - 1, key=f"{key}_m",
                              format_func=lambda m: calendar.month_name[m])
    colour = "class"
    if show_colour:
        colour = {"Drought class": "class", "Index value": "value"}[
            cols[2].segmented_control("Colour by", ["Drought class", "Index value"],
                                      default="Drought class", key=f"{key}_c") or "Drought class"]
    return year, month, colour


# ============================================================================= map + ranking

def _class_counts_chart(s: pd.DataFrame, index: str):
    """Horizontal bars: number of districts in each drought class."""
    counts = s["class"].value_counts().reindex(class_order(index)).fillna(0).astype(int)
    fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h",
                           marker_color=[ui.CLASS_COLOURS[c] for c in counts.index],
                           marker_line=dict(color="white", width=2),
                           text=counts.values, textposition="outside",
                           hovertemplate="%{y}: %{x} districts<extra></extra>"))
    fig.update_layout(title="Districts per class", yaxis=dict(autorange="reversed"),
                      xaxis=dict(range=[0, max(counts.max() * 1.25, 5)]))
    return ui.style_fig(fig, 300, legend=False, x_title="number of districts", y_title="")


def _ranking_chart(s: pd.DataFrame, label: str, index: str):
    """Every district's value, driest at the top, coloured by class."""
    rank = s.sort_values("value").assign(**{"class": lambda t: t["class"].fillna("No data")})
    fig = go.Figure(go.Bar(x=rank["value"], y=rank["District"], orientation="h",
                           marker_color=[ui.CLASS_COLOURS.get(c, "#ccc") for c in rank["class"]],
                           marker_line=dict(color="white", width=1),
                           customdata=rank["class"],
                           hovertemplate="%{y}: %{x:.2f} (%{customdata})<extra></extra>"))
    if index != "MSDI":                         # MSDI cut-offs differ by district, so no single line
        fig.add_vline(x=-1, line_dash="dot", line_color=ui.DRY_LINE)
    fig.update_layout(title="All districts, driest first", yaxis=dict(autorange="reversed"))
    unit = "index value" if index == "MSDI" else "standard deviations"
    return ui.style_fig(fig, 580, legend=False, x_title=f"{label} ({unit})", y_title="")


def has_classes(index: str, scale: int) -> bool:
    """True when this index and window has drought classes (the paper gives the one-month MSDI none)."""
    return not monthly_classes(index, scale)["class"].isna().all()


def animate_switch(index: str, scale: int, key: str, enabled: bool = True) -> bool:
    """The "Animate over time" switch (off by default) above the national map. Returns True when the map should
    be the animated one. It is greyed out where there is nothing to animate (climate zones, MSDI-1)."""
    can = enabled and has_classes(index, scale)
    on = st.toggle("Animate over time", value=False, key=f"{key}_animate", disabled=not can,
                   help="Off: the map of the chosen month. On: the same map with Play, Pause and a month slider, "
                        "starting at the chosen month and coloured by drought class." if can else
                        "Nothing to animate here: the climate zones do not change, and the one-month MSDI has no "
                        "drought classes.")
    return bool(on and can)


def map_with_ranking(index: str, s: pd.DataFrame, scale: int, colour: str, year: int, month: int, key: str,
                     height: int = 760, animate: bool = False):
    """The one national map of a page: the static map of the chosen month, or (animate) the animated map starting
    at that month, then the class legend and the basemap credit line once, then the class counts and the ranking
    of the chosen month side by side."""
    info = D.INDEX_INFO[index]
    label = f"{index}-{scale}"
    when = ui.month_label(year, month)
    fig = animated_map_figure(index, scale, year, month, height) if animate else None
    if fig is not None:
        ui.show_map(fig, key=f"{key}_map_anim", legend=class_order(index),
                    caption=f"Press Play to step through the months from {when}, or drag the slider to any month; "
                            "after the last month it plays once more from the first. Colours are the drought "
                            "classes of the static map" + (" (the animation always shows classes, not values)."
                                                           if colour == "value" else "."))
    else:
        fig = ui.district_map(s, colour_by=colour, height=height, value_label=label, class_order=class_order(index),
                              title=f"{info['name']}, {when}, {scale}-month window", when=when, zoom=BIG_MAP_ZOOM)
        if colour == "class":
            fig.update_layout(showlegend=False)          # the class legend sits under the map
        ui.show_map(fig, key=f"{key}_map", legend=class_order(index) if colour == "class" else None,
                    caption=("Classes use the paper's Table 4 cut-offs, the same for every district. "
                             if index == "MSDI" else "Brown districts are drier than normal for this time of "
                             "year, blue ones wetter. ") + "Hover a district for its value; scroll to zoom.")
    c1, c2 = st.columns(2)
    with c1:
        ui.show_chart(_class_counts_chart(s, index), key=f"{key}_counts")
    with c2:
        ui.show_chart(_ranking_chart(s, label, index),
                      "Bar colours are each district's class." if index == "MSDI" else
                      "Bars left of the dotted line (-1) are districts in drought.", key=f"{key}_rank")


def national_map_tab(index: str, key: str, note_text: str = "", scale: int | None = None):
    """GIS map tab of one index for a chosen month, or the climate zones. Top to bottom: the controls (year,
    month, colour, view), the "Animate over time" switch, the one map, its legend and credit line, the charts of
    the chosen month and the note.

    scale: the time window, from the sidebar unless given (MSDI has its own T).
    """
    scale = scale or ui.selection()["scale"]
    st.markdown("<div class='side-h'>Month and view of the map</div>", unsafe_allow_html=True)
    year, month, colour = month_controls(key)
    view = st.segmented_control("Show", ["Drought index", "Climate zones"], default="Drought index",
                                key=f"{key}_view") or "Drought index"
    animate = animate_switch(index, scale, key, enabled=view == "Drought index")
    if view == "Climate zones":
        z = pd.DataFrame({"District": list(CLIMATE_ZONE), "zone": list(CLIMATE_ZONE.values())})
        fig = ui.district_map(z, class_col="zone", class_order=list(ZONE_COLOURS),
                              class_colours={**ZONE_COLOURS, "No data": ui.CLASS_COLOURS["No data"]}, height=760,
                              zoom=BIG_MAP_ZOOM,
                              discrete_title="Climate zone", title="Agro-climatic zones (simplified)")
        fig.update_layout(showlegend=False)
        ui.show_map(fig, key=f"{key}_zones", legend=["Dry", "Intermediate", "Wet"], legend_colours=ZONE_COLOURS,
                    caption="One zone per district, for orientation only: real zone boundaries cut across "
                            "districts. Most drought-prone paddy land is in the Dry Zone.")
        return
    s = snapshot(index, scale, year, month)
    if s is None or s.empty:
        st.warning(f"No {index} values for this month.")
        return
    map_with_ranking(index, s, scale, colour, year, month, key, animate=animate)
    if note_text:
        ui.note(note_text)


# ============================================================================= animated national map

@st.cache_data(show_spinner=False)
def _monthly_classes(index: str, scale: int, version: float) -> pd.DataFrame:
    """Every month of one index and window for every district: Date, District, value and class, from the same
    classified table the static national map reads (table()). Months without a value are left out, as on the map."""
    t = table(index, scale)
    t = t.dropna(subset=["value"])[["Date", "District", "value", "class"]].copy()
    return t.sort_values(["Date", "District"]).reset_index(drop=True)


def monthly_classes(index: str, scale: int) -> pd.DataFrame:
    """The cached month-by-month classes for this version of the inputs."""
    return _monthly_classes(index, scale, D.sources_mtime())


def animated_map_figure(index: str, scale: int, year: int | None = None, month: int | None = None,
                        height: int = 760) -> go.Figure | None:
    """The animated national map (see _animated_map_figure), cached per index, window and input version.
    With a year and month it starts there (start_at); without, at the first month of the data."""
    fig = _animated_map_figure(index, scale, height, D.sources_mtime())   # st.cache_data hands out a fresh copy
    if fig is None or year is None or month is None:
        return fig
    return start_at(fig, f"{year:04d}-{month:02d}")


def start_at(fig: go.Figure, name: str) -> go.Figure:
    """Make the animated map open at the frame of this month ("YYYY-MM"; the first later month if it has no frame):
    the map shows that month's classes, the slider stands on it, and Play runs from there to the last month and
    then once more from the first. Play resumes after a paused or dragged-to month (Plotly's fromcurrent)."""
    names = [f.name for f in fig.frames]
    i = next((k for k, n in enumerate(names) if n >= name), len(names) - 1)
    fig.data[0].z = fig.frames[i].data[0].z
    fig.data[0].customdata = fig.frames[i].data[0].customdata
    fig.layout.sliders[0].active = i
    play = fig.layout.updatemenus[0].buttons[0]
    # Plotly plays a frame list in order; before any frame was shown it would start at the list's first entry, so
    # the list starts at this month. The full list after it lets Play resume from a month earlier than this one.
    play.args = [names[i:] + names, play.args[1]]
    return fig


@st.cache_data(show_spinner="Preparing the month-by-month map...")
def _animated_map_figure(index: str, scale: int, height: int, version: float) -> go.Figure | None:
    """National map with a month slider and Play / Pause: the districts take the class colour of each month in
    turn, from the first month of the data to the last (start_at moves the start). None if this index and window
    has no classes.

    One map trace holds the district shapes; each frame only carries the 25 class codes and hover values, so
    about 500 frames stay light. The class of a district and month is exactly the static map's (same table)."""
    t = monthly_classes(index, scale)
    if t["class"].isna().all():
        return None
    gj, lab = ui.district_geojson()
    names = list(lab["District"])
    order = class_order(index) + ["No data"]
    code = {c: i for i, c in enumerate(order)}
    n = len(order)
    scale_c = []                                       # one flat colour band per class code
    for i, c in enumerate(order):
        scale_c += [[i / n, ui.CLASS_COLOURS[c]], [(i + 1) / n, ui.CLASS_COLOURS[c]]]
    hover = (f"<b>%{{location}}</b><br>{index}-{scale}: %{{customdata[0]:.2f}}<br>Class: %{{customdata[1]}}"
             "<br>Month: %{customdata[2]}<extra></extra>")

    def month_arrays(g: pd.DataFrame):
        """Class codes and hover data of one month, in the order of the district shapes."""
        g = g.set_index("District").reindex(names)
        cls = g["class"].fillna("No data")
        when = g["Date"].dropna().iloc[0].strftime("%b %Y")
        return ([code[c] for c in cls],
                np.column_stack([g["value"].to_numpy(float), cls.to_numpy(str), np.full(len(names), when)]))

    months = list(t.groupby("Date", sort=True))
    frames, steps = [], []
    for date, g in months:
        z, cd = month_arrays(g)
        name = date.strftime("%Y-%m")
        frames.append(go.Frame(name=name, data=[go.Choroplethmap(z=z, customdata=cd)], traces=[0]))
        steps.append(dict(method="animate", label=date.strftime("%b %Y"),
                          args=[[name], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                             transition=dict(duration=0))]))
    z0, cd0 = month_arrays(months[0][1])
    fig = go.Figure(
        data=[go.Choroplethmap(geojson=gj, locations=names, z=z0, customdata=cd0, colorscale=scale_c,
                               zmin=-0.5, zmax=n - 0.5, showscale=False, hovertemplate=hover,
                               marker=dict(line=dict(width=0.8, color="white"))),
              go.Scattermap(lat=lab["lat"], lon=lab["lon"], mode="text", text=lab["District"],
                            textfont=dict(size=ui.SIZE_S, color=ui.INK), hoverinfo="skip", showlegend=False)],
        frames=frames)
    play = dict(frame=dict(duration=350, redraw=True), fromcurrent=True, transition=dict(duration=0))
    pause = dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=38, b=0), paper_bgcolor=ui.CARD, font=dict(family=ui.FONT, color=ui.INK),
        title=dict(text=f"{D.INDEX_INFO[index]['name']}, month by month, {scale}-month window", x=0.01,
                   font=dict(size=ui.SIZE_M, color=ui.INK)),
        map=dict(center=ui.SRI_LANKA_CENTER, zoom=BIG_MAP_ZOOM), showlegend=False,
        updatemenus=[dict(type="buttons", direction="left", x=0.01, y=0.02, xanchor="left", yanchor="bottom",
                          showactive=False, bgcolor=ui.CARD, bordercolor=ui.BORDER, font=dict(size=ui.SIZE_S),
                          buttons=[dict(label="Play", method="animate", args=[None, play]),
                                   dict(label="Pause", method="animate", args=[[None], pause])])],
        sliders=[dict(active=0, steps=steps, x=0.16, len=0.56, y=0.02, yanchor="bottom", pad=dict(t=0, b=0),
                      bgcolor=ui.BORDER, bordercolor=ui.BORDER, activebgcolor=ui.PRIMARY,
                      ticklen=0, minorticklen=0, tickcolor="rgba(0,0,0,0)",     # no tick per month (about 500)
                      font=dict(size=ui.SIZE_S, color="rgba(0,0,0,0)"),          # 500 step labels hidden
                      currentvalue=dict(prefix="Month: ", font=dict(size=ui.SIZE_M, color=ui.INK)),
                      transition=dict(duration=0))])
    return fig


# ============================================================================= overview

def _headline_cards(snaps: dict[str, pd.DataFrame]) -> pd.Series:
    """KPI cards per index plus 'flagged by 2+ indices'. Returns the per-district vote count."""
    cards = []
    for i, s in snaps.items():
        worst = s.loc[s["value"].idxmin()]
        n = int(s["dry"].sum())
        rule = "by Table 4" if i == "MSDI" else "≤ -1"
        cards.append({"label": D.INDEX_INFO[i]["name"], "sentence": n == 0,
                      "value": "No district is in drought this month" if n == 0 else f"{n} of {len(s)} districts",
                      "sub": ("" if n == 0 else f"in drought ({rule}). ")
                             + f"Lowest: <b>{worst['District']}</b> ({worst['value']:+.2f})"})
    flags = pd.concat([s[["District", "dry"]] for s in snaps.values()])
    votes = flags.groupby("District")["dry"].sum()
    multi = votes[votes >= 2].sort_values(ascending=False)
    cards.append({"label": "Flagged by 2+ indices", "sentence": not len(multi),
                  "value": f"{len(multi)} districts" if len(multi) else "No district is flagged by two or more indices",
                  "sub": ", ".join(multi.index[:4]) + ("..." if len(multi) > 4 else "") if len(multi)
                  else "No district has a drought signal from two indices."})
    ui.kpi_cards(cards)
    st.write("")
    return votes


def _small_maps(snaps: dict, scale: int, colour: str, when: str | None = None):
    """The three indices side by side for the same month."""
    labels = st.toggle("District names on maps", value=False, key="ov_labels")
    cols = st.columns(len(snaps))
    for col, (i, s) in zip(cols, snaps.items()):
        with col:
            fig = ui.district_map(s, colour_by=colour, height=500, labels=labels, zoom=5.95, class_order=class_order(i),
                                  title=D.INDEX_INFO[i]["name"], value_label=f"{i}-{scale}", when=when)
            fig.update_layout(showlegend=False)
            ui.show_map(fig, key=f"ov_map_{i}", caption=D.INDEX_INFO[i]["what"], credit=False)   # once per page
    if colour == "class":                               # one small legend under the row, dry to wet
        ui.class_legend()
        if "MSDI" in snaps:
            ui.class_legend(ui.MSDI_CLASS_ORDER)


def _agreement(snaps: dict, votes: pd.Series):
    """Every district's values side by side, with the number of indices that show drought."""
    ui.note("Each index looks at drought from a different angle: <b>SPI</b> the rain that fell, "
            "<b>SSI</b> the water left in the root zone, <b>MSDI</b> rainfall together with temperature.")
    tab = pd.DataFrame({i: s.set_index("District")["value"] for i, s in snaps.items()}).round(2)
    tab["indices in drought"] = votes
    st.dataframe(tab.sort_values(list(snaps)[0]).style.background_gradient(
        cmap=_diverging_cmap(), vmin=-2.5, vmax=2.5, subset=list(snaps))
        .format("{:+.2f}", subset=list(snaps)).format("{:.0f}", subset=["indices in drought"]),
        use_container_width=True, height=470)


def _diverging_cmap():
    """The site's dry-to-wet class scale (ui.DIVERGING) as a matplotlib colour map, for coloured table cells."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("drought", [(pos, c) for pos, c in ui.DIVERGING])


def _national_history(snaps: dict, scale: int, years: tuple[int, int]):
    """Drought extent over time and the district x year drought calendar."""
    # The paper gives the one-month MSDI no classes, so it has no dry months to count
    full = {i: table(i, scale) for i in snaps if i != "MSDI" or TH.cutoff(scale)}
    smooth = st.toggle("Smooth (6-month average)", value=True, key="ov_smooth")
    ui.show_chart(ui.drought_extent_chart(full, INDEX_COLOURS, years, smooth=6 if smooth else 1),
                  "Peaks are national droughts. Shaded bands are the documented North Central droughts; most of them "
                  "line up with a peak.")
    tabs = st.tabs([D.INDEX_INFO[i]["name"] for i in full])
    for tb, i in zip(tabs, full):
        with tb:
            rule = "at or below the Table 4 dry cut-off" if i == "MSDI" else "≤ -1"
            ui.show_chart(ui.drought_calendar(full[i], f"Drought calendar: months per year with "
                                                       f"{i}-{scale} {rule}", years),
                          "Dark cells are dry years in that district. Vertical dark stripes are "
                          "island-wide droughts.", key=f"cal_{i}")


def _animation(scale: int, year: int):
    """Animated map of one year month by month for the sidebar index."""
    ai = ui.selection()["index"]
    ay = st.selectbox("Year to play", list(range(common.START_YEAR, latest_date().year + 1)),
                      index=year - common.START_YEAR, key="ov_anim_y")
    t = table(ai, scale)
    t = t[t["Year"] == ay].dropna(subset=["value"]).copy()
    t["Month name"] = t["Month"].map(lambda m: calendar.month_abbr[m])
    gj, _ = ui.district_geojson()
    fig = px.choropleth_map(t, geojson=gj, locations="District", color="value",
                            animation_frame="Month name", hover_name="District",
                            color_continuous_scale=ui.DIVERGING, range_color=ui.VALUE_RANGE,
                            map_style="carto-positron", center=ui.SRI_LANKA_CENTER, zoom=6.1,
                            opacity=0.88, labels={"value": f"{ai}-{scale}"})
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0))
    ui.show_map(fig, key="ov_anim", caption=f"{D.INDEX_INFO[ai]['name']} through {ay} (index chosen in "
                                            "the sidebar). Press play to watch a drought spread or ease.")


def page_overview():
    """Overview: the controls and the one national map with its charts first, then the headline cards, the
    district status, and national details."""
    sel = ui.selection()
    scale = sel["scale"]
    ui.page_header("Sri Lanka drought overview",
                   "Rainfall, soil moisture and combined rainfall + heat drought for all 25 districts, "
                   "1984-2025, from NASA POWER data.",
                   note="Monthly values from satellite data, with a 12-month outlook on the Forecast page.")
    st.markdown("<div class='side-h'>Month and colour of the maps</div>", unsafe_allow_html=True)
    year, month, colour = month_controls("ov")
    when = ui.month_label(year, month)
    snaps = {i: snapshot(i, scale, year, month) for i in MAIN_INDICES}
    snaps = {i: s for i, s in snaps.items() if s is not None and len(s)}
    if not snaps:
        st.warning("No index values for this month.")
        return
    idx = sel["index"] if sel["index"] in snaps else list(snaps)[0]
    animate = animate_switch(idx, scale, "ov_main")

    if scale == 1:
        st.caption("The paper gives the one-month MSDI no classes, so at this window it shows values only.")

    # 1. The one national map: the index chosen in the sidebar, static or animated
    st.subheader(f"Map: {D.INDEX_INFO[idx]['name']} (change the index in the sidebar)")
    map_with_ranking(idx, snaps[idx], scale, colour, year, month, "ov_main", animate=animate)
    _glance(sel["index"], scale)

    # 2. Headline numbers, then the map of every district's status and the panel of the one picked on it
    votes = _headline_cards(snaps)
    st.subheader(f"Drought status by district, {when}, {scale}-month window")
    _district_status(snaps, votes, scale, year, month)

    # 3. Details
    st.divider()
    st.subheader("Details")
    with st.expander("The three indices side by side", expanded=True):
        _small_maps(snaps, scale, colour, when)
    with st.expander("All districts in one table"):
        _agreement(snaps, votes)
    with st.expander("How much of Sri Lanka was in drought, and when?", expanded=True):
        _national_history(snaps, scale, sel["years"])
    # The former "Play a year month by month" expander (_animation) is no longer drawn: the "Animate over time"
    # switch above the national map replaces it.


# ============================================================================= at a glance (Overview, redesign)

# Plain words for the Forecast page's tile colours (forecast_v2_intervals_page.tile_status)
SHARPER_WORDS = {"green": "range sharper than climatology", "amber": "range only slightly sharper than climatology",
                 "red": "range not clearly sharper than climatology"}


def _forecast_outlook(index: str, scale: int) -> dict:
    """The forecast card, from the saved live direct forecast (the file the Forecast page reads): for the first
    forecast month, the number of districts whose chance of a dry month is above 50% (the saved "probability dry"
    column, as before), and in words the Forecast page's tile for lead 1 (interval skill of the 90% range).
    Uses the forecast of the same index and window when it exists, otherwise SPI-3."""
    import forecast_v2_intervals_page as FV
    t = FV.tables()
    live = t.get("live")
    if live is None or live.empty:
        return {"label": "Forecast outlook", "value": "not available", "sub": "No saved forecast file."}
    key = f"{index}{scale}" if f"{index}{scale}" in set(live["index"]) else "SPI3"
    first = live[(live["index"] == key) & (live["lead"] == 1)]
    n_dry = int((first["probability dry"] > 0.5).sum())
    month = pd.Period(first["month"].iloc[0], freq="M")
    status = FV.tile_status(t, key)
    st_key = "na" if status is None else status.loc[status["lead"] == 1, "status"].iloc[0]
    words = SHARPER_WORDS.get(st_key, "range check not available")
    return {"label": f"Forecast, {month.strftime('%B %Y')}", "sentence": n_dry == 0,
            "value": "No district is likely dry" if n_dry == 0 else f"{n_dry} of {first['district'].nunique()} districts",
            "sub": ("" if n_dry == 0 else "likely dry, ") + f"{FV.INDEX_NAMES[key]}, chance above 50%; {words} "
                                                            "at 1 month ahead"}


def _glance(index: str, scale: int):
    """Four cards for the latest month of data: the month, districts in drought, the driest district and the
    forecast outlook. Only values the app already computes are shown."""
    last = latest_date(index, scale)
    s = snapshot(index, scale, last.year, last.month)
    when = ui.month_label(last.year, last.month)
    label = f"{index}-{scale}"
    cards = [{"label": "Latest month of data", "value": when,
              "sub": f"{D.INDEX_INFO[index]['name']}, {scale}-month window (change both in the sidebar)"}]
    if s is None or s.empty:
        cards += [{"label": "Districts in drought", "value": "not available", "sub": ""},
                  {"label": "Driest district", "value": "not available", "sub": ""}]
    else:
        dry = s["dry"].fillna(False).astype(bool) if "dry" in s else s["value"] <= common.DRY_THRESHOLD
        rule = "below the Table 4 dry cut-off" if index == "MSDI" else "index -1 or lower"
        n = int(dry.sum())
        no_classes = index == "MSDI" and s["class"].isna().all()
        cards.append({"label": "Districts in drought", "sentence": no_classes or n == 0,
                      "value": ("no classes" if no_classes else
                                "No district is in drought this month" if n == 0 else f"{n} of {len(s)}"),
                      "sub": ("The paper gives the 1-month MSDI no classes." if no_classes else
                              f"{label}, {rule}")})
        w = s.loc[s["value"].idxmin()]
        cls = w["class"] if isinstance(w.get("class"), str) else "No data"
        cards.append({"label": "Driest district", "value": w["District"],
                      "sub": f"{label} {w['value']:+.2f}, {cls}"})
    cards.append(_forecast_outlook(index, scale))
    ui_theme.glance_cards(cards)
    st.write("")


# ============================================================================= district status (Overview)

# Plain words for the SPI and SSI classes
CLASS_WORDS = {"Extremely dry": "far below normal", "Severely dry": "well below normal", "Moderately dry": "below normal",
               "Near normal": "close to normal", "Moderately wet": "above normal", "Very wet": "well above normal",
               "Extremely wet": "far above normal"}
VOTE_NAMES = {0: "No index in drought", 1: "One index", 2: "Two indices", 3: "All three indices"}
VOTE_COLOURS = {"No index in drought": ui.CLASS_COLOURS["Near normal"], "One index": ui.CLASS_COLOURS["Moderately dry"],
                "Two indices": ui.CLASS_COLOURS["Severely dry"], "All three indices": ui.CLASS_COLOURS["Extremely dry"],
                "No data": ui.CLASS_COLOURS["No data"]}
NO_CLASS = ui.CLASS_COLOURS["No data"]      # grey for a value without a class
INDEX_NAMES = {"SPI": "Rainfall", "SSI": "Soil moisture", "MSDI": "Rainfall + temperature"}


def _status_map(votes: pd.Series, picked: str):
    """Districts coloured by how many indices show drought, with the picked district outlined."""
    v = votes.reindex(sorted(votes.index)).rename("n").reset_index()
    v["status"] = v["n"].astype(int).map(VOTE_NAMES)
    fig = ui.district_map(v, class_col="status", class_order=list(VOTE_NAMES.values()), class_colours=VOTE_COLOURS,
                          height=600, labels=True, zoom=6.25, discrete_title="Indices in drought")
    fig.update_layout(showlegend=False)              # the legend sits under the map (_district_status)
    gj, _ = ui.district_geojson()
    fig.add_trace(go.Choroplethmap(geojson=gj, locations=[picked], z=[1], colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                                   showscale=False, marker_line_width=3.5, marker_line_color=ui.INK, hoverinfo="skip"))
    # A click selects a district; keep the others at full colour, the outline marks the picked one
    fig.update_traces(unselected=dict(marker=dict(opacity=1)), selector=dict(type="choroplethmap"))
    return fig


def _picked_district(sidebar_district: str) -> str:
    """The district shown in the panel: the last one clicked on the map, or the sidebar district.

    A new click wins. A change of the sidebar district also wins, so the two never fight.
    """
    ss = st.session_state
    if ss.get("ov_sidebar_seen") != sidebar_district:
        ss["ov_sidebar_seen"] = sidebar_district
        ss["ov_pick"] = sidebar_district
    state = ss.get("ov_status")
    points = list(state["selection"]["points"]) if state and state.get("selection") else []
    names = list(ui.district_geojson()[1]["District"])
    # The district shapes and their name labels come first and second, in the same order
    clicked = {p.get("location") or names[int(p["point_index"])] for p in points
               if p.get("curve_number", 0) in (0, 1) and p.get("point_index") is not None}
    seen = set(ss.get("ov_click_seen", ()))
    new = sorted(clicked - seen)          # the selection can still hold the earlier click
    if new:
        ss["ov_pick"] = new[0]
    ss["ov_click_seen"] = tuple(sorted(clicked))
    return ss.get("ov_pick", sidebar_district)


def _plain_sentence(index: str, cls, scale: int) -> str:
    """One sentence that says what this index shows for the month."""
    span = "this month" if scale == 1 else f"the last {scale} months"
    if index == "SPI":
        return f"Rainfall over {span} was {CLASS_WORDS.get(cls, 'not available')}."
    if index == "SSI":
        return f"Root-zone soil moisture over {span} was {CLASS_WORDS.get(cls, 'not available')}."
    if not isinstance(cls, str):
        return "The paper gives the one-month MSDI no classes, so only its value is shown."
    return {"Extremely dry": "The combined rainfall and temperature index is in the Extremely dry class.",
            "Dry": "The combined rainfall and temperature index is in the Dry class.",
            "Normal": "The combined rainfall and temperature index shows no drought."}[cls]


def _scale_segments(index: str, scale: int) -> tuple[float, float, list]:
    """(low end, high end, [(from, to, colour)]) of the coloured scale bar of one index."""
    if index != "MSDI":
        cuts = [(-3.0, -2.0, "Extremely dry"), (-2.0, -1.5, "Severely dry"), (-1.5, -1.0, "Moderately dry"),
                (-1.0, 1.0, "Near normal"), (1.0, 1.5, "Moderately wet"), (1.5, 2.0, "Very wet"), (2.0, 3.0, "Extremely wet")]
        return -3.0, 3.0, [(a, b, ui.CLASS_COLOURS[c]) for a, b, c in cuts]
    cut = TH.cutoff(scale)
    if cut is None:
        return -4.0, 1.0, [(-4.0, 1.0, NO_CLASS)]
    extreme, dry = cut
    low = extreme - 0.8
    return low, 1.0, [(low, extreme, ui.CLASS_COLOURS["Extremely dry"]), (extreme, dry, ui.CLASS_COLOURS["Dry"]),
                      (dry, 1.0, ui.CLASS_COLOURS["Normal"])]


def _scale_bar(index: str, scale: int, value: float) -> str:
    """HTML of a coloured bar with a marker at this value, drier to the left."""
    low, high, segments = _scale_segments(index, scale)
    pos = lambda v: 100 * (min(max(v, low), high) - low) / (high - low)
    stops = ", ".join(f"{c} {pos(a):.1f}%, {c} {pos(b):.1f}%" for a, b, c in segments)
    # A low MSDI can come from low rain or from low temperature, so its ends are not called drier and wetter
    ends = ("lower", "higher") if index == "MSDI" else ("drier", "wetter")
    return (f"<div class='dp-bar' style='background:linear-gradient(90deg, {stops})'>"
            f"<span class='dp-mark' style='left:{pos(value):.1f}%'></span></div>"
            f"<div class='dp-ends'><span>{ends[0]}</span><span>{ends[1]}</span></div>")


def _recent_cells(index: str, scale: int, district: str, year: int, month: int) -> str:
    """HTML of the last 12 months as small squares coloured by class, the chosen month last."""
    t = table(index, scale)
    t = t[(t["District"] == district) & (t["Date"] <= pd.Timestamp(year, month, 1))].dropna(subset=["value"]).tail(12)
    cells = []
    for _, r in t.iterrows():
        cls = r.get("class")
        colour = ui.CLASS_COLOURS.get(cls, NO_CLASS) if isinstance(cls, str) else NO_CLASS
        label = f"{r['Date']:%b %Y}: {r['value']:+.2f}" + (f", {cls}" if isinstance(cls, str) else "")
        cells.append(f"<span title='{label}' style='background:{colour}'></span>")
    first = t["Date"].iloc[0] if len(t) else None
    span = f"{first:%b %Y} to {ui.month_label(year, month)}" if first is not None else ""
    return f"<div class='dp-cells'>{''.join(cells)}</div><div class='dp-ends'><span>{span}</span><span>last 12 months</span></div>"


def _district_panel(snaps: dict, votes: pd.Series, district: str, scale: int, year: int, month: int):
    """The panel for one district: how many indices show drought, then each index in plain words."""
    n = int(votes.get(district, 0))
    status = VOTE_NAMES[n]
    count = {0: "No index shows drought", 1: "One index shows drought", 2: "Two indices show drought",
             3: "All three indices show drought"}[n]
    rows = []
    for i, s in snaps.items():
        r = s[s["District"] == district]
        if r.empty:
            continue
        value, cls = float(r["value"].iloc[0]), r["class"].iloc[0]
        pill = cls if isinstance(cls, str) else "No class"
        colour = ui.CLASS_COLOURS.get(pill, NO_CLASS)
        rows.append(
            f"<div class='dp-row' style='--accent:{INDEX_COLOURS[i]}'>"
            f"<div class='dp-top'><span class='dp-lab'>{INDEX_NAMES[i]} <small>{i}-{scale}</small></span>"
            f"<span class='dp-pill' style='background:{colour};color:{ui.text_colour_on(colour)}'>{pill}</span>"
            f"<span class='dp-val'>{value:+.2f}</span></div>"
            f"<div class='dp-text'>{_plain_sentence(i, cls, scale)}</div>"
            f"{_scale_bar(i, scale, value)}{_recent_cells(i, scale, district, year, month)}</div>")
    head = (f"<div class='dp-head'><div><div class='dp-name'>{district}</div>"
            f"<div class='dp-sub'>{TH.PROVINCE_OF.get(district, '')} Province, {ui.month_label(year, month)}, "
            f"{scale}-month window</div></div>"
            f"<span class='dp-status' style='background:{VOTE_COLOURS[status]};color:{ui.text_colour_on(VOTE_COLOURS[status])}'>"
            f"{count}</span></div>")
    st.markdown(f"<div class='dp'>{head}{''.join(rows)}</div>", unsafe_allow_html=True)


def _district_status(snaps: dict, votes: pd.Series, scale: int, year: int, month: int):
    """Map of how many indices show drought, and the panel of the district picked on it."""
    picked = _picked_district(ui.selection()["district"])
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.plotly_chart(ui_maps.apply_basemap(_status_map(votes, picked)), use_container_width=True, key="ov_status",
                        on_select="rerun", selection_mode="points", theme=None,
                        config={"scrollZoom": True, "displaylogo": False})
        ui.class_legend([c for c in VOTE_NAMES.values()], VOTE_COLOURS)   # credit line: once, under the national map
        st.caption("Click a district to see its values. The sidebar district is shown first.")
    with c2:
        _district_panel(snaps, votes, picked, scale, year, month)


# ============================================================================= SSI events

@st.cache_data(show_spinner=False)
def _ssi_events(district: str, scale: int, version: float) -> pd.DataFrame:
    """SSI drought events for one district and scale, cached per input version."""
    return D.index_events(district_series("SSI", scale, district)[["Year", "Month", "value"]])


def ssi_events_tab(district: str, scale: int, key: str):
    """SSI drought events for one district and scale: runs below 0, with no copula or return periods."""
    ev = _ssi_events(district, scale, D.sources_mtime())
    st.markdown(f"**{district}, SSI-{scale}.** Each continuous run of months with the index below 0 is one drought "
                "event: its **duration** is the number of months and its **severity** the sum of the distance below 0.")
    events_panel.render_events(ev, f"SSI-{scale}", key)


# ============================================================================= SSI page

def _spi_by_scale(district: str, compute_spi_series) -> dict:
    """{1: SPI-1, 3: SPI-3, 6: SPI-6} as date-indexed Series, for the SSI lag analysis."""
    out = {}
    for k in common.SCALES:
        spi_df = compute_spi_series(district, k)
        out[k] = spi_df.set_index(pd.to_datetime(spi_df[["Year", "Month"]].assign(day=1)))[f"SPI{k}"].dropna()
    return out


def page_ssi(render_soil_moisture_tab, render_validation_tab, compute_spi_series):
    """Soil-moisture page: national map, district analysis, events, SPI vs SSI check."""
    sel = ui.selection()
    district, scale = sel["district"], sel["scale"]
    ui.page_header("Soil moisture drought (SSI)",
                   "Standardized Soil Moisture Index from NASA POWER root-zone soil wetness (GWETROOT). "
                   f"District and time window come from the sidebar ({district}, {scale} months).")
    t_map, t_district, t_events, t_val = st.tabs(
        ["National map", "District analysis", "Drought events", "SPI vs SSI validation"])
    with t_map:
        national_map_tab("SSI", "ssi_nat", "SSI reacts more slowly than SPI: soil keeps the memory of "
                                           "past rain, so soil droughts are fewer but last longer.")
    with t_district:
        render_soil_moisture_tab(district, _spi_by_scale(district, compute_spi_series), scale, sel["years"])
    with t_events:
        ssi_events_tab(district, scale, f"ssi_ev_{district}_{scale}")
    with t_val:
        render_validation_tab(district, _spi_by_scale(district, compute_spi_series))


# ============================================================================= compare indices

def wide_table(district: str, scale: int) -> pd.DataFrame:
    """One column per index for one district, indexed by (Year, Month)."""
    cols = {}
    for i in MAIN_INDICES:
        t = table(i, scale)
        if t is not None and district in set(t["District"]):
            cols[i] = t[t["District"] == district].set_index(["Year", "Month"])["value"]
    return pd.concat(cols, axis=1).sort_index()


@st.cache_data(show_spinner="Comparing indices for all districts...")
def _comparison(scale: int, version: float) -> pd.DataFrame:
    """compare_indices statistics for every district at one scale (same functions as the CSV)."""
    rows = []
    for d in D.list_districts():
        df = wide_table(d, scale)
        names = list(df.columns)
        cut = CI.dry_cutoff(scale)
        row = {"district": d, "scale": scale}
        for a, b in [(x, y) for n, x in enumerate(names) for y in names[n + 1:]]:
            row.update(CI.pair_stats(df, a, b, cut))
        for n in names:
            row.update(CI.index_stats(df, n, cut))
        rows.append(row)
    return pd.DataFrame(rows)


def comparison(scale: int) -> pd.DataFrame:
    """The comparison table for the current inputs."""
    return _comparison(scale, D.sources_mtime())


def _compare_maps(comp: pd.DataFrame):
    """National maps of SPI-SSI correlation, SPI-SSI best lag and SPI-MSDI correlation."""
    gj, _ = ui.district_geojson()
    m1, m2, m3 = st.columns(3)
    for col, metric, title, rng, scale_c, cap in [
            (m1, "pearson SPI-SSI", "Correlation, SPI vs SSI", (0.4, 1.0), [[0, ui.BG], [1, ui.SECONDARY]],
             "Darker = soil moisture follows rainfall more closely."),
            (m2, "best lag SPI-SSI (months)", "Months for soil to respond to rain", (0, 3), ui.SEQUENTIAL,
             "The shift (0-3 months) at which SSI matches SPI best."),
            (m3, "pearson SPI-MSDI", "Correlation, SPI vs MSDI", (0.4, 1.0), [[0, ui.BG], [1, ui.WARNING]],
             "Lighter = heat adds more information beyond rainfall.")]:
        if metric not in comp:
            continue
        with col:
            fig = px.choropleth_map(comp, geojson=gj, locations="district", color=metric,
                                    color_continuous_scale=scale_c, range_color=rng,
                                    map_style="carto-positron", center=ui.SRI_LANKA_CENTER, zoom=5.9,
                                    opacity=0.9, hover_name="district")
            fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=ui.SIZE_M, color=ui.INK)),
                              height=460, margin=dict(l=0, r=0, t=36, b=0),
                              coloraxis_colorbar=dict(thickness=10, len=0.6, title=None))
            ui.show_map(fig, key=f"cmp_{metric}", caption=cap)


def _agreement_bars(row: pd.Series, pairs):
    """Stacked bars per pair: months dry in both, only the first, only the second."""
    fig = go.Figure()
    for part, colr, name in [("both", ui.CLASS_COLOURS["Extremely dry"], "both dry"),
                             ("only a", ui.CLASS_COLOURS["Moderately dry"], "only the first"),
                             ("only b", ui.CLASS_COLOURS["Moderately wet"], "only the second")]:
        ys = [row[f"dry both {a}-{b}"] if part == "both" else
              row[f"dry only {a} in {a}-{b}"] if part == "only a" else row[f"dry only {b} in {a}-{b}"] for a, b in pairs]
        fig.add_trace(go.Bar(x=[f"{a} vs {b}" for a, b in pairs], y=ys, marker_color=colr, name=name,
                             text=ys, textposition="inside", marker_line=dict(color="white", width=2),
                             hovertemplate="%{x}, " + name + ": %{y} months<extra></extra>"))
    fig.update_layout(barmode="stack", title="Dry months: agreement between indices")
    return ui.style_fig(fig, 380, x_title="pair of indices", y_title="months")


def _whole(v) -> int | None:
    """A count for a table cell, or None when it is not defined."""
    return None if pd.isna(v) else int(v)


def _rounded(v, digits: int) -> float | None:
    """A rounded value for a table cell, or None when it is not defined."""
    return None if pd.isna(v) else round(v, digits)


def _district_comparison(district: str, scale: int, years, row: pd.Series):
    """Three-index panel, line overlay, agreement bars and statistics for one district."""
    df = wide_table(district, scale)
    series = {i: table(i, scale).query("District == @district").reset_index(drop=True) for i in df.columns}
    ui.show_chart(ui.three_index_panel(series, years, f"-{scale}"),
                  "Read down a column: a drought that shows in all three rows is a rain, soil and heat "
                  "drought at once. SSI usually starts later and lasts longer than SPI.")
    ui.show_chart(ui.index_timeseries(series, INDEX_COLOURS, 380, f"{district}: the three indices on one axis",
                                      years),
                  "Shaded bands are the documented North Central droughts. The dotted line is the SPI and SSI dry "
                  "line (-1). MSDI is not standardised and sits around -1, so read it against its own cut-off in the "
                  "panel above.")
    pairs = [(a, b) for a, b in CI.PAIRS if pd.notna(row.get(f"dry both {a}-{b}"))]
    c1, c2 = st.columns(2)
    with c1:
        ui.show_chart(_agreement_bars(row, pairs),
                      "A tall brown part means the two indices agree on the dry months.")
    with c2:
        stats_rows = [{"Index": i, "Dry months": _whole(row[f"dry months {i}"]),
                       "% dry": _rounded(row[f"% dry months {i}"], 1), "Events": _whole(row[f"events {i}"]),
                       "Mean length (mo)": _rounded(row[f"mean duration {i}"], 1),
                       "Mean severity": _rounded(row[f"mean severity {i}"], 2),
                       "Longest (mo)": _whole(row[f"longest duration {i}"])} for i in df.columns]
        st.markdown("**Drought statistics, 1984-2025**")
        st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)
        r = {f"{a}-{b}": row.get(f"pearson {a}-{b}") for a, b in pairs}
        lag = row.get("best lag SPI-SSI (months)")
        ui.note("Correlation: " + ", ".join(f"<b>{k}</b> {v:.2f}" for k, v in r.items() if pd.notna(v))
                + (f". Soil moisture follows rainfall best after <b>{int(lag)} month(s)</b>." if pd.notna(lag) else ""))


def page_compare():
    """SPI vs SSI vs MSDI: national maps and the sidebar district in detail."""
    sel = ui.selection()
    district, scale = sel["district"], sel["scale"]
    ui.page_header("Compare drought indices",
                   f"How SPI (rain), SSI (soil) and MSDI (rain + heat) agree and differ. "
                   f"District and time window from the sidebar: {district}, {scale} months.")
    comp = comparison(scale)
    ui.note("MSDI dry months and events use the paper's Table 4 cut-offs, the same for every district."
            + (" The paper sets no cut-off for the 1-month MSDI, so its dry-month and event figures are empty "
               "at this window." if scale == 1 else ""), method=True)

    st.subheader("Across Sri Lanka")
    _compare_maps(comp)

    st.subheader(f"{district}: the three indices together")
    _district_comparison(district, scale, sel["years"], comp[comp["district"] == district].iloc[0])

    with st.expander("Full comparison table (all districts)"):
        st.dataframe(comp.round(3), use_container_width=True, hide_index=True)
        st.download_button("Download as CSV", comp.to_csv(index=False).encode(),
                           f"index_comparison_{scale}month.csv", "text/csv")
