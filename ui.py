"""
ui.py
=====
Shared look and reusable pieces for every page of the dashboard.

Where it sits in the pipeline:

    index_data.py (numbers)  ->  ui.py (theme, sidebar, maps, charts)  ->  page modules

One palette (theme.py) is used everywhere:
    * drought classes: dry = browns, near normal = light neutral, wet = blues
      (a colour-blind safe diverging scheme, the same colours on every map,
      bar and legend)
    * site colours: green (primary), blue (water, the wet side), amber (rare warnings)
    * index lines: SPI blue, SSI green, MSDI amber
Every chart goes through style_fig(), so titles, axes, fonts, grid and
legends look the same on every page, and through show_chart(), which adds a
one-line plain-language caption under it.
"""
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import common
import ui_maps
import ui_theme
from spi_copula_analysis import spi_category

# ----------------------------------------------------------------------------- theme tokens
# Colours live in theme.py so the notebooks use exactly the same ones
from theme import (ACCENT, BG, BORDER, CARD, CLASS_COLOURS, CLASS_ORDER, DRY_LINE, GRID,  # noqa: E402,F401
                   INK, MSDI_CLASS_ORDER, MUTED, PRIMARY, RADIUS, SECONDARY, SEQUENTIAL, SIZE_L, SIZE_M, SIZE_S,
                   WARNING, hex_rgba, rgba_css)
from theme import DRY_SHADE as _DRY_SHADE, EVENT_SHADE as _EVENT_SHADE  # noqa: E402

# Quoted, because CSS rejects a whole font list with an unquoted name ending in a number ("Source Sans 3"),
# and Plotly then sizes hover boxes for one font and draws another, which cuts off the values.
# "Source Sans" is the font Streamlit loads for the page.
FONT = '"Source Sans", "Source Sans 3", "Source Sans Pro", sans-serif'
DRY_CLASSES = ("Moderately dry", "Severely dry", "Extremely dry")

# Continuous version of the same scale for index values from -2.5 to +2.5
# (position = (value + 2.5) / 5, so -2, -1.5, -1, 0, 1, 1.5, 2 land on the class colours)
DIVERGING = [(0.00, CLASS_COLOURS["Extremely dry"]), (0.10, CLASS_COLOURS["Extremely dry"]),
             (0.20, CLASS_COLOURS["Severely dry"]), (0.30, CLASS_COLOURS["Moderately dry"]),
             (0.50, CLASS_COLOURS["Near normal"]), (0.70, CLASS_COLOURS["Moderately wet"]),
             (0.80, CLASS_COLOURS["Very wet"]), (0.90, CLASS_COLOURS["Extremely wet"]),
             (1.00, CLASS_COLOURS["Extremely wet"])]
VALUE_RANGE = (-2.5, 2.5)

DRY_SHADE = rgba_css(_DRY_SHADE)            # background shading of dry months (index <= -1)
EVENT_SHADE = rgba_css(_EVENT_SHADE)        # documented drought years
# Same hue family without the near-white end, for marks drawn on a white surface
SEQUENTIAL_MARKS = [[0, CLASS_COLOURS["Moderately dry"]], [0.5, CLASS_COLOURS["Severely dry"]],
                    [1, CLASS_COLOURS["Extremely dry"]]]
NEUTRAL = CLASS_COLOURS["Near normal"]      # neutral fill (histograms, unhighlighted bars)

SRI_LANKA_CENTER = {"lat": 7.85, "lon": 80.72}


# ----------------------------------------------------------------------------- page chrome

def inject_css():
    """One stylesheet for the whole app: background, the three font sizes, cards, tabs, metrics, legend chips,
    tiles. Plain: 1 px borders, 6 px corners, no shadows."""
    r = f"{RADIUS}px"
    st.markdown(f"""
    <style>
    .stApp {{ background: {BG}; }}
    .block-container {{ padding-top: 1.2rem; padding-bottom: 1.5rem; max-width: 1480px; }}
    .stApp, .stMarkdown p, .stMarkdown li {{ font-size: {SIZE_M}px; }}
    h1, h2, h3, h4 {{ color: {INK}; letter-spacing: 0; }}
    h1 {{ font-size: {SIZE_L}px !important; }}
    h2, h3, h4 {{ font-size: {SIZE_M}px !important; font-weight: 700 !important; margin-top: .6rem; }}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
    [data-testid="stWidgetLabel"] p, .stTooltipIcon {{ font-size: {SIZE_S}px !important; }}
    [data-testid="stSidebar"] {{ background: {CARD}; border-right: 1px solid {BORDER}; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; background: transparent; padding: 0; border-bottom: 1px solid {BORDER};
        border-radius: 0; }}
    .stTabs [data-baseweb="tab"] {{ height: 36px; padding: 0 14px; font-size: {SIZE_M}px; font-weight: 600;
        background: transparent; color: {INK}; border-radius: {r} {r} 0 0; }}
    .stTabs [aria-selected="true"] {{ background: {PRIMARY} !important; color: white !important; }}
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
    div[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: {r}; padding: 10px 14px; }}
    div[data-testid="stMetricLabel"] p {{ color: {MUTED} !important; font-weight: 400; font-size: {SIZE_S}px !important; }}
    div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] div {{ color: {INK} !important;
        font-size: {SIZE_L}px !important; }}
    .stExpander {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: {r}; }}
    .stExpander summary p {{ font-size: {SIZE_M}px; }}
    [data-testid="stAlert"] p {{ font-size: {SIZE_M}px; }}
    .legend-row {{ display: flex; flex-wrap: wrap; gap: 4px 12px; align-items: center; margin: 2px 0 8px; }}
    .legend-row span.sw {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px;
        margin-right: 4px; vertical-align: -1px; border: 1px solid {BORDER}; }}
    .legend-row .item {{ font-size: {SIZE_S}px; color: {INK}; white-space: nowrap; }}
    .note {{ background: {CARD}; border: 1px solid {BORDER}; border-left: 3px solid {SECONDARY};
        border-radius: {r}; padding: 10px 14px; color: {INK}; font-size: {SIZE_M}px; margin: 4px 0 10px; }}
    .note.method {{ border-left-color: {PRIMARY}; }}
    .tiles {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 8px; }}
    .tile {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: {r}; padding: 8px 10px; }}
    .tile .nm {{ font-weight: 700; font-size: {SIZE_S}px; color: {INK}; }}
    .tile .row {{ display: flex; gap: 5px; margin-top: 5px; }}
    .dp {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: {r}; padding: 14px 16px; }}
    .dp-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px;
        padding-bottom: 10px; border-bottom: 1px solid {BORDER}; margin-bottom: 4px; }}
    .dp-name {{ font-size: {SIZE_L}px; font-weight: 700; color: {INK}; line-height: 1.15; }}
    .dp-sub {{ color: {MUTED}; font-size: {SIZE_S}px; margin-top: 3px; }}
    .dp-status {{ border-radius: {r}; padding: 3px 10px; font-size: {SIZE_S}px; font-weight: 600; white-space: nowrap; }}
    .dp-row {{ padding: 10px 0 8px 12px; border-left: 3px solid var(--accent); margin-top: 12px; }}
    .dp-top {{ display: flex; align-items: center; gap: 10px; }}
    .dp-lab {{ font-weight: 700; color: {INK}; font-size: {SIZE_M}px; flex: 1; }}
    .dp-lab small {{ color: {MUTED}; font-weight: 400; font-size: {SIZE_S}px; margin-left: 4px; }}
    .dp-pill {{ border-radius: {r}; padding: 1px 8px; font-size: {SIZE_S}px; font-weight: 600; border: 1px solid {BORDER}; }}
    .dp-val {{ font-size: {SIZE_M}px; font-weight: 700; color: {INK}; min-width: 64px; text-align: right; }}
    .dp-text {{ color: {INK}; font-size: {SIZE_S}px; margin: 4px 0 8px; }}
    .dp-bar {{ position: relative; height: 10px; border-radius: 2px; border: 1px solid {BORDER}; }}
    .dp-mark {{ position: absolute; top: -5px; width: 4px; height: 20px; margin-left: -2px; background: {INK};
        border-radius: 1px; }}
    .dp-ends {{ display: flex; justify-content: space-between; color: {MUTED}; font-size: {SIZE_S}px; margin-top: 3px; }}
    .dp-cells {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 3px; margin-top: 10px; }}
    .dp-cells span {{ height: 14px; border-radius: 2px; border: 1px solid {BORDER}; }}
    .tile .chip {{ flex: 1; text-align: center; border-radius: {r}; font-size: {SIZE_S}px; font-weight: 600;
        padding: 3px 0; border: 1px solid {BORDER}; white-space: nowrap; }}
    /* the Forecast page tiles (their own stylesheet comes from forecast_v2_page.CSS): the same sizes and corners */
    .fc-tile {{ border-radius: {r} !important; }}
    .fc-tile .m, .fc-tile .l, .fc-key {{ font-size: {SIZE_S}px !important; }}
    .fc-tile .v {{ font-size: {SIZE_M}px !important; }}
    .fc-big {{ font-size: {SIZE_L}px !important; }}
    .fc-key span.sw {{ border-radius: 2px !important; }}
    </style>""", unsafe_allow_html=True)


HOW_TO_KEY = "_how_to_page"          # session key: the menu page whose "How to read this page" box is still to show


def page_header(title: str, subtitle: str = "", note: str = ""):
    """Page title (H1) with a muted one-line description, an optional second grey line (note), and then the
    "How to read this page" box of the current menu page (set by dashboard.main), shown once per run."""
    st.markdown(
        f"<div style='margin:0 0 12px'><h1 style='margin:0;padding:0;font-size:{SIZE_L}px'>{title}</h1>"
        + (f"<div style='color:{MUTED};font-size:{SIZE_M}px;margin-top:4px'>{subtitle}</div>" if subtitle else "")
        + (f"<div style='color:{MUTED};font-size:{SIZE_M}px;margin-top:2px'>{note}</div>" if note else "")
        + "</div>", unsafe_allow_html=True)
    page = st.session_state.pop(HOW_TO_KEY, None)
    if page:
        ui_theme.how_to(page)


def kpi_cards(items: list[dict]):
    """A row of plain headline cards. items: dicts with label, value, sub (optional) and sentence=True when the
    value is a sentence. An 'accent' key, if given, is ignored: cards have no coloured border."""
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        cls = "val sentence" if it.get("sentence") else "val"
        col.markdown(
            f"<div class='kpi'><div class='lab'>{it['label']}</div><div class='{cls}'>{it['value']}</div>"
            f"<div class='sub'>{it.get('sub', '')}</div></div>", unsafe_allow_html=True)


def class_legend(order=None, colours=None):
    """Colour chips for the drought classes (the key for every class-coloured map and bar)."""
    order = order or CLASS_ORDER
    colours = colours or CLASS_COLOURS
    items = "".join(f"<span class='item'><span class='sw' style='background:{colours[c]}'></span>{c}</span>"
                    for c in order)
    st.markdown(f"<div class='legend-row'>{items}</div>", unsafe_allow_html=True)


def note(text: str, method: bool = False):
    """Highlighted note box. method=True uses the primary green for method statements."""
    st.markdown(f"<div class='note{' method' if method else ''}'>{text}</div>", unsafe_allow_html=True)


def month_label(year: int, month: int) -> str:
    """'December 2025'."""
    return f"{calendar.month_name[month]} {year}"


def text_colour_on(hex_colour: str) -> str:
    """White or dark text, whichever reads better on this background colour."""
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return "#FFFFFF" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else INK


def class_of(v: float) -> str:
    """McKee class name of an index value ("No data" for NaN)."""
    return spi_category(v)[0]


# ----------------------------------------------------------------------------- sidebar

INDEX_LABELS = {"SPI": "Rainfall (SPI)", "SSI": "Soil moisture (SSI)", "MSDI": "Rainfall + heat (MSDI)"}


INDEX_KEEP = "g_index_keep"          # the Overview index, kept while other pages do not draw its control


def _keep_index():
    """Copy the Overview index choice to a plain session value, so it survives pages that do not draw it."""
    st.session_state[INDEX_KEEP] = st.session_state["g_index"]


def sidebar_controls(districts: list[str], show_index: bool = True):
    """The global controls: district, index (only when show_index, i.e. on the Overview, the one page that uses
    it), time window and date range.

    Read them with selection(). The index choice is kept in INDEX_KEEP, so it is the same when the Overview is
    opened again after other pages; each index page shows its own index.
    """
    st.sidebar.selectbox("District", districts, index=districts.index("Anuradhapura"), key="g_district",
                         help="The district shown in the charts on every page. Anuradhapura, in the dry-zone "
                              "rice bowl, is the default.")
    if show_index:
        keep = st.session_state.get(INDEX_KEEP, "SPI")
        st.sidebar.selectbox("Index on the Overview map", list(INDEX_LABELS), index=list(INDEX_LABELS).index(keep),
                             format_func=INDEX_LABELS.get, key="g_index", on_change=_keep_index,
                             help="Rainfall, soil moisture, or rainfall + heat. Used on the Overview map; each index "
                                  "page shows its own index.")
    st.sidebar.segmented_control("Time window", list(common.SCALES), default=3, key="g_scale",
                                 format_func=lambda k: f"{k} month" + ("s" if k > 1 else ""),
                                 help="1 month: this month alone. 3 months: one cultivation season. "
                                      "6 months: the last half-year.")
    st.sidebar.slider("Years shown in charts", common.START_YEAR, common.END_YEAR,
                      (common.START_YEAR, common.END_YEAR), key="g_years",
                      help="Drag the ends to zoom the time-series charts in on a shorter period.")


def selection() -> dict:
    """Current sidebar values: district, index, scale, years (start, end)."""
    ss = st.session_state
    return {"district": ss.get("g_district", "Anuradhapura"), "index": ss.get(INDEX_KEEP, "SPI"),
            "scale": ss.get("g_scale") or 3,
            "years": ss.get("g_years", (common.START_YEAR, common.END_YEAR))}


# ----------------------------------------------------------------------------- chart styling

def style_fig(fig, height=380, legend=True, x_title=None, y_title=None):
    """Apply the shared chart style: white surface, recessive grid, title top-left, legend top-right.

    x_title / y_title set the axis titles (always include units).
    """
    has_title = bool(fig.layout.title.text)
    fig.update_layout(height=height, plot_bgcolor=CARD, paper_bgcolor=CARD,
                      font=dict(family=FONT, color=INK, size=SIZE_S),
                      margin=dict(l=10, r=10, t=60 if has_title else 34, b=10), showlegend=legend,
                      hoverlabel=dict(bgcolor="white", font_size=SIZE_S, font_family=FONT),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
                                  bgcolor="rgba(255,255,255,0)", font=dict(size=SIZE_S)))
    for a in fig.layout.annotations or []:       # chart labels in the small size (three sizes on the site)
        a.font.size = SIZE_S
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=BORDER)
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    if has_title:
        fig.update_layout(title=dict(x=0.01, xanchor="left", y=0.98, yanchor="top",
                                     font=dict(size=SIZE_M, color=INK)))
    return fig


def show_chart(fig, caption: str = "", key: str | None = None):
    """Render a Plotly chart with the shared toolbar settings and a plain-language caption."""
    st.plotly_chart(fig, use_container_width=True, key=key, theme=None, config={"displaylogo": False})
    if caption:
        st.caption(caption)


# ----------------------------------------------------------------------------- GIS map

@st.cache_data(show_spinner=False)
def district_geojson() -> tuple[dict, pd.DataFrame]:
    """GADM level-2 polygons dissolved to the 25 districts, lightly simplified.

    Returns the GeoJSON (feature id = district name) and a table of label points.
    Simplifying to 0.003 degrees (about 300 m) keeps the map fast to draw.
    """
    import geopandas as gpd
    gdf = gpd.read_file(common.GADM_SHP).dissolve(by="NAME_1", as_index=False)
    gdf = gdf.rename(columns={"NAME_1": "District"})[["District", "geometry"]].to_crs(epsg=4326)
    gdf["geometry"] = gdf.geometry.simplify(0.003, preserve_topology=True)
    pts = gdf.geometry.representative_point()
    labels = pd.DataFrame({"District": gdf["District"], "lat": pts.y, "lon": pts.x})
    gj = gdf.set_index("District").__geo_interface__
    return gj, labels


def district_map(df: pd.DataFrame, value_col: str = "value", class_col: str = "class",
                 colour_by: str = "class", class_order=None, class_colours=None,
                 value_range=VALUE_RANGE, value_label: str = "Index", height: int = 560,
                 labels: bool = True, zoom: float = 6.35, title: str | None = None,
                 discrete_title: str = "Class", continuous_scale=None, when: str | None = None):
    """Interactive GIS map of the 25 districts on a light basemap.

    df needs a District column, plus value_col and/or class_col. Districts not
    in df are drawn grey ("No data"). colour_by = "class" (discrete drought
    classes) or "value" (continuous scale, diverging by default). when: the month shown, for the hover
    card. The basemap, transparency and borders are set later by show_map (ui_maps.apply_basemap).
    """
    gj, lab = district_geojson()
    class_order = class_order or CLASS_ORDER
    class_colours = class_colours or CLASS_COLOURS
    d = lab[["District"]].merge(df, on="District", how="left")
    if class_col in d:
        d[class_col] = d[class_col].fillna("No data")
    hover = {"District": False}
    if value_col in d:
        hover[value_col] = ":.2f"
    common_args = dict(geojson=gj, locations="District", hover_name="District", hover_data=hover,
                       map_style="carto-positron", center=SRI_LANKA_CENTER, zoom=zoom, opacity=0.88)
    if colour_by == "class":
        fig = px.choropleth_map(d, color=class_col,
                                category_orders={class_col: [c for c in class_order + ["No data"]
                                                             if c in set(d[class_col])]},
                                color_discrete_map=class_colours,
                                labels={class_col: discrete_title, value_col: value_label}, **common_args)
    else:
        fig = px.choropleth_map(d, color=value_col, color_continuous_scale=continuous_scale or DIVERGING,
                                range_color=value_range, labels={value_col: value_label}, **common_args)
        fig.update_layout(coloraxis_colorbar=dict(title=value_label, thickness=12, len=0.6))
    fig.update_traces(marker_line_width=0.8, marker_line_color="white")
    _hover_cards(fig, d, value_col, class_col, value_label, when)
    if labels:
        fig.add_trace(go.Scattermap(lat=lab["lat"], lon=lab["lon"], mode="text", text=lab["District"],
                                    textfont=dict(size=SIZE_S, color=INK), hoverinfo="skip",
                                    showlegend=False))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=38 if title else 0, b=0),
                      paper_bgcolor=CARD, font=dict(family=FONT, color=INK),
                      legend=dict(title=None, bgcolor="rgba(255,255,255,.88)", x=0.01, y=0.99,
                                  font=dict(size=SIZE_S)))
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=SIZE_M, color=INK)))
    return fig


def _hover_cards(fig, d: pd.DataFrame, value_col: str, class_col: str, value_label: str, when: str | None):
    """Hover card on every district polygon: district, index value, class and month (where known)."""
    t = d.set_index("District")
    has_value, has_class = value_col in t, class_col in t
    if not has_value and not has_class:
        return
    vals = t[value_col] if has_value else pd.Series(np.nan, index=t.index)
    cls = t[class_col] if has_class else pd.Series("", index=t.index)
    for tr in fig.data:
        if tr.type != "choroplethmap":
            continue
        locs = list(tr.locations)
        tr.customdata = np.column_stack([vals.reindex(locs).to_numpy(float), cls.reindex(locs).astype(str).to_numpy()])
        tr.hovertemplate = ui_maps.hover_template(value_label, has_value, has_class, when)


def show_map(fig, key: str | None = None, caption: str = "", legend: list | None = None,
             legend_colours: dict | None = None, credit: bool = True):
    """Render a map on the basemap chosen in the sidebar, with scroll-zoom, then the class legend (if legend
    gives the classes, dry to wet), the tile credit line (unless credit=False, for further maps on a page that
    already shows it; the map itself still carries the tile credit) and an optional caption."""
    ui_maps.apply_basemap(fig)
    st.plotly_chart(fig, use_container_width=True, key=key, theme=None,
                    config={"scrollZoom": True, "displaylogo": False})
    if legend:
        class_legend(legend, legend_colours)
    if credit:
        ui_maps.attribution()
    if caption:
        st.caption(caption)


# ----------------------------------------------------------------------------- time series

def dry_runs(dates: pd.Series, values: pd.Series, threshold: float = common.DRY_THRESHOLD, dry=None):
    """(start, end) date pairs of consecutive dry months.

    dry: optional boolean Series, for an index with its own cut-offs. Without
    it, a month is dry at or below threshold.
    """
    dry = (values <= threshold).to_numpy() if dry is None else np.asarray(dry, dtype=bool)
    edges = np.diff(np.r_[0, dry.astype(int), 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0] - 1
    d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    # Each box covers whole months: from the 1st of the first dry month to the
    # 1st of the month after the last one
    return [(d[s], d[e] + pd.offsets.MonthBegin(1)) for s, e in zip(starts, ends)]


def _shade_runs(fig, runs, row=None, col=None):
    """Light brown background boxes behind dry spells."""
    for x0, x1 in runs:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=DRY_SHADE, line_width=0, layer="below", row=row, col=col)


def _shade_documented(fig, years_range=None):
    """Background boxes for the documented North Central droughts."""
    for _, ys in common.DOCUMENTED_DROUGHTS:
        if years_range and (ys[-1] < years_range[0] or ys[0] > years_range[1]):
            continue
        fig.add_vrect(x0=f"{ys[0]}-01-01", x1=f"{ys[-1]}-12-31", fillcolor=EVENT_SHADE, line_width=0,
                      layer="below")


def _in_years(s: pd.DataFrame, years) -> pd.DataFrame:
    """Rows of a Date/value table inside the (start, end) year range."""
    if not years:
        return s
    return s[(s["Date"].dt.year >= years[0]) & (s["Date"].dt.year <= years[1])]


def index_bars(s: pd.DataFrame, label: str, title: str | None = None, height=360, years=None):
    """Monthly bars coloured by drought class, with dry spells shaded and the class lines.

    s: Date and value columns. label: e.g. "SPI-3". years: optional (start, end) filter.
    """
    s = _in_years(s.dropna(subset=["value"]), years)
    cls = s["value"].map(class_of)
    fig = go.Figure(go.Bar(x=s["Date"], y=s["value"], name=label, marker_line_width=0,
                           marker_color=[CLASS_COLOURS[c] for c in cls], customdata=cls,
                           hovertemplate="%{x|%b %Y}: %{y:.2f} (%{customdata})<extra></extra>"))
    ui_theme.add_class_bands(fig)
    _shade_runs(fig, dry_runs(s["Date"], s["value"]))
    for y, txt in ((-1.0, "moderately dry"), (-1.5, "severely dry"), (-2.0, "extremely dry")):
        fig.add_hline(y=y, line_dash="dot", line_color=DRY_LINE, opacity=0.55, line_width=1,
                      annotation_text=txt, annotation_position="bottom left", annotation_font_size=SIZE_S,
                      annotation_font_color=MUTED)
    fig.update_layout(title=title or f"{label} by month", bargap=0)
    return style_fig(fig, height, legend=False, x_title="Year",
                     y_title=f"{label} (standard deviations)")


def index_timeseries(series: dict[str, pd.DataFrame], colours: dict[str, str], height=380,
                     title=None, years=None, documented=True):
    """Several indices as lines on one axis, documented droughts shaded.

    series: name -> DataFrame with Date and value. The drought-class bands are shaded lightly unless one of
    the lines is MSDI, which has its own cut-offs.
    """
    fig = go.Figure()
    if not any("MSDI" in str(n) for n in series):
        ui_theme.add_class_bands(fig)
    for name, s in series.items():
        s = _in_years(s, years)
        fig.add_trace(go.Scatter(x=s["Date"], y=s["value"], name=name, mode="lines",
                                 line=dict(color=colours.get(name), width=1.6),
                                 hovertemplate=f"{name}: %{{y:.2f}}<extra></extra>"))
    if documented:
        _shade_documented(fig, years)
    fig.add_hline(y=-1, line_dash="dot", line_color=DRY_LINE, opacity=0.7)
    fig.add_hline(y=0, line_color=MUTED, line_width=0.6)
    fig.update_layout(title=title, hovermode="x unified")
    return style_fig(fig, height, x_title="Year", y_title="index (standard deviations)")


def three_index_panel(series: dict[str, pd.DataFrame], years=None, label_suffix: str = "", height=640):
    """One row per index on a shared time axis, bars coloured by class and dry spells shaded.

    The stacked layout makes it easy to see which index flags a drought first
    and which one holds it longest.
    """
    names = list(series)
    fig = make_subplots(rows=len(names), cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=[f"{n}{label_suffix}" for n in names])
    for r, name in enumerate(names, 1):
        s = _in_years(series[name].dropna(subset=["value"]), years)
        # MSDI brings its own classes and dry flag; the others use the McKee classes
        cls = s["class"].fillna("No data") if "class" in s else s["value"].map(class_of)
        fig.add_trace(go.Bar(x=s["Date"], y=s["value"], name=name, marker_line_width=0,
                             marker_color=[CLASS_COLOURS[c] for c in cls], customdata=cls,
                             hovertemplate=f"{name} %{{x|%b %Y}}: %{{y:.2f}} (%{{customdata}})<extra></extra>"),
                      row=r, col=1)
        if "MSDI" not in str(name):                # McKee bands for SPI and SSI only
            ui_theme.add_class_bands(fig, row=r, col=1)
        _shade_runs(fig, dry_runs(s["Date"], s["value"], dry=s["dry"] if "dry" in s else None), row=r, col=1)
        line = s["cut_dry"].iloc[0] if "cut_dry" in s and len(s) else -1
        if pd.notna(line):
            fig.add_hline(y=line, line_dash="dot", line_color=DRY_LINE, opacity=0.6, row=r, col=1)
        fig.update_yaxes(title_text="index value", range=[-3.8, 3.8], row=r, col=1)
    fig.update_layout(bargap=0, title="The three indices month by month (shaded = dry spell, dotted = dry line)")
    fig.update_xaxes(title_text="Year", row=len(names), col=1)
    for a in fig.layout.annotations:                     # subplot titles in the shared style
        a.update(x=0.01, xanchor="left", font=dict(size=SIZE_S, color=MUTED))
    return style_fig(fig, height, legend=False)


# ----------------------------------------------------------------------------- national charts

def drought_extent_chart(tables: dict[str, pd.DataFrame], colours: dict[str, str],
                         years: tuple[int, int], height=360, smooth: int = 1):
    """Share of the 25 districts in drought, one line per index.

    tables: index -> long table with a dry column. smooth > 1 shows a centred
    running mean over that many months.
    """
    fig = go.Figure()
    for name, t in tables.items():
        t = t[(t["Year"] >= years[0]) & (t["Year"] <= years[1])]
        share = t.groupby("Date")["dry"].mean() * 100
        if smooth > 1:
            share = share.rolling(smooth, center=True, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=share.index, y=share.values, name=name, mode="lines",
                                 line=dict(color=colours.get(name), width=2),
                                 hovertemplate=f"{name}: %{{y:.0f}}% of districts<extra></extra>"))
    _shade_documented(fig, years)
    fig.update_layout(title="Share of Sri Lanka's districts in drought", yaxis_range=[0, 100],
                      hovermode="x unified")
    return style_fig(fig, height, x_title="Year", y_title="districts in drought (%)")


def drought_calendar(t: pd.DataFrame, title: str, years=None, height=640):
    """District x year heat map: number of months in drought (the table's dry column)."""
    if years:
        t = t[(t["Year"] >= years[0]) & (t["Year"] <= years[1])]
    m = t.groupby(["District", "Year"])["dry"].sum().unstack("Year").sort_index(ascending=False)
    fig = go.Figure(go.Heatmap(z=m.values, x=m.columns, y=m.index, colorscale=SEQUENTIAL, zmin=0, zmax=12,
                               colorbar=dict(title="dry<br>months", thickness=12),
                               hovertemplate="%{y}, %{x}: %{z} dry months<extra></extra>",
                               xgap=1, ygap=1))
    fig.update_layout(title=title, xaxis=dict(dtick=2, tickangle=-90))
    return style_fig(fig, height, legend=False, x_title="Year", y_title="")


def status_tiles(snaps: dict[str, pd.DataFrame]):
    """One small tile per district with a coloured chip for each index's value and class.

    snaps: index name -> one month's table (District, value, class, dry).
    Districts are ordered by how many indices put them in drought, then by the
    lowest value.
    """
    names = list(snaps)
    table = pd.DataFrame({n: snaps[n].set_index("District")["value"] for n in names})
    classes = {n: snaps[n].set_index("District")["class"] for n in names}
    votes = pd.DataFrame({n: snaps[n].set_index("District")["dry"] for n in names}).fillna(False).astype(bool).sum(axis=1)
    order = table.assign(v=votes, m=table.min(axis=1)).sort_values(["v", "m"], ascending=[False, True]).index
    tiles = []
    for d in order:
        chips = []
        for n in names:
            v = table.at[d, n]
            name = classes[n].get(d)
            name = name if isinstance(name, str) else "No data"
            c = CLASS_COLOURS[name]
            txt = f"{n} n/a" if pd.isna(v) else f"{n} {v:+.1f}"
            chips.append(f"<span class='chip' style='background:{c};color:{text_colour_on(c)}' "
                         f"title='{n}: {name}'>{txt}</span>")
        tiles.append(f"<div class='tile'><div class='nm'>{d}</div><div class='row'>{''.join(chips)}</div></div>")
    st.markdown(f"<div class='tiles'>{''.join(tiles)}</div>", unsafe_allow_html=True)
