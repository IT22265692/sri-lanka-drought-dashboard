"""
ui_theme.py
===========
Look and feel of the dashboard: one palette, one font in three sizes, one stylesheet, one Plotly
template, and a few small display components (header bar, status badge, cards, footer,
"How to read this page" box, class bands on charts).

No calculations live here. Colours and sizes come from theme.py, so the drought-class colours are the
same set on every map, chart, legend and badge, and the notebooks keep using the same ones.
Plain style: white cards with a 1 px border, 6 px corners, no shadows, no gradients.

Call load() once at the top of the app (dashboard.py does). Streamlit redraws the page on every
interaction, so load() injects the stylesheet on each run; it is cheap.
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from theme import (ACCENT, BG, BORDER, CARD, CLASS_COLOURS, CLASS_ORDER, GRID, INDEX_COLOURS, INK,  # noqa: F401
                   MUTED, PRIMARY, RADIUS, SECONDARY, SIZE_L, SIZE_M, SIZE_S, WARNING)

# ----------------------------------------------------------------------------- palette and type

# The font Streamlit already ships with the page, so nothing extra is downloaded
FONT = '"Source Sans", "Source Sans 3", "Source Sans Pro", system-ui, sans-serif'
R = f"{RADIUS}px"

# Class bands on the McKee scale (SPI and SSI). MSDI has its own cut-offs, so it never gets these bands.
CLASS_BANDS = [(-3.0, -2.0, "Extremely dry"), (-2.0, -1.5, "Severely dry"), (-1.5, -1.0, "Moderately dry"),
               (1.0, 1.5, "Moderately wet"), (1.5, 2.0, "Very wet"), (2.0, 3.0, "Extremely wet")]
BAND_OPACITY = 0.10

TITLE = "Drought Monitoring for Paddy Cultivation, Sri Lanka"
SUBTITLE = ("Monthly rainfall, soil-moisture and rainfall + heat drought for all 25 districts, from NASA POWER "
            "satellite data, with a 12-month outlook.")
DATA_LINE = "Data: NASA POWER (PRECTOTCORR, TS, GWETROOT), GADM district boundaries."


# ----------------------------------------------------------------------------- Plotly template

def register_plotly_template() -> None:
    """Make 'drought' the default Plotly template: the app font in the small and medium sizes, white chart
    surface, light grid, the site colours first in the colour cycle. Charts that set their own colours keep them."""
    pio.templates["drought"] = go.layout.Template(layout=dict(
        font=dict(family=FONT, color=INK, size=SIZE_S),
        paper_bgcolor=CARD, plot_bgcolor=CARD,
        colorway=[SECONDARY, PRIMARY, WARNING, MUTED, CLASS_COLOURS["Severely dry"], CLASS_COLOURS["Extremely wet"]],
        title=dict(x=0.01, xanchor="left", font=dict(size=SIZE_M, color=INK)),
        xaxis=dict(gridcolor=GRID, linecolor=BORDER, zeroline=False, title=dict(font=dict(size=SIZE_S, color=MUTED))),
        yaxis=dict(gridcolor=GRID, linecolor=BORDER, zeroline=False, title=dict(font=dict(size=SIZE_S, color=MUTED))),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, size=SIZE_S, color=INK), bordercolor=BORDER),
        legend=dict(bgcolor="rgba(255,255,255,0)", font=dict(size=SIZE_S)),
        margin=dict(l=10, r=10, t=50, b=10),
    ))
    pio.templates.default = "plotly_white+drought"


def add_class_bands(fig, row=None, col=None) -> None:
    """Shade the drought-class ranges lightly behind a SPI or SSI chart (dry classes brown, wet blue).
    The near-normal range (-1 to +1) stays white."""
    kw = {} if row is None else {"row": row, "col": col}
    for y0, y1, name in CLASS_BANDS:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=CLASS_COLOURS[name], opacity=BAND_OPACITY, line_width=0,
                      layer="below", **kw)


# ----------------------------------------------------------------------------- stylesheet

def css() -> str:
    """The extra stylesheet: top spacing, plain bordered cards, badges, the footer, and rules that
    stack columns and keep maps inside the screen on narrow (phone) widths. No shadows, 6 px corners."""
    return f"""
    <style>
    .block-container {{ padding-top: 5rem; }}            /* room under the Streamlit toolbar before the page title */
    .kpi, .tile, .dp, .note, div[data-testid="stMetric"], .stExpander, .glance {{
        border-radius: {R} !important; box-shadow: none !important; }}
    [data-testid="stPlotlyChart"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: {R};
        box-shadow: none; padding: 6px; overflow: hidden; box-sizing: border-box; max-width: 100%; }}
    /* slim header bar */
    .app-bar {{ background: {PRIMARY}; color: #fff; border-radius: {R}; padding: 8px 14px; margin: 0 0 12px; }}
    .app-bar .t {{ font-size: {SIZE_M}px; font-weight: 700; line-height: 1.3; }}
    .app-bar .s {{ font-size: {SIZE_S}px; line-height: 1.3; }}
    /* status badges */
    .badge {{ display: inline-block; border-radius: {R}; padding: 1px 8px; font-size: {SIZE_S}px;
        font-weight: 600; border: 1px solid {BORDER}; white-space: nowrap; }}
    /* cards (Overview and elsewhere): white, 1 px border, no coloured top border */
    .glance, .kpi {{ background: {CARD}; border: 1px solid {BORDER}; padding: 12px 14px; height: 100%; }}
    .glance .lab, .kpi .lab {{ color: {MUTED}; font-size: {SIZE_S}px; font-weight: 400; text-transform: none;
        letter-spacing: 0; }}
    .glance .val, .kpi .val {{ color: {INK}; font-size: {SIZE_L}px; font-weight: 700; line-height: 1.2; margin: 4px 0; }}
    .glance .val.sentence, .kpi .val.sentence {{ font-size: {SIZE_M}px; font-weight: 600; }}
    .glance .sub, .kpi .sub {{ color: {MUTED}; font-size: {SIZE_S}px; }}
    /* sidebar section titles: small, normal case */
    .side-h {{ font-size: {SIZE_S}px; font-weight: 700; color: {MUTED}; margin: 8px 0 2px; }}
    .map-attrib {{ color: {MUTED}; font-size: {SIZE_S}px; margin: -4px 0 10px; }}
    .map-attrib a {{ color: {MUTED}; }}
    /* one-line footer */
    .app-footer {{ color: {MUTED}; font-size: {SIZE_S}px; border-top: 1px solid {BORDER}; margin-top: 28px;
        padding-top: 8px; }}
    /* phones and narrow windows */
    @media (max-width: 640px) {{
        .block-container {{ padding-left: .6rem; padding-right: .6rem; }}
        .stTabs [data-baseweb="tab-list"] {{ overflow-x: auto; flex-wrap: nowrap; }}
        .stTabs [data-baseweb="tab"] {{ padding: 0 10px; }}
        [data-testid="stPlotlyChart"], .stPlotlyChart, .js-plotly-plot {{ max-width: 100% !important; }}
        .tiles {{ grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); }}
        .dp-cells {{ grid-template-columns: repeat(6, 1fr); }}
    }}
    </style>"""


def load() -> None:
    """Apply the theme for this run: the stylesheet and the default Plotly template."""
    register_plotly_template()
    st.markdown(css(), unsafe_allow_html=True)


# ----------------------------------------------------------------------------- components

def banner() -> None:
    """The slim green header bar with the site name and one plain description line. Kept, but no longer drawn:
    the site name is at the top of the sidebar, and each page starts with its own title (ui.page_header)."""
    st.markdown(f"<div class='app-bar'><div class='t'>{TITLE}</div><div class='s'>{SUBTITLE}</div></div>",
                unsafe_allow_html=True)


def footer(built: str) -> None:
    """The one-line footer of every page: the data sources and when the index tables were built."""
    st.markdown(f"<div class='app-footer'>{DATA_LINE} Index tables built {built}.</div>", unsafe_allow_html=True)


def text_on(hex_colour: str) -> str:
    """White or dark text, whichever reads better on this background colour."""
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return "#FFFFFF" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else INK


def badge(text: str, colour: str) -> str:
    """HTML of a small status badge in the given colour (text colour chosen for contrast)."""
    return f"<span class='badge' style='background:{colour};color:{text_on(colour)}'>{text}</span>"


def class_badge(class_name: str) -> str:
    """Badge in the colour of a drought class ('No data' is grey)."""
    return badge(class_name, CLASS_COLOURS.get(class_name, CLASS_COLOURS["No data"]))


def glance_cards(items: list[dict]) -> None:
    """A row of plain cards. items: dicts with label, value, sub (one line, HTML allowed) and optionally
    sentence=True when the value is a sentence rather than a number (drawn one size smaller).
    An 'accent' key, if given, is ignored: cards have no coloured border. The columns stack on narrow screens."""
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        cls = "val sentence" if it.get("sentence") else "val"
        col.markdown(f"<div class='glance'><div class='lab'>{it['label']}</div><div class='{cls}'>{it['value']}</div>"
                     f"<div class='sub'>{it.get('sub', '')}</div></div>", unsafe_allow_html=True)


def side_heading(text: str) -> None:
    """A small heading that groups sidebar controls."""
    st.sidebar.markdown(f"<div class='side-h'>{text}</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- "How to read this page"

HOW_TO = {
    "Overview": [
        "The map at the top shows the index chosen in the sidebar for every district. The cards under it give the "
        "latest month at a glance: how many districts are in drought, the driest district, and the forecast for "
        "next month.",
        "**Colours**: brown means drier than normal for that district and that time of year, blue means wetter, "
        "beige is close to normal. The darker the brown, the worse the drought.",
        "A district is **in drought** when its index is -1 or lower (for MSDI, below the paper's dry cut-off).",
        "Click a district on the status map to see its details. Use the sidebar to change the district, the "
        "time window (1, 3 or 6 months) and the index shown on the big map.",
    ],
    "Rainfall (SPI)": [
        "SPI compares the rain that fell with what normally falls in that district at that time of year.",
        "**0** is normal, **-1 or lower** is drought, **-2 or lower** is extreme drought. Positive values are wetter "
        "than normal.",
        "The **3-month window** matches one cultivation season, so it is the best one to start with.",
        "The *District deep-dive* tab shows every month since 1984 for the district picked in the sidebar, and the "
        "past drought events with how often such droughts come back.",
    ],
    "Soil moisture (SSI)": [
        "SSI measures the water left in the root zone of the soil, compared with normal for that time of year.",
        "It reads like SPI: **-1 or lower** is drought. It moves more slowly than rainfall, because soil keeps the "
        "memory of past rain, so soil droughts start later and last longer.",
        "The *SPI vs SSI validation* tab shows how soil moisture follows rainfall.",
    ],
    "Rainfall + heat (MSDI)": [
        "MSDI combines rainfall and ground temperature into one number: a dry **and** hot month scores worse than "
        "a dry month alone.",
        "It has its own three classes (Extremely dry, Dry, Normal) with the cut-offs of the published paper, so its "
        "numbers are not on the same scale as SPI and SSI.",
    ],
    "Compare indices": [
        "This page puts the three indices side by side for one district, so you can see which one flags a "
        "drought first and which one holds it longest.",
        "The maps across the top show, for each district, how closely the indices move together (correlation, "
        "darker = closer) and how many months the soil takes to respond to rain.",
    ],
    "Forecast": [
        "The forecast starts from the latest month of data and looks up to 12 months ahead.",
        "The line is the most likely value, the shaded band the likely range. The **chance of a dry month** is "
        "the probability that the index will be -1 or lower for SPI and SSI, and -1.3 or lower for MSDI-3.",
        "Forecasts further ahead are less reliable: the coloured tiles show how far ahead the forecast range is "
        "sharper than climatology for this index.",
        "For the test results, see the interval table under *How reliable and how sharp is the range?* and the "
        "*Supporting evidence* box near the bottom.",
    ],
    "Drought events": [
        "A **drought event** is one unbroken run of months below normal. Its **length** is the number of months, "
        "its **severity** adds up how far below normal each month was.",
        "Big, high bubbles in the timeline are long and severe droughts.",
        "For rainfall (SPI) the page also estimates how often an event of a given length and severity comes back "
        "(the return period, in years).",
    ],
    "Learn and how to use": [
        "A step-by-step guide to the data, the indices and every page of this dashboard.",
    ],
}


def how_to(page_title: str) -> None:
    """A collapsed 'How to read this page' box in plain English for the given page."""
    tips = HOW_TO.get(page_title)
    if not tips:
        return
    with st.expander("How to read this page", icon=":material/help:"):
        st.markdown("\n".join(f"- {t}" for t in tips))
