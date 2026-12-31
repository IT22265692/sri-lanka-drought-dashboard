"""
theme.py
========
Colour and style tokens shared by the dashboard (ui.py, ui_theme.py) and the notebooks
(notebooks/nbtools.py), so a chart looks the same in both places. Every colour of the site is
defined here once; the other modules import these names.

Where it sits in the pipeline: no calculations; only colours and sizes. It has no
Streamlit import, so it can be used from plain Python and Jupyter.
"""
from __future__ import annotations

from spi_copula_analysis import SPI_CATEGORIES

# ----------------------------------------------------------------------------- site palette
PRIMARY = "#2F5D3A"       # header bar, buttons, selected tab, links
SECONDARY = "#2B6CB0"     # water, charts, the wet side
WARNING = "#D98E04"       # warning accent, used rarely
BG = "#F7F7F4"            # page background
CARD = "#FFFFFF"          # cards and chart surfaces
BORDER = "#E3E3DD"        # 1 px borders of cards and charts
INK = "#1F2933"           # main text
MUTED = "#5F6B76"         # secondary text
ACCENT = PRIMARY          # older name of the primary colour, kept for the modules that use it
GRID = BORDER             # light gridlines

# Three font sizes only, and one corner radius
SIZE_L, SIZE_M, SIZE_S = 22, 15, 13          # px: page titles and values; body and headings; labels and captions
RADIUS = 6                                   # px, every card, chart frame, badge and button

# ----------------------------------------------------------------------------- drought classes
# The same colour for the same class on every page, chart and map: brown (dry) to blue (wet), colour-blind safe.
CLASS_PALETTE = {
    "Extremely dry": "#7F1D1D", "Severely dry": "#C2410C", "Moderately dry": "#E8A33D",
    "Near normal": "#E7E7E0",
    "Moderately wet": "#9CC5E4", "Very wet": "#3F86C6", "Extremely wet": "#1E4E8C",
}
CLASS_ORDER = [c[2] for c in reversed(SPI_CATEGORIES)]          # Extremely dry ... Extremely wet (class names only)
CLASS_COLOURS = {name: CLASS_PALETTE[name] for name in CLASS_ORDER}
CLASS_COLOURS["No data"] = "#D0D0D0"

# The published MSDI has three classes of its own (paper Table 4), shown on the same scale
MSDI_CLASS_ORDER = ["Extremely dry", "Dry", "Normal"]
CLASS_COLOURS["Dry"] = CLASS_COLOURS["Moderately dry"]
CLASS_COLOURS["Normal"] = CLASS_COLOURS["Near normal"]

# Index line colours: SPI the water blue, SSI the site green, MSDI the warning amber (heat).
# Separated in lightness and hue, so they stay apart for colour-blind readers.
INDEX_COLOURS = {"SPI": SECONDARY, "SSI": PRIMARY, "MSDI": WARNING}

DRY_LINE = CLASS_PALETTE["Extremely dry"]                     # the -1 threshold line
DRY_SHADE = (194 / 255, 65 / 255, 12 / 255, 0.12)             # dry spells (index <= -1), RGBA 0-1, Severely dry tint
EVENT_SHADE = (95 / 255, 107 / 255, 118 / 255, 0.12)          # documented drought years, RGBA 0-1, muted grey tint
# Counts and return periods: from the page background through the dry classes (a Plotly colour scale)
SEQUENTIAL = [[0.0, BG], [0.35, CLASS_PALETTE["Moderately dry"]], [0.7, CLASS_PALETTE["Severely dry"]],
              [1.0, CLASS_PALETTE["Extremely dry"]]]


def rgba_css(c: tuple) -> str:
    """RGBA tuple with 0-1 channels -> CSS 'rgba(r, g, b, a)' string for Plotly."""
    return f"rgba({round(c[0] * 255)}, {round(c[1] * 255)}, {round(c[2] * 255)}, {c[3]})"


def hex_rgba(hex_colour: str, alpha: float) -> str:
    """'#2B6CB0', 0.18 -> 'rgba(43,108,176,0.18)', for see-through fills in the palette colours."""
    h = hex_colour.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"
