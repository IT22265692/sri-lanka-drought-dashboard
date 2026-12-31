"""
ui_maps.py
==========
Basemaps for every district map: Light (CARTO Positron without place names, a plain light grey map, the default, so the
class colours and the district names stand out), Satellite (Esri World Imagery) or Street (OpenStreetMap). All three are free raster or
vector tiles that need no token or API key.

How it fits:
    ui.district_map() builds a Plotly choropleth  ->  ui.show_map() calls apply_basemap() and
    attribution()  ->  the map is drawn on the chosen basemap with the required credit line under it.

The choice is one sidebar control (basemap_control), so it applies to every map on every page.
Nothing here changes the district values or classes; only the background and the transparency.
"""
from __future__ import annotations

import streamlit as st

from theme import INK


ESRI_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
OSM_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"

# Credit lines required by the tile providers' terms of use
ESRI_CREDIT = ("Imagery: Tiles © Esri. Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community "
               "(<a href='https://www.esri.com' target='_blank'>esri.com</a>)")
OSM_CREDIT = ("Map data © <a href='https://www.openstreetmap.org/copyright' target='_blank'>OpenStreetMap</a> "
              "contributors")
CARTO_CREDIT = f"Basemap © <a href='https://carto.com/attributions' target='_blank'>CARTO</a>, {OSM_CREDIT}"

BASEMAPS = {
    "Light": {"style": "carto-positron-nolabels", "url": None, "credit": CARTO_CREDIT, "opacity": 0.85,   # no place names
              "label_colour": INK},
    "Satellite": {"style": "white-bg", "url": ESRI_URL, "credit": ESRI_CREDIT, "opacity": 0.65,
                  "label_colour": "#FFFFFF"},
    "Street": {"style": "white-bg", "url": OSM_URL, "credit": OSM_CREDIT, "opacity": 0.65,
               "label_colour": INK},
}
DEFAULT = "Light"
KEY = "g_basemap"


def basemap_control() -> None:
    """The sidebar switch between the Light (default), Satellite and Street basemaps (one choice for every map)."""
    st.sidebar.segmented_control("Map background", list(BASEMAPS), default=DEFAULT, key=KEY,
                                 help="A plain light background, satellite photos, or a street map. "
                                      "District colours are see-through on Satellite and Street so the ground "
                                      "below stays visible.")


def current() -> str:
    """The basemap chosen in the sidebar (Light until the user picks another)."""
    return st.session_state.get(KEY) or DEFAULT


def _style_traces(traces, b: dict) -> None:
    """District polygons: see-through fill and thin white borders. District-name labels: readable colour.
    Overlay polygons with no hover (such as the outline of the picked district) are left as they are."""
    for tr in traces:
        if tr.type == "choroplethmap" and tr.hoverinfo != "skip":
            tr.marker.opacity = b["opacity"]
            tr.marker.line.width = 0.8
            tr.marker.line.color = "white"
        elif tr.type == "scattermap" and tr.mode == "text":
            tr.textfont.color = b["label_colour"]


def apply_basemap(fig, name: str | None = None):
    """Put a map figure on the chosen basemap. Works on figures from ui.district_map and on plain
    px.choropleth_map figures, including animated ones (every frame is styled the same)."""
    b = BASEMAPS[name or current()]
    # The credit line goes under the map (attribution()), so the map itself stays uncluttered
    layers = [] if b["url"] is None else [dict(below="traces", sourcetype="raster", source=[b["url"]])]
    fig.update_layout(map_style=b["style"], map_layers=layers)
    _style_traces(fig.data, b)
    for fr in fig.frames or []:
        _style_traces(fr.data, b)
    return fig


def attribution(name: str | None = None) -> None:
    """The credit line for the basemap in use, shown under the map."""
    st.markdown(f"<div class='map-attrib'>{BASEMAPS[name or current()]['credit']}</div>", unsafe_allow_html=True)


def hover_template(value_label: str, has_value: bool, has_class: bool, when: str | None) -> str:
    """Hover card text: district in bold, then index value, class and month where they are known."""
    lines = ["<b>%{location}</b>"]
    if has_value:
        lines.append(f"{value_label}: %{{customdata[0]:.2f}}")
    if has_class:
        lines.append("Class: %{customdata[1]}")
    if when:
        lines.append(f"Month: {when}")
    return "<br>".join(lines) + "<extra></extra>"
