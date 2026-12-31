"""
forecast_v2_page.py
===================
The "Forecast" page of the dashboard: the 12-month drought outlook made by
forecast_v2.py, written for farmers and extension officers.

Where it sits in the pipeline:

    forecast_v2.py -> forecast_v2_outputs/*.csv -> forecast_v2_page (this module)
                                                -> dashboard.py "Forecast"

The page only reads saved results. It trains nothing and writes nothing.
A number that is not in the saved files is shown as "not available".

The page answers one question, "what is coming?". The forecast is the DIRECT
one (each index forecast straight from past months), made from data up to
October 2026 by forecast_v2_oct26.py: live_forecast_v2_direct_oct26.csv. The
skill, tiles and trusted range come from the direct scores of the 11-fold
evaluation, which was not rerun. The two-stage forecast
(live_forecast_v2_oct26.csv) runs too wet and is shown only when the
"Compare with two-stage" toggle is on; values stuck at the index ceiling are
left out of that line here (the CSV keeps them). The evaluation charts sit in
one collapsed expander, "How reliable is this forecast?".

Every date on the page (last data month, forecast months) is read from the
files; "today" is the computer's date.

Data loading (load_tables, page_data) has no Streamlit layout calls, so
test_forecast_v2_page.py can check it without starting the app.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import common
import thresholds as TH
import ui
from theme import INDEX_COLOURS

OUT = Path("forecast_v2_outputs")
NA = "not available"
LIVE_FILE, LIVE2_FILE = "live_forecast_v2_direct_oct26.csv", "live_forecast_v2_oct26.csv"
OBS_FILE = OUT / "input_data_to_2026_10" / "indices_19cells_to_2026_10.csv"     # observed indices to the last data month
# Highest value an index can take: the fits clip probabilities at 1 - 1e-6. A two-stage forecast there is not meaningful.
CEILING = float(stats.norm.ppf(1 - 1e-6))

# The five indices on this page. MSDI-1 is left out: the paper gives it no dry threshold.
INDEX_NAMES = {"SPI1": "SPI-1", "SPI3": "SPI-3", "SSI1": "SSI-1", "SSI3": "SSI-3", "MSDI3": "MSDI-3"}
INDEX_WORDS = {"SPI1": "rainfall this month", "SPI3": "rainfall over 3 months", "SSI1": "soil moisture this month",
               "SSI3": "soil moisture over 3 months", "MSDI3": "rainfall and heat over 3 months"}
THRESHOLD = {"SPI1": common.DRY_THRESHOLD, "SPI3": common.DRY_THRESHOLD, "SSI1": common.DRY_THRESHOLD,
             "SSI3": common.DRY_THRESHOLD, "MSDI3": TH.TABLE4[3][1]}

# Three status colours only: green, amber, red
STATUS_COLOURS = {"green": "#2E7D4F", "amber": "#E3A21A", "red": "#C0392B"}
STATUS_WORDS = {"green": "Trust", "amber": "Use with care", "red": "No skill"}
SEASON_COLOURS = {"Maha": "#2171B5", "Yala": "#F4A259"}       # wet-season blue, dry-season orange
BENCH = "#8A8178"                                              # benchmarks: grey
BAND = 0.80                                                    # width of the forecast band
TWO_COLOUR = "#6E6255"                                         # the two-stage comparison line
# Which saved names hold each method: scores table, its model name, seasonal table, era_check and reliability names
METHOD = {"direct": {"scores": "direct", "model": "direct", "label": "direct"},
          "two-stage": {"scores": "two", "model": "two-stage", "label": "two-stage"}}


# ============================================================================= data

def _version() -> float:
    """Newest modification time of the V2 files, so the cache reloads if they ever change."""
    files = list(OUT.glob("*.csv*")) + ([OBS_FILE] if OBS_FILE.exists() else [])
    return max((p.stat().st_mtime for p in files), default=0.0)


@st.cache_data(show_spinner="Loading the forecast results...")
def load_tables(version: float) -> dict:
    """Every V2 table the page uses, read once. A missing file gives None for that table."""
    def read(name, **kw):
        """One file, or None if it is not there."""
        f = OUT / name
        return pd.read_csv(f, **kw) if f.exists() else None

    t = {"live": read(LIVE_FILE), "live2": read(LIVE2_FILE), "era": read("era_check.csv"),
         "two": read("scores_indices_two_stage.csv"), "direct": read("scores_indices_direct.csv"),
         "raw": read("scores_raw_variables.csv"), "rel": read("reliability.csv")}
    s = read("seasonal_scores.csv")
    t["season"] = None if s is None else s[s["model"] == s["table"]].copy()      # the direct and two-stage rows
    m = read("model_selection_by_fold.csv", usecols=["target", "model"])
    t["chosen"] = None if m is None else pd.crosstab(m["target"], m["model"], normalize="index")
    o = None
    if OBS_FILE.exists():
        # observed indices of every cell and month, up to the month the forecast starts from
        o = pd.read_csv(OBS_FILE, usecols=["cell", "month", *INDEX_NAMES]).melt(["cell", "month"], var_name="target", value_name="obs")
        o["month"] = pd.PeriodIndex(o["month"], freq="M").to_timestamp()
    t["obs"] = o
    return t


def tables() -> dict:
    """The cached tables."""
    return load_tables(_version())


def districts(t: dict) -> dict[str, str]:
    """{district: the NASA grid cell whose forecast it uses}."""
    live = t["live"] if t["live"] is not None else t["live2"]
    if live is None:
        return {}
    return dict(live[["district", "cell"]].drop_duplicates().itertuples(index=False))


def shared_cells(t: dict) -> dict[str, str]:
    """{district: cell} for the districts that use another district's grid cell."""
    return {d: c for d, c in districts(t).items() if d != c}


def lead_status(t: dict, index: str, method: str = "direct") -> pd.DataFrame | None:
    """Skill of the forecast at each lead 1 to 12 (scores_indices_direct.csv for direct), with a status.

    green: skill above 0 with its 95% range also above 0, and still above 0 against a climatology
           from the same side of the 2006 NASA rainfall change.
    amber: skill above 0, but the range reaches 0 or the 2006 check removes it.
    red:   skill at or below 0.
    na:    no saved score for that lead ("not available").
    """
    m = METHOD[method]
    if t[m["scores"]] is None:
        return None
    sc = t[m["scores"]]
    sc = sc[(sc["model"] == m["model"]) & (sc["target"] == index)]
    s = pd.DataFrame({"lead": range(1, 13)}).merge(
        sc[["lead", "skill vs climatology", "skill vs climatology low", "skill vs climatology high"]], on="lead", how="left")
    s.columns = ["lead", "skill", "low", "high"]
    if t["era"] is not None:
        e = t["era"][(t["era"]["approach"] == m["label"]) & (t["era"]["target"] == index)]
        s = s.merge(e[["lead", "skill vs same-side climatology"]].rename(columns={"skill vs same-side climatology": "same side"}),
                    on="lead", how="left")
    else:
        s["same side"] = np.nan
    s["status"] = np.where(s["skill"].isna(), "na", np.where(s["skill"] <= 0, "red",
                           np.where((s["low"] > 0) & (s["same side"] > 0), "green", "amber")))
    return s.reset_index(drop=True)


def reliable_leads(status: pd.DataFrame | None) -> int:
    """How many leads, counting from 1, are green in a row (0 if none or not available)."""
    if status is None:
        return 0
    n = 0
    for s in status.sort_values("lead")["status"]:
        if s != "green":
            break
        n += 1
    return n


def calibration_notes(t: dict, index: str, method: str = "direct") -> dict[int, str]:
    """{lead: 'about right' / 'overstated' / 'understated'} from the saved calibration of the forecast.

    Looks at the months given 40% or more chance of being dry. If on average they were dry 10 points less often than
    forecast, the probabilities are overstated; 10 points more often, understated."""
    if t["rel"] is None:
        return {}
    r = t["rel"][(t["rel"]["target"] == index) & (t["rel"]["model"] == METHOD[method]["model"])]
    out = {}
    for lead, g in r.groupby("lead"):
        g = g[g["mean forecast probability"] >= 0.4]
        if g["months"].sum() < 30:
            out[int(lead)] = "too few high-chance forecasts to judge"
            continue
        gap = np.average(g["observed dry frequency"] - g["mean forecast probability"], weights=g["months"])
        out[int(lead)] = "overstated" if gap < -0.1 else ("understated" if gap > 0.1 else "about right")
    return out


def page_data(district: str, index: str, lead: int) -> dict:
    """Everything one view of the page needs, for one district, index and lead. Missing pieces are None."""
    t = tables()
    cell = districts(t).get(district)

    def pick(table):
        """One district and index of a live table, by lead (None if the file is missing)."""
        if table is None:
            return None
        g = table[(table["district"] == district) & (table["index"] == index)].sort_values("lead")
        return g if len(g) else None
    live, live2 = pick(t["live"]), pick(t["live2"])
    masked = 0
    if live2 is not None:
        # leave a gap where the two-stage value sits at the index ceiling (only in the page; the CSV is unchanged)
        live2 = live2.copy()
        top = live2["forecast"] >= CEILING - 1e-3
        masked = int(top.sum())
        live2.loc[top, ["forecast", "probability dry"]] = np.nan
    obs = None
    if t["obs"] is not None and cell is not None:
        obs = t["obs"][(t["obs"]["cell"] == cell) & (t["obs"]["target"] == index)].sort_values("month").tail(24)
    status = lead_status(t, index)
    return {"district": district, "cell": cell, "index": index, "lead": lead, "live": live, "live2": live2, "masked": masked, "obs": obs,
            "status": status, "reliable": reliable_leads(status), "calibration": calibration_notes(t, index),
            "map": None if t["live"] is None else t["live"][(t["live"]["index"] == index) & (t["live"]["lead"] == lead)],
            "shared": shared_cells(t)}


# ============================================================================= small helpers

def _month(ts) -> str:
    """'Oct 2026'."""
    return pd.Timestamp(ts).strftime("%b %Y")


def _months(n: int) -> str:
    """'1 month', '3 months'."""
    return f"{n} month{'s' if n != 1 else ''}"


def _pct(p: float) -> str:
    """A probability as a short percentage, never claiming 0% or 100%."""
    if pd.isna(p):
        return NA
    return "under 1%" if p < 0.005 else ("over 99%" if p > 0.995 else f"{p:.0%}")


def _unit(index: str) -> str:
    """Axis unit of an index."""
    return "index value" if index.startswith("MSDI") else "standard deviations"


def _dry_rule(index: str) -> str:
    """'at or below -1' or 'below -1.3'."""
    return f"below {THRESHOLD[index]:g}" if index.startswith("MSDI") else f"at or below {THRESHOLD[index]:g}"


def summary_sentence(d: dict) -> str:
    """One plain sentence of the outlook, built from the forecast and the trusted range."""
    name = f"Outlook for {d['district']} ({INDEX_NAMES[d['index']]})"
    live, n = d["live"], d["reliable"]
    if live is None or live.empty:
        return f"{name}: forecast {NA}."
    if n == 0:
        return f"{name}: no reliable signal at any lead; use the normal for the time of year."
    near = live[live["lead"] <= n]
    top = near.loc[near["probability dry"].idxmax()]
    p = float(top["probability dry"])
    when = _month(pd.Period(top["month"], freq="M").to_timestamp())
    if p >= 0.5:
        text = f"dry conditions likely by {when} ({_pct(p)} chance)"
    elif p >= 0.2:
        text = f"some chance of a dry month in the next {_months(n)} (highest {_pct(p)}, {when})"
    else:
        text = f"dry conditions unlikely in the next {_months(n)}"
    return f"{name}: {text}" + (", then no reliable signal." if n < 12 else ".")


# ============================================================================= charts

def forecast_chart(d: dict, compare: bool = False):
    """Last 24 observed months, the next 12 forecast months with an 80% band, the dry zone and the trusted range.

    compare=True adds the two-stage forecast as a thin dashed grey line."""
    idx, live, obs = d["index"], d["live"], d["obs"]
    colour = INDEX_COLOURS[idx.rstrip("13")]
    cut = THRESHOLD[idx]
    z = stats.norm.ppf(0.5 + BAND / 2)
    x_f = pd.PeriodIndex(live["month"], freq="M").to_timestamp()
    lo, hi = live["forecast"] - z * live["residual sd"], live["forecast"] + z * live["residual sd"]
    ys = [lo.min(), hi.max(), cut] + ([obs["obs"].min(), obs["obs"].max()] if obs is not None and len(obs) else [])
    if compare and d["live2"] is not None:
        ys += [d["live2"]["forecast"].min(), d["live2"]["forecast"].max()]
    y0, y1 = min(ys) - 0.3, max(ys) + 0.3
    fig = go.Figure()
    x_start = obs["month"].min() if obs is not None and len(obs) else x_f.min()
    fig.add_hrect(y0=y0, y1=cut, fillcolor=ui.DRY_SHADE, line_width=0, layer="below")
    n = d["reliable"]
    if n < 12:                                       # lighter, hatched band where the forecast is not trusted
        xa = x_f[n] - pd.Timedelta(days=15)
        xb = x_f.max() + pd.Timedelta(days=15)
        fig.add_trace(go.Scatter(x=[xa, xb, xb, xa, xa], y=[y0, y0, y1, y1, y0], fill="toself", mode="none",
                                 fillcolor="rgba(140,130,120,0.10)",
                                 fillpattern=dict(shape="/", fgcolor="rgba(110,98,85,0.35)", size=10, solidity=0.15),
                                 name="not reliable", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=list(x_f) + list(x_f[::-1]), y=list(hi) + list(lo[::-1]), fill="toself",
                             fillcolor=f"rgba({int(colour[1:3], 16)},{int(colour[3:5], 16)},{int(colour[5:7], 16)},0.18)",
                             line=dict(width=0), name=f"{BAND:.0%} range", hoverinfo="skip"))
    if obs is not None and len(obs):
        fig.add_trace(go.Scatter(x=obs["month"], y=obs["obs"], name="observed", mode="lines+markers",
                                 line=dict(color=ui.INK, width=1.8), marker=dict(size=4),
                                 hovertemplate="%{x|%b %Y}: observed %{y:.2f}<extra></extra>"))
        x_line, y_line = [obs["month"].iloc[-1]] + list(x_f), [obs["obs"].iloc[-1]] + list(live["forecast"])
    else:
        x_line, y_line = list(x_f), list(live["forecast"])
    fig.add_trace(go.Scatter(x=x_line, y=y_line, name="forecast", mode="lines+markers",
                             line=dict(color=colour, width=2.4), marker=dict(size=6),
                             customdata=np.r_[[np.nan] * (len(x_line) - len(live)), live["probability dry"] * 100],
                             hovertemplate="%{x|%b %Y}: forecast %{y:.2f}, %{customdata:.0f}% chance dry<extra></extra>"))
    if compare and d["live2"] is not None:
        l2 = d["live2"]
        fig.add_trace(go.Scatter(x=pd.PeriodIndex(l2["month"], freq="M").to_timestamp(), y=l2["forecast"],
                                 name="two-stage", mode="lines+markers",
                                 line=dict(color=TWO_COLOUR, width=1.6, dash="dash"), marker=dict(size=5, symbol="diamond"),
                                 customdata=l2["probability dry"] * 100,
                                 hovertemplate="%{x|%b %Y}: two-stage %{y:.2f}, %{customdata:.0f}% chance dry<extra></extra>"))
    fig.add_hline(y=cut, line_dash="dash", line_color=ui.DRY_LINE)
    fig.add_annotation(x=x_start, y=cut, text=f"dry line ({cut:g})", showarrow=False, xanchor="left", yanchor="top",
                       font=dict(size=11, color=ui.DRY_LINE), bgcolor="rgba(255,255,255,.7)")
    origin = pd.Period(live["forecast origin"].iloc[0], freq="M").to_timestamp()
    today = pd.Timestamp.today().normalize()
    # "last data" is labelled to the left of its line, "today" to the right of its own, so the two never overlap
    for x, text, dash, side in ((origin, f"last data ({_month(origin)})", "solid", "right"), (today, "today", "dot", "left")):
        if x_start <= x <= x_f.max() + pd.Timedelta(days=31):
            fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line=dict(color=ui.MUTED, width=1, dash=dash))
            fig.add_annotation(x=x, y=1, yref="paper", text=text, showarrow=False, xanchor=side, yanchor="top",
                               xshift=-3 if side == "right" else 3, font=dict(size=11, color=ui.MUTED),
                               bgcolor="rgba(255,255,255,.8)")
    fig.update_layout(title=f"{INDEX_NAMES[idx]}, {d['district']}: last 24 months and the next 12", hovermode="closest")
    fig.update_yaxes(range=[y0, y1])
    fig = ui.style_fig(fig, 470, x_title="Month", y_title=f"{INDEX_NAMES[idx]} ({_unit(idx)})")
    # Legend on its own line under the title, left-aligned, with room above the plot. Short labels and a fixed entry
    # width keep it on one line on a computer and on two or three rows on a phone.
    fig.update_layout(margin=dict(t=112), title=dict(y=0.985, yanchor="top"),
                      legend=dict(orientation="h", x=0, xanchor="left", y=1.03, yanchor="bottom",
                                  entrywidth=72, entrywidthmode="pixels"))
    return fig


def gauge(p: float):
    """A small half-circle gauge of the chance of a dry month, 0 to 100%."""
    fig = go.Figure(go.Indicator(mode="gauge", value=p * 100,
                                 gauge=dict(axis=dict(range=[0, 100], tickvals=[0, 25, 50, 75, 100],
                                                      ticktext=["0%", "25%", "50%", "75%", "100%"]),
                                            bar=dict(color=ui.DRY_LINE, thickness=0.35),
                                            bgcolor="#F1ECE4", borderwidth=0)))
    fig.update_layout(height=170, margin=dict(l=34, r=34, t=22, b=8), paper_bgcolor=ui.CARD,
                      font=dict(family=ui.FONT, color=ui.INK, size=12))
    return fig


def calibration_chart(t: dict, index: str, lead: int, method: str = "direct"):
    """Forecast probability against how often those months turned out dry, for the nearest saved lead."""
    r = t["rel"][(t["rel"]["target"] == index) & (t["rel"]["model"] == METHOD[method]["model"])]
    have = sorted(r["lead"].unique())
    use = min(have, key=lambda h: (abs(h - lead), h))
    g = r[r["lead"] == use]
    colour = INDEX_COLOURS[index.rstrip("13")]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=BENCH, dash="dash"),
                             name="perfect", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=g["mean forecast probability"], y=g["observed dry frequency"], mode="lines+markers",
                             line=dict(color=colour, width=2), name="this forecast",
                             marker=dict(size=np.clip(np.sqrt(g["months"]) / 2.5, 5, 22), color=colour),
                             customdata=g["months"],
                             hovertemplate="said %{x:.0%}: dry %{y:.0%} of the time (%{customdata} months)<extra></extra>"))
    fig.update_layout(title=f"Did the chances come true? (lead {use})")
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    return ui.style_fig(fig, 300, x_title="forecast chance of a dry month (%)", y_title="months that were dry (%)"), use


def map_figure(d: dict):
    """District map of the forecast index for the chosen lead, with markers on the districts that share a cell."""
    m = d["map"].rename(columns={"district": "District", "forecast": "value"})
    month = _month(pd.Period(m["month"].iloc[0], freq="M").to_timestamp())
    name = INDEX_NAMES[d["index"]]
    fig = ui.district_map(m[["District", "value", "class"]], colour_by="value", height=560, value_label=name,
                          title=f"{name} forecast for {month} ({_months(d['lead'])} ahead)")
    _, lab = ui.district_geojson()
    sh = lab[lab["District"].isin(d["shared"])].copy()
    sh["tip"] = [f"{x} has no NASA grid cell of its own; it uses {d['shared'][x]}'s, so both forecasts are the same."
                 for x in sh["District"]]
    fig.add_trace(go.Scattermap(lat=sh["lat"] - 0.05, lon=sh["lon"], mode="markers", name="shares a grid cell",
                                 marker=dict(size=9, color=ui.INK), text=sh["tip"], hovertemplate="%{text}<extra></extra>",
                                 showlegend=True))
    fig.update_layout(legend=dict(x=0.01, y=0.01, yanchor="bottom", bgcolor="rgba(255,255,255,.88)"))
    return fig


def skill_chart(t: dict, index: str, lead: int, compare: bool = False):
    """Skill against climatology across leads: the direct forecast, persistence and climatology (0).

    Persistence is the same series for both methods, so it is read from the two-stage scores file.
    compare=True adds the two-stage skill as a dashed grey line."""
    colour = INDEX_COLOURS[index.rstrip("13")]
    fig = go.Figure()
    f = t["direct"][(t["direct"]["target"] == index) & (t["direct"]["model"] == "direct")].sort_values("lead")
    fig.add_trace(go.Scatter(x=list(f["lead"]) + list(f["lead"][::-1]),
                             y=list(f["skill vs climatology high"]) + list(f["skill vs climatology low"][::-1]),
                             fill="toself", fillcolor=f"rgba({int(colour[1:3], 16)},{int(colour[3:5], 16)},{int(colour[5:7], 16)},0.15)",
                             line=dict(width=0), name="95% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=f["lead"], y=f["skill vs climatology"], mode="lines+markers", name="this forecast (direct)",
                             line=dict(color=colour, width=2.4), hovertemplate="lead %{x}: skill %{y:.2f}<extra></extra>"))
    if compare and t["two"] is not None:
        g = t["two"][(t["two"]["target"] == index) & (t["two"]["model"] == "two-stage")].sort_values("lead")
        fig.add_trace(go.Scatter(x=g["lead"], y=g["skill vs climatology"], mode="lines+markers", name="two-stage (comparison)",
                                 line=dict(color=TWO_COLOUR, width=1.6, dash="dash"), marker=dict(symbol="diamond", size=5),
                                 hovertemplate="lead %{x}: two-stage skill %{y:.2f}<extra></extra>"))
    p = pd.DataFrame(columns=["lead", "skill vs climatology"]) if t["two"] is None else \
        t["two"][(t["two"]["target"] == index) & (t["two"]["model"] == "persistence")].sort_values("lead")
    fig.add_trace(go.Scatter(x=p["lead"], y=p["skill vs climatology"], mode="lines", name="persistence (repeat this month)",
                             line=dict(color=BENCH, width=1.6, dash="dot"), hovertemplate="lead %{x}: skill %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[1, 12], y=[0, 0], mode="lines", name="climatology (normal for the month)",
                             line=dict(color=BENCH, width=1.6, dash="dash"), hoverinfo="skip"))
    fig.add_vline(x=lead, line_color=ui.MUTED, line_width=1, line_dash="dot")
    fig.update_layout(title=f"{INDEX_NAMES[index]}: how much better than the normal, by months ahead")
    fig.update_xaxes(tickvals=list(range(1, 13)))
    return ui.style_fig(fig, 380, x_title="months ahead (lead)", y_title="skill against climatology (0 = no better)")


def season_chart(t: dict, index: str, method: str = "direct"):
    """Skill against climatology in Yala and Maha, by lead, with 95% ranges, for one method."""
    s = t["season"][(t["season"]["target"] == index) & (t["season"]["table"] == method)]
    fig = go.Figure()
    for season, label in (("Maha", "Maha (Sep to Mar)"), ("Yala", "Yala (May to Aug)")):
        g = s[s["season"] == season].sort_values("lead")
        fig.add_trace(go.Bar(x=g["lead"], y=g["skill vs climatology"], name=label, marker_color=SEASON_COLOURS[season],
                             error_y=dict(type="data", symmetric=False, color=ui.MUTED, thickness=1,
                                          array=g["skill vs climatology high"] - g["skill vs climatology"],
                                          arrayminus=g["skill vs climatology"] - g["skill vs climatology low"]),
                             hovertemplate=f"{season}, lead %{{x}}: skill %{{y:.2f}}<extra></extra>"))
    fig.add_hline(y=0, line_color=BENCH, line_dash="dash")
    fig.update_layout(title=f"{INDEX_NAMES[index]}: skill in each growing season", barmode="group")
    fig.update_xaxes(tickvals=list(range(1, 13)))
    return ui.style_fig(fig, 340, x_title="months ahead (lead)", y_title="skill against climatology (0 = no better)")


MODEL_NAMES = {"ridge": "Ridge", "svr": "SVR", "rf": "Random forest", "xgb": "XGBoost"}
RAW_NAMES = {"rain": "Rainfall (mm)", "soil": "Soil wetness (0 to 1)", "ts": "Ground temperature (°C)", "t2m": "Air temperature (°C)"}


def mean_bias(t: dict, index: str, method: str) -> float:
    """Average bias (forecast minus observed) over leads 1 to 12, from the saved scores; NaN if not available."""
    m = METHOD[method]
    if t[m["scores"]] is None:
        return np.nan
    sc = t[m["scores"]]
    return float(sc[(sc["target"] == index) & (sc["model"] == m["model"])]["bias"].mean())


def method_caption(t: dict, index: str) -> str:
    """One caption: direct is the main method, and why (the two-stage wet bias, with this index's numbers)."""
    b2, bd = mean_bias(t, index, "two-stage"), mean_bias(t, index, "direct")
    nums = (f" For {INDEX_NAMES[index]} the two-stage forecast is on average {b2:+.2f} above what happened, the direct one "
            f"{bd:+.2f}." if pd.notna(b2) and pd.notna(bd) else "")
    return ("Direct is the main method: it forecasts the drought index straight from the last 12 months. The two-stage "
            "method forecasts rain, soil and heat first and then converts them, which makes it lean wet (it forecasts "
            "average rain, and average rain gives a wetter index than a typical month), so it misses droughts." + nums)


def bias_note(t: dict, index: str) -> str:
    """A bullet on the average bias of the direct forecast for this index, from the saved scores."""
    b = mean_bias(t, index, "direct")
    if pd.isna(b):
        return f"- **Bias:** {NA}.\n"
    if b > 0.1:
        return (f"- **This forecast leans wet** for {INDEX_NAMES[index]} (on average {b:+.2f} above what happened), so it "
                "can miss droughts. Treat a moderate chance of a dry month as a real warning.\n")
    if b < -0.1:
        return f"- **This forecast leans dry** for {INDEX_NAMES[index]} (on average {b:+.2f}), so it can raise false alarms.\n"
    return f"- **Bias:** small for {INDEX_NAMES[index]} (on average {b:+.2f}).\n"


def model_table(t: dict, lead: int) -> tuple[pd.DataFrame, str]:
    """Held-out error (RMSE) of the four model types at one lead, and how often each was chosen, plus a takeaway."""
    rows = []
    for table, names, group in ((t["direct"], INDEX_NAMES, "drought index (direct: the main forecast)"),
                                (t["raw"], RAW_NAMES, "weather (used by the two-stage comparison)")):
        if table is None:
            continue
        for key, label in names.items():
            g = table[(table["target"] == key) & (table["lead"] == lead)].set_index("model")
            if g.empty:
                continue
            row = {"what is forecast": label, "kind": group}
            for m, mn in MODEL_NAMES.items():
                row[f"{mn} error"] = round(float(g.loc[m, "RMSE"]), 3) if m in g.index else NA
            if t["chosen"] is not None and key in t["chosen"].index:
                c = t["chosen"].loc[key]
                row["chosen most often"] = f"{MODEL_NAMES[c.idxmax()]} ({c.max():.0%})"
            else:
                row["chosen most often"] = NA
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df, f"Model comparison {NA}."
    err = df[[f"{m} error" for m in MODEL_NAMES.values()]].apply(pd.to_numeric, errors="coerce")
    spread = ((err.max(axis=1) - err.min(axis=1)) / err.min(axis=1)).max()
    most = None
    if t["chosen"] is not None:
        allc = t["chosen"].mean()
        most = f"{MODEL_NAMES[allc.idxmax()]} was chosen most often overall"
    take = (f"At {_months(lead)} ahead the four model types differ in error by at most {spread:.0%}, so the choice of "
            f"model matters little" + (f"; {most}." if most else "."))
    return df, take


# ============================================================================= page

CSS = """
<style>
.fc-tiles { display:grid; grid-template-columns:repeat(auto-fill,minmax(82px,1fr)); gap:6px; margin:4px 0 6px; }
.fc-tile { border-radius:8px; padding:6px 4px; text-align:center; border:1px solid rgba(0,0,0,.08); }
.fc-tile .m { font-size:12px; font-weight:700; }
.fc-tile .l { font-size:11px; opacity:.85; }
.fc-tile .v { font-size:17px; font-weight:800; line-height:1.2; }
.fc-tile.sel { outline:3px solid #2B2118; outline-offset:1px; }
.fc-key { display:flex; flex-wrap:wrap; gap:4px 14px; font-size:12.5px; margin-bottom:6px; }
.fc-key span.sw { display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:4px; vertical-align:-1px; }
.fc-big { font-size:40px; font-weight:800; line-height:1.05; }
</style>
"""


def _tiles(d: dict) -> str:
    """HTML of the 12 reliability tiles."""
    s, live = d["status"], d["live"]
    months = dict(zip(live["lead"], live["month"])) if live is not None else {}
    out = []
    for _, r in s.iterrows():
        m = months.get(r["lead"])
        when = _month(pd.Period(m, freq="M").to_timestamp()) if m else f"lead {int(r['lead'])}"
        if r["status"] == "na":                    # no saved score: a plain tile, not a fourth status colour
            out.append(f"<div class='fc-tile' style='background:{ui.CARD};color:{ui.MUTED}'><div class='m'>{when}</div>"
                       f"<div class='l'>{_months(int(r['lead']))} ahead</div><div class='l'>{NA}</div></div>")
            continue
        bg = STATUS_COLOURS[r["status"]]
        fg = ui.text_colour_on(bg)
        tip = (f"Skill {r['skill']:+.2f} (95% range {r['low']:+.2f} to {r['high']:+.2f}); against a climatology from the same "
               f"side of 2006: {r['same side']:+.2f}" if pd.notna(r["same side"]) else f"Skill {r['skill']:+.2f}")
        out.append(f"<div class='fc-tile{' sel' if r['lead'] == d['lead'] else ''}' style='background:{bg};color:{fg}' title='{tip}'>"
                   f"<div class='m'>{when}</div><div class='l'>{_months(int(r['lead']))} ahead</div>"
                   f"<div class='v'>{r['skill']:+.2f}</div></div>")
    return "<div class='fc-tiles'>" + "".join(out) + "</div>"


def _key() -> str:
    """Legend of the three status colours."""
    items = "".join(f"<span><span class='sw' style='background:{c}'></span>{STATUS_WORDS[k]}</span>"
                    for k, c in STATUS_COLOURS.items())
    return f"<div class='fc-key'>{items}</div>"


MASK_NOTE = ("Some two-stage SSI-1 values are left out. After a very wet month the soil model predicts wetness above "
             "anything observed since 1984, so the index hits its maximum and the value is not meaningful.")


def forecast_span(live: pd.DataFrame) -> str:
    """'Forecast from Oct 2026 data, Nov 2026 to Oct 2027', read from the forecast file."""
    origin = pd.Period(live["forecast origin"].iloc[0], freq="M").to_timestamp()
    months = pd.PeriodIndex(live["month"], freq="M")
    return f"Forecast from {_month(origin)} data, {_month(months.min().to_timestamp())} to {_month(months.max().to_timestamp())}"


def limits_note(d: dict) -> str:
    """The short, always-visible note on the forecast's limits: useful range, the 2006 change and shared cells."""
    n, idx = d["reliable"], INDEX_NAMES[d["index"]]
    rng = (f"trusted for {_months(n)} ahead for {idx} (the green tiles below); beyond that, treat it as no better than "
           "the normal for the month" if n else f"not trusted at any lead for {idx}; use the normal for the month")
    shared = (f" {d['district']} has no NASA grid cell of its own, so it shows {d['cell']}'s forecast."
              if d["district"] != d["cell"] else "")
    return (f"**Limits.** Useful range: {rng}. NASA's rainfall data change in January 2006, which can make forecasts "
            f"further ahead look better than they are; the tiles already allow for this.{shared} "
            "A statistical guide, not an official warning: check the Department of Meteorology before acting.")


def page_forecast():
    """The Forecast page: what is coming, with the evaluation in one collapsed expander."""
    st.markdown(CSS, unsafe_allow_html=True)
    t = tables()
    dmap = districts(t)
    if not dmap or t["live"] is None:
        ui.page_header("Drought forecast")
        st.warning(f"The forecast is {NA}: forecast_v2_outputs/{LIVE_FILE} is missing. "
                   "Run py -3.12 forecast_v2_oct26.py --live to make it.")
        return

    # ---- controls (drawn first so the header can use them)
    names = sorted(dmap)
    side = ui.selection()["district"]
    if "fc2_district" not in st.session_state:
        st.session_state["fc2_district"] = side if side in names else "Anuradhapura"
    head = st.container()
    c1, c2, c3 = st.columns([1, 1.5, 1.3])
    district = c1.selectbox("District", names, key="fc2_district")
    index = c2.segmented_control("Index", list(INDEX_NAMES), default="SPI3", key="fc2_index",
                                 format_func=INDEX_NAMES.get) or "SPI3"
    lead = c3.slider("Lead (months ahead)", 1, 12, 1, key="fc2_lead")
    compare = st.toggle("Compare with two-stage", key="fc2_compare",
                        help="Adds the two-stage forecast as a dashed grey line (the main forecast is the direct one).")
    d = page_data(district, index, lead)
    live = d["live"]

    # ---- header, summary sentence, limits and metric cards
    origin = pd.Period(live["forecast origin"].iloc[0], freq="M")
    with head:
        ui.page_header("Drought forecast", f"{forecast_span(live)}. {INDEX_NAMES[index]} measures {INDEX_WORDS[index]}.")
        st.markdown(f"### {summary_sentence(d)}")
    st.info(limits_note(d))
    row = live[live["lead"] == lead].iloc[0]
    target = pd.Period(row["month"], freq="M")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Forecast for {_month(target.to_timestamp())}", f"{row['forecast']:+.2f}", help=f"{INDEX_NAMES[index]} value")
    k2.metric("Expected class", row["class"])
    k3.metric("Chance of a dry month", _pct(row["probability dry"]))
    k4.metric("Trusted range", _months(d["reliable"]) if d["reliable"] else "none",
              help="Leads in a row, from 1 month ahead, that are green in the strip below.")
    st.caption(f"Data: NASA POWER monthly (MERRA-2) to {_month(origin.to_timestamp())}, the latest month published. "
               f"{INDEX_NAMES[index]} counts as dry when {_dry_rule(index)}.")

    # ---- forecast chart
    ui.show_chart(forecast_chart(d, compare), key="fc2_main",
                  caption="Black is what happened, the coloured line is the forecast with its likely range (80% of months fall "
                          "inside it). Below the dashed line (red background) is dry. The hatched months are beyond the "
                          "trusted range: do not rely on them."
                          + (" The dashed grey line is the two-stage forecast, for comparison only." if compare else ""))
    if compare and d["masked"]:
        st.caption(MASK_NOTE)

    # ---- reliability strip
    st.subheader("How far ahead can you trust this?")
    if d["status"] is None:
        st.info(f"Skill by lead is {NA}.")
    else:
        st.markdown(_key() + _tiles(d), unsafe_allow_html=True)
        st.caption("Each tile is one month ahead; the number is the skill (0 = no better than the normal for that month). "
                   "Green: clearly better, also after allowing for the 2006 NASA rainfall change. Amber: a small or uncertain "
                   "gain. Red: no better than the normal. Skill is for all of Sri Lanka (19 grid cells).")

    # ---- dry-month chance
    st.subheader(f"Chance of a dry month in {_month(target.to_timestamp())}")
    a, b = st.columns([1, 1.2])                        # the number on the left, the gauge beside it (stacked on a phone)
    with a:
        st.markdown(f"<div class='fc-big'>{_pct(row['probability dry'])}</div>"
                    f"<div style='color:{ui.MUTED}'>chance that {INDEX_WORDS[index]} is dry ({_dry_rule(index)})</div>",
                    unsafe_allow_html=True)
    with b:
        st.plotly_chart(gauge(float(row["probability dry"])), use_container_width=True, key="fc2_gauge",
                        config={"displayModeBar": False})

    # ---- map
    st.subheader("All districts")
    if d["map"] is None or d["map"].empty:
        st.info(f"Map {NA}.")
    else:
        ui.show_map(map_figure(d), key="fc2_map",
                    caption="Brown is drier than normal, blue wetter. Dots mark the six districts that share a NASA grid cell "
                            "with a neighbour, so their forecast is the neighbour's. Hover for details.")

    # ---- evaluation, collapsed
    with st.expander("How reliable is this forecast?", expanded=False):
        st.caption(method_caption(t, index))
        st.markdown(
            "- **Skill** is how much better the forecast was than simply guessing the normal for that month, in a test on "
            "1984 to 2026 that kept the tested years out of training. 0 means no better, 1 would be perfect.\n"
            "- **Skill is the main number, not R².** R² does not say whether the forecast beats the normal for the month.\n"
            + bias_note(t, index))
        if t["direct"] is None:
            st.info(f"Skill by lead {NA}.")
        else:
            ui.show_chart(skill_chart(t, index, lead, compare), key="fc2_skill",
                          caption="Above the dashed line the forecast beats the normal for the month. Look for where the "
                                  "coloured line meets the dashed line: that is where to stop trusting it."
                                  + (" The dashed grey line with diamonds is the two-stage method." if compare else ""))
        if t["season"] is None or t["season"][(t["season"]["target"] == index) & (t["season"]["table"] == "direct")].empty:
            st.info(f"Season comparison {NA}.")
        else:
            ui.show_chart(season_chart(t, index), key="fc2_season",
                          caption="Compare the two bars at each lead: the taller one is the season this forecast handles "
                                  "better. April is in neither season.")
        if t["rel"] is None:
            st.info(f"Calibration plot {NA}.")
        else:
            fig, used = calibration_chart(t, index, lead)
            notes = d["calibration"]
            ui.show_chart(fig, key="fc2_cal",
                          caption=("Points on the dashed line mean the stated chance came true that often; below it, the "
                                   "chance was too high. " + (f"Saved only for leads 1, 3, 6 and 12, so lead {used} is shown. "
                                                              if used != lead else "")
                                   + ("Chances were " + "; ".join(f"{v} at {_months(k)} ahead" for k, v in sorted(notes.items()))
                                      + "." if notes else f"Calibration check {NA}.")))
        df, take = model_table(t, lead)
        st.markdown("**Model comparison.** " + take)
        if not df.empty:
            st.dataframe(df, width="stretch", hide_index=True)
            st.caption(f"Error is the held-out RMSE at {_months(lead)} ahead (in the unit of what is forecast; smaller is "
                       "better). 'Chosen most often' is how often a model won the fair selection across all folds, cells and leads.")
