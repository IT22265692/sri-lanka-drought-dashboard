"""
forecast_v2_intervals_page.py
=============================
The "Forecast" page of the dashboard: the DIRECT 1-to-12-month drought forecast,
shown as a range and judged by interval estimation (coverage, width, Winkler score).

Where it sits in the pipeline:

    forecast_v2.py           -> forecast_v2_outputs/oof_indices.csv.gz, scores files
    forecast_v2_oct26.py     -> forecast_v2_outputs/live_forecast_v2_direct_oct26.csv
    forecast_v2_intervals.py -> forecast_v2_outputs/interval_scores_v2.csv
                             -> forecast_v2_intervals_page (this module) -> dashboard.py "Forecast"

The page only reads forecast_v2_outputs/. It trains nothing and writes nothing, and it
never reads the older forecast_drought.py output folder or the two-stage live forecast
(the two-stage method leans wet and is not what the thesis evaluates). A file that is
missing gives a short notice and the rest of the page still runs.

Headline forecast: live_forecast_v2_direct_oct26.csv (data to October 2026). Its range
is built the same way as the past-forecast band: the forecast plus the lower and upper
quantiles of the past errors (obs - forecast) of the same cell, index and lead, from all
folds of oof_indices.csv.gz (the live month is in no test block). The chance of a dry
month is the share of those same past errors that would take the forecast to the dry
cut-off or below.

The tiles ("range sharper than climatology") come from interval_scores_v2.csv at the 90%
level: green when the interval skill is 0.25 or more, amber from 0.10 up to below 0.25, grey
below 0.10 (internally "red", the status name of the former page).

Sections, top to bottom: outlook sentence and limits; headline with the dry-month gauge;
the 12-month outlook chart; range-sharper-than-climatology tiles; all-districts map; interval reliability
and sharpness; past forecasts with their 90% range; dry-month detection; calibration and
the Maha / Yala skill; supporting evidence (point measures, model comparison); how to read
this. Some charts reuse the drawing functions of forecast_v2_page.py (imported, not edited).
The ranges are on the index scale, never in millimetres of rainfall.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common
import forecast_v2_page as P1                       # drawing helpers of the former Forecast page (not edited)
import thresholds as TH
import ui
from forecast_v2_intervals import cross_conformal
from theme import INDEX_COLOURS

OUT = Path("forecast_v2_outputs")
NA = "not available"
LIVE_FILE = "live_forecast_v2_direct_oct26.csv"     # the direct forecast, data to Oct 2026
FILES = {"live": LIVE_FILE, "intervals": "interval_scores_v2.csv", "direct": "scores_indices_direct.csv",
         "season": "seasonal_scores.csv", "oof": "oof_indices.csv.gz", "rel": "reliability.csv",
         "persistence": "scores_indices_two_stage.csv", "selection": "model_selection_by_fold.csv"}
OBS_FILE = P1.OBS_FILE                               # observed indices up to the last data month
LEVEL = 0.90                                         # the level of the headline range, the chart band and the tiles
MAIN_INDICES = {"SPI3": "SPI-3", "SSI3": "SSI-3", "MSDI3": "MSDI-3"}
MORE_INDICES = {"SPI1": "SPI-1", "SSI1": "SSI-1"}   # MSDI-1 is not offered: the paper gives it no cut-off
INDEX_NAMES = MAIN_INDICES | MORE_INDICES
INDEX_WORDS = P1.INDEX_WORDS
THRESHOLD = {"SPI1": common.DRY_THRESHOLD, "SPI3": common.DRY_THRESHOLD, "SSI1": common.DRY_THRESHOLD,
             "SSI3": common.DRY_THRESHOLD, "MSDI3": TH.TABLE4[3][1]}
MODEL, CLIM, PERS = "model (direct)", "climatology", "persistence"
GREEN_FROM = 0.25                                    # interval skill at or above this is a green tile
AMBER_FROM = 0.10                                    # at or above this (and below GREEN_FROM) is amber; below it grey
SHARPER = "range sharper than climatology"           # the name of the green run of leads, used everywhere on the page
TILE_WORDS = {"green": f"interval skill {GREEN_FROM:.2f} or more", "amber": f"{AMBER_FROM:.2f} to below {GREEN_FROM:.2f}",
              "red": f"below {AMBER_FROM:.2f}"}
# Tile colours from the site palette (theme.py); the status names stay those of the former page
TILE_COLOURS = {"green": ui.PRIMARY, "amber": ui.WARNING, "red": ui.MUTED}
TILE_COLOUR_WORDS = {"green": "green", "amber": "amber", "red": "grey"}
AMBER = ui.WARNING
BENCH = ui.MUTED
OUTSIDE = ui.WARNING
# Colours that the reused forecast_v2_page charts set themselves, and their site-palette replacements
OLD_TO_SITE = {"#8A8178": ui.MUTED, "#6E6255": ui.MUTED, "#2171B5": ui.SECONDARY, "#F4A259": ui.WARNING,
               "#F1ECE4": ui.BG, "#2E7D4F": ui.PRIMARY, "#E3A21A": ui.WARNING, "#C0392B": ui.MUTED}

TILE_RULE = (f"Tile colour from the interval skill of the {LEVEL:.0%} range at each lead (interval_scores_v2.csv): "
             f"green when it is {GREEN_FROM:.2f} or more, amber from {AMBER_FROM:.2f} up to below {GREEN_FROM:.2f}, "
             f"grey below {AMBER_FROM:.2f}. The {SHARPER} is the number of green leads in a row from 1 month ahead. "
             "The number on each tile is the interval skill. The skill is pooled over the 19 grid cells and over all "
             "test years, and is not adjusted for the 2006 NASA rainfall change.")
HOW_TO_READ = [
    "The range is built from past forecast errors of the same cell, index and lead; in the test, the test period never "
    "shapes its own range.",
    "Coverage close to the chosen level means the range is honest; the narrower the range at that coverage, the more useful it is.",
    "Interval skill above 0 means a sharper range than the climatology range at the same coverage; 0 or below means no better "
    "than climatology.",
    "At leads 1 and 2 the 3-month indices share months with the observed record, so skill is partly built in.",
    "Scores are pooled over the 19 independent grid cells; six district pairs share a cell.",
    "The ranges are on the index scale, not in millimetres of rainfall.",
]
POINT_NOTE = "R2 and RMSE judge one number per month. They are shown only as supporting information."
SUPPORT_TITLE = "Supporting evidence (point measures and model comparison)"


# ============================================================================= data

def _version() -> float:
    """Newest modification time of the files this page reads, so the cache reloads if one changes."""
    files = [OUT / f for f in FILES.values()] + [OBS_FILE]
    return max((p.stat().st_mtime for p in files if p.exists()), default=0.0)


@st.cache_data(show_spinner="Loading the forecast results...")
def load_tables(version: float) -> dict:
    """Every table the page uses, read once. A missing file gives None for that table.

    The keys rel, season, direct, two, raw and chosen are the ones the reused forecast_v2_page
    functions expect. "two" holds only the persistence rows of scores_indices_two_stage.csv: persistence
    is the same for every method, and the old page read it from there too. No two-stage forecast is kept."""
    def read(name, **kw):
        """One file from forecast_v2_outputs, or None if it is not there."""
        f = OUT / name
        return pd.read_csv(f, **kw) if f.exists() else None

    t = {k: read(FILES[k]) for k in ("live", "intervals", "direct", "rel")}
    t["oof"] = read(FILES["oof"], usecols=["cell", "target", "lead", "fold", "tp", "obs", "sel", "clim", "pers"])
    if t["oof"] is not None:
        t["oof"] = t["oof"][t["oof"]["target"].isin(INDEX_NAMES)].dropna(subset=["obs", "sel", "clim", "pers"])
    s = read(FILES["season"])
    t["season"] = None if s is None else s[(s["model"] == "direct") & (s["table"] == "direct")].copy()
    p = read(FILES["persistence"])
    t["two"] = None if p is None else p[p["model"] == "persistence"].copy()
    t["raw"] = None                                  # weather targets belong to the two-stage method: not shown
    m = read(FILES["selection"], usecols=["target", "model"])
    m = None if m is None else m[m["target"].isin(P1.INDEX_NAMES)]
    t["chosen"] = None if m is None or m.empty else pd.crosstab(m["target"], m["model"], normalize="index")
    o = None
    if OBS_FILE.exists():
        o = pd.read_csv(OBS_FILE, usecols=["cell", "month", *INDEX_NAMES]).melt(["cell", "month"], var_name="target",
                                                                                 value_name="obs")
        o["month"] = pd.PeriodIndex(o["month"], freq="M").to_timestamp()
    t["obs"] = o
    return t


def tables() -> dict:
    """The cached tables."""
    return load_tables(_version())


def districts(t: dict) -> dict[str, str]:
    """{district: grid cell}, read from the district and cell columns of the live forecast file."""
    if t["live"] is None:
        return {}
    return dict(t["live"][["district", "cell"]].drop_duplicates().itertuples(index=False))


def live_row(t: dict, district: str, index: str, lead: int) -> pd.Series | None:
    """The live forecast row for one district, index and lead, or None."""
    if t["live"] is None:
        return None
    g = t["live"][(t["live"]["district"] == district) & (t["live"]["index"] == index) & (t["live"]["lead"] == lead)]
    return g.iloc[0] if len(g) else None


def residuals(t: dict, cell: str, index: str) -> dict[int, np.ndarray]:
    """{lead: past errors (observed - forecast) of the direct model}, all folds, for one cell and index."""
    if t["oof"] is None:
        return {}
    g = t["oof"][(t["oof"]["cell"] == cell) & (t["oof"]["target"] == index)]
    return {int(k): (v["obs"] - v["sel"]).to_numpy() for k, v in g.groupby("lead")}


def chance_dry(forecast: float, res: np.ndarray, index: str) -> float:
    """Share of the past errors that would take this forecast to the dry cut-off (below it for MSDI-3)."""
    if res is None or len(res) == 0:
        return np.nan
    v = forecast + res
    dry = v < THRESHOLD[index] if index.startswith("MSDI") else v <= THRESHOLD[index]
    return float(dry.mean())


def outlook(t: dict, district: str, index: str, level: float = LEVEL) -> pd.DataFrame | None:
    """The 12 live forecast months of one district and index, each with its range and chance of a dry month.

    The range is the forecast plus the (1 - level) / 2 and 1 - (1 - level) / 2 quantiles of the past errors of the
    same cell, index and lead, from all folds: the method of the past-forecast band, with every fold available.
    The "probability dry" column is replaced by the empirical chance (chance_dry); the file itself is not changed."""
    if t["live"] is None:
        return None
    g = t["live"][(t["live"]["district"] == district) & (t["live"]["index"] == index)].sort_values("lead").copy()
    if g.empty:
        return None
    res = residuals(t, g["cell"].iloc[0], index)
    a = 1.0 - level
    lo, hi, p, n = [], [], [], []
    for lead, f in zip(g["lead"], g["forecast"]):
        r = res.get(int(lead))
        if r is None or len(r) == 0:
            lo.append(np.nan), hi.append(np.nan), p.append(np.nan), n.append(0)
            continue
        q_lo, q_hi = np.quantile(r, [a / 2, 1 - a / 2])
        lo.append(f + q_lo), hi.append(f + q_hi), p.append(chance_dry(f, r, index)), n.append(len(r))
    g["lo"], g["hi"], g["probability dry"], g["errors"] = lo, hi, p, n
    return g.reset_index(drop=True)


def interval_row(t: dict, index: str, lead: int, forecast: str = MODEL, level: float = LEVEL) -> pd.Series | None:
    """One pooled row of interval_scores_v2.csv, or None."""
    s = t["intervals"]
    if s is None:
        return None
    g = s[(s["target"] == index) & (s["lead"] == lead) & (s["forecast"] == forecast) & np.isclose(s["level"], level)]
    return g.iloc[0] if len(g) else None


def interval_table(t: dict, index: str, level: float) -> pd.DataFrame | None:
    """Model against climatology across leads 1 to 12 at one level, from interval_scores_v2.csv."""
    s = t["intervals"]
    if s is None:
        return None
    s = s[(s["target"] == index) & np.isclose(s["level"], level)]
    m = s[s["forecast"] == MODEL].set_index("lead")
    c = s[s["forecast"] == CLIM].set_index("lead")
    df = pd.DataFrame({"lead": m.index.to_numpy(),
                       "PICP model": m["PICP"], "PICP climatology": c["PICP"].reindex(m.index),
                       "MPIW model": m["MPIW"], "MPIW climatology": c["MPIW"].reindex(m.index),
                       "Winkler model": m["Winkler"], "Winkler climatology": c["Winkler"].reindex(m.index),
                       "interval skill": m["interval_skill"]})
    return df.reset_index(drop=True).sort_values("lead").reset_index(drop=True)


def tile_status(t: dict, index: str) -> pd.DataFrame | None:
    """Interval skill and coverage of the 90% range at leads 1 to 12, with a tile status (TILE_RULE).

    green: interval skill GREEN_FROM or more. amber: AMBER_FROM up to below GREEN_FROM. red: below AMBER_FROM.
    na: no saved score for that lead."""
    df = interval_table(t, index, LEVEL)
    if df is None:
        return None
    s = pd.DataFrame({"lead": range(1, 13)}).merge(df[["lead", "interval skill", "PICP model"]], on="lead", how="left")
    s.columns = ["lead", "skill", "picp"]
    s["status"] = np.where(s["skill"].isna(), "na", np.where(s["skill"] < AMBER_FROM, "red",
                           np.where(s["skill"] >= GREEN_FROM, "green", "amber")))
    return s


def history(t: dict, cell: str, index: str, lead: int, level: float = LEVEL) -> pd.DataFrame | None:
    """Observed index, model forecast and its cross-conformal band per test fold (the Step 1 method), by month."""
    if t["oof"] is None:
        return None
    g = t["oof"][(t["oof"]["cell"] == cell) & (t["oof"]["target"] == index) & (t["oof"]["lead"] == lead)]
    if g.empty:
        return None
    g = g.sort_values("tp")
    lo, hi = cross_conformal(g["obs"].to_numpy(), g["sel"].to_numpy(), g["fold"].to_numpy(), level)
    out = pd.DataFrame({"month": [pd.Period(ordinal=int(x), freq="M").to_timestamp() for x in g["tp"]],
                        "obs": g["obs"].to_numpy(), "forecast": g["sel"].to_numpy(), "lo": lo, "hi": hi})
    out["outside"] = (out["obs"] < out["lo"]) | (out["obs"] > out["hi"])
    return out


def dry_table(t: dict, index: str) -> pd.DataFrame | None:
    """HSS, AUC, precision and recall of the direct model by lead, from scores_indices_direct.csv."""
    s = t["direct"]
    if s is None:
        return None
    s = s[(s["target"] == index) & (s["model"] == "direct")].sort_values("lead")
    cols = ["lead", "dry months", "HSS", "HSS low", "HSS high", "AUC", "AUC low", "AUC high",
            "precision", "precision low", "precision high", "recall", "recall low", "recall high"]
    return s[cols].reset_index(drop=True) if len(s) else None


def point_row(t: dict, index: str, lead: int) -> pd.DataFrame | None:
    """RMSE, MAE, bias, R2 and the two skills of the direct model for one index and lead."""
    s = t["direct"]
    if s is None:
        return None
    s = s[(s["target"] == index) & (s["model"] == "direct") & (s["lead"] == lead)]
    if s.empty:
        return None
    r = s.iloc[0]
    names = ["RMSE", "MAE", "bias", "R2", "skill vs climatology", "skill vs persistence"]
    return pd.DataFrame({"measure": names, "value": [r[n] for n in names],
                         "95% range low": [r[f"{n} low"] for n in names], "95% range high": [r[f"{n} high"] for n in names]})


# ============================================================================= helpers

def _month(ts) -> str:
    """'Nov 2026'."""
    return pd.Timestamp(ts).strftime("%b %Y")


def _months(n: int) -> str:
    """'1 month', '3 months'."""
    return f"{n} month{'s' if n != 1 else ''}"


def _num(v: float, nd: int = 2, sign: bool = False) -> str:
    """A number to nd decimals, with a tiny negative such as -0.0002 shown as 0.00 rather than -0.00."""
    if pd.isna(v):
        return NA
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "").replace("+", "+" if sign else "") if float(s) == 0 else s


def _dry_rule(index: str) -> str:
    """'at or below -1' or 'below -1.3 (paper Table 4)'."""
    return f"below {THRESHOLD[index]:g} (paper Table 4)" if index.startswith("MSDI") else f"at or below {THRESHOLD[index]:g}"


def missing(name: str) -> None:
    """A short notice that one file is missing; the page carries on."""
    st.info(f"{NA}: forecast_v2_outputs/{name} was not found.")


def reliable_leads(status: pd.DataFrame | None) -> int:
    """How many leads, counting from 1, are green in a row (0 if none or not available)."""
    return P1.reliable_leads(status)


def skill_sentence(t: dict, index: str, lead: int) -> str:
    """One plain sentence on the 90% interval skill against climatology, from interval_scores_v2.csv."""
    r = interval_row(t, index, lead)
    if r is None:
        return f"Interval skill against climatology at {_months(lead)} ahead: {NA}."
    s = float(r["interval_skill"])
    verdict = ("sharper than the climatology range" if s > 0 else "no better than the climatology range")
    return (f"In the test on past data, the 90% range of {INDEX_NAMES[index]} at {_months(lead)} ahead had an interval skill of "
            f"{_num(s)} against climatology ({verdict}); it held the observed value in {r['PICP']:.1%} of months.")


def _run_text(v: pd.Series, thr: float) -> str:
    """How far, from lead 1, the interval skill stays at thr or more, and whether it comes back later."""
    n = 0
    for lead in range(1, 13):
        if pd.isna(v.get(lead)) or v[lead] < thr:
            break
        n += 1
    if n == 12:
        return f"{thr:.2f} or more at all 12 leads"
    first = n + 1
    text = (f"below {thr:.2f} already at lead 1 ({_num(v[1])})" if n == 0 else
            f"{thr:.2f} or more {'at lead 1 only' if n == 1 else f'from lead 1 to lead {n}'}, first below {thr:.2f} "
            f"at lead {first} ({_num(v[first])})")
    back = [int(k) for k in v.index if k > first and v[k] >= thr]
    if back:
        return text + f", {thr:.2f} or more again at lead{'s' if len(back) > 1 else ''} {', '.join(map(str, back))}"
    return text + (f", and below {thr:.2f} up to lead 12" if first < 12 else "")


def skill_run_sentence(t: dict, index: str) -> str:
    """How far ahead the 90% interval skill stays at 0.25 or more and at 0.10 or more, from interval_scores_v2.csv."""
    s = tile_status(t, index)
    name = INDEX_NAMES[index]
    if s is None or s["skill"].isna().all():
        return f"{name}: interval skill by lead {NA}."
    v = s.set_index("lead")["skill"]
    return (f"{name}: interval skill (90% range) is {_run_text(v, GREEN_FROM)}; it is {_run_text(v, AMBER_FROM)}.")


def summary_sentence(o: pd.DataFrame, district: str, index: str, n: int) -> str:
    """One plain sentence of the outlook, from the forecast months and the range sharper than climatology (n leads)."""
    name = f"Outlook for {district} ({INDEX_NAMES[index]})"
    if o is None or o.empty:
        return f"{name}: forecast {NA}."
    if n == 0:
        return f"{name}: the {SHARPER} is none at any lead; use the normal for the time of year."
    near = o[o["lead"] <= n]
    if near["probability dry"].isna().all():
        return f"{name}: chance of a dry month {NA}."
    top = near.loc[near["probability dry"].idxmax()]
    p = float(top["probability dry"])
    when = _month(pd.Period(top["month"], freq="M").to_timestamp())
    if p >= 0.5:
        text = f"dry conditions likely by {when} ({P1._pct(p)} chance)"
    elif p >= 0.2:
        text = f"some chance of a dry month in the next {_months(n)} (highest {P1._pct(p)}, {when})"
    else:
        text = f"dry conditions unlikely in the next {_months(n)}"
    return (f"{name}: {text}" + (f" (the {SHARPER}); after that the range is not clearly sharper than climatology."
                                 if n < 12 else f" (the {SHARPER} covers all 12 months)."))


def limits_note(district: str, cell: str, index: str, reliable: int) -> str:
    """The always-visible note on the forecast's limits: useful range, the 2006 change, shared cells, not a warning."""
    idx = INDEX_NAMES[index]
    rng = (f"for {idx} the {SHARPER} is {_months(reliable)} (interval skill {GREEN_FROM:.2f} or more, the green tiles "
           "below); beyond that, treat the forecast with care" if reliable else
           f"for {idx} the range reaches an interval skill of {GREEN_FROM:.2f} at no lead; use the normal for the month")
    shared = (f" {district} has no NASA grid cell of its own, so it shows {cell}'s forecast." if district != cell else "")
    return (f"**Limits.** Useful range: {rng}. NASA's rainfall data change in January 2006, which can make forecasts "
            "further ahead look better than they are; the interval skill on the tiles is pooled over all test years and "
            f"is not adjusted for this change.{shared} "
            "A statistical guide, not an official warning: check the Department of Meteorology before acting.")


def _style_skill(df: pd.DataFrame):
    """Table styling: interval skill at 0 or below (after rounding to 3 decimals) in amber; tiny negatives shown as 0.000."""
    fmt = {c: "{:.3f}" for c in df.columns if c != "lead"} | {c: "{:.1%}" for c in df.columns if c.startswith("PICP")}
    fmt["interval skill"] = lambda v: _num(v, 3)
    return (df.style.format(fmt)
            .map(lambda v: f"background-color:{AMBER};color:{ui.INK}" if pd.notna(v) and round(v, 3) <= 0 else "",
                 subset=["interval skill"]))


def _tiles(s: pd.DataFrame, o: pd.DataFrame | None, lead: int) -> str:
    """HTML of the 12 range-sharper-than-climatology tiles, coloured by TILE_RULE (styles from forecast_v2_page.CSS)."""
    months = dict(zip(o["lead"], o["month"])) if o is not None else {}
    out = []
    for _, r in s.iterrows():
        m = months.get(r["lead"])
        when = _month(pd.Period(m, freq="M").to_timestamp()) if m else f"lead {int(r['lead'])}"
        if r["status"] == "na":                    # no saved score: a plain tile, not a fourth status colour
            out.append(f"<div class='fc-tile' style='background:{ui.CARD};color:{ui.MUTED}'><div class='m'>{when}</div>"
                       f"<div class='l'>{_months(int(r['lead']))} ahead</div><div class='l'>{NA}</div></div>")
            continue
        bg = TILE_COLOURS[r["status"]]
        tip = f"Interval skill {_num(r['skill'])}; the 90% range held the observed value in {r['picp']:.1%} of test months"
        out.append(f"<div class='fc-tile{' sel' if r['lead'] == lead else ''}' style='background:{bg};"
                   f"color:{ui.text_colour_on(bg)}' title='{tip}'><div class='m'>{when}</div>"
                   f"<div class='l'>{_months(int(r['lead']))} ahead</div><div class='v'>{_num(r['skill'])}</div></div>")
    return "<div class='fc-tiles'>" + "".join(out) + "</div>"


# ============================================================================= charts

def site_colours(fig):
    """The same figure with the colours that forecast_v2_page sets itself (greys, season blue and orange, gauge
    background, tile colours) swapped for the site palette. Only colour strings change; every number stays."""
    import json
    text = fig.to_json()
    for old, new in OLD_TO_SITE.items():
        text = text.replace(f'"{old}"', f'"{new}"').replace(f'"{old.lower()}"', f'"{new}"')
    return go.Figure(json.loads(text))


def outlook_chart(o: pd.DataFrame, obs: pd.DataFrame | None, index: str, district: str, reliable: int):
    """Last 24 observed months, the next 12 forecast months with their 90% range, the dry zone and the range sharper than climatology."""
    colour = INDEX_COLOURS[index.rstrip("13")]
    rgb = f"{int(colour[1:3], 16)},{int(colour[3:5], 16)},{int(colour[5:7], 16)}"
    cut = THRESHOLD[index]
    x_f = pd.PeriodIndex(o["month"], freq="M").to_timestamp()
    ys = [o["lo"].min(), o["hi"].max(), cut] + ([obs["obs"].min(), obs["obs"].max()] if obs is not None and len(obs) else [])
    ys = [y for y in ys if pd.notna(y)]
    y0, y1 = min(ys) - 0.3, max(ys) + 0.3
    x_start = obs["month"].min() if obs is not None and len(obs) else x_f.min()
    fig = go.Figure()
    fig.add_hrect(y0=y0, y1=cut, fillcolor=ui.DRY_SHADE, line_width=0, layer="below")
    if reliable < 12:                                # lighter, hatched band beyond the range sharper than climatology
        xa, xb = x_f[reliable] - pd.Timedelta(days=15), x_f.max() + pd.Timedelta(days=15)
        fig.add_trace(go.Scatter(x=[xa, xb, xb, xa, xa], y=[y0, y0, y1, y1, y0], fill="toself", mode="none",
                                 fillcolor=ui.hex_rgba(ui.MUTED, 0.10),
                                 fillpattern=dict(shape="/", fgcolor=ui.hex_rgba(ui.MUTED, 0.35), size=10, solidity=0.15),
                                 name="not sharper than climatology", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=list(x_f) + list(x_f[::-1]), y=list(o["hi"]) + list(o["lo"][::-1]), fill="toself",
                             fillcolor=f"rgba({rgb},0.18)", line=dict(width=0), name=f"{LEVEL:.0%} range", hoverinfo="skip"))
    if obs is not None and len(obs):
        fig.add_trace(go.Scatter(x=obs["month"], y=obs["obs"], name="observed", mode="lines+markers",
                                 line=dict(color=ui.INK, width=1.8), marker=dict(size=4),
                                 hovertemplate="%{x|%b %Y}: observed %{y:.2f}<extra></extra>"))
        x_line, y_line = [obs["month"].iloc[-1]] + list(x_f), [obs["obs"].iloc[-1]] + list(o["forecast"])
    else:
        x_line, y_line = list(x_f), list(o["forecast"])
    pad = [[np.nan] * 3] * (len(x_line) - len(o))
    custom = pad + [[lo, hi, p * 100] for lo, hi, p in zip(o["lo"], o["hi"], o["probability dry"])]
    fig.add_trace(go.Scatter(x=x_line, y=y_line, name="forecast", mode="lines+markers",
                             line=dict(color=colour, width=2.4), marker=dict(size=6), customdata=custom,
                             hovertemplate="%{x|%b %Y}: forecast %{y:.2f}, 90% range %{customdata[0]:.2f} to "
                                           "%{customdata[1]:.2f}, %{customdata[2]:.0f}% chance dry<extra></extra>"))
    fig.add_hline(y=cut, line_dash="dash", line_color=ui.DRY_LINE)
    fig.add_annotation(x=x_start, y=cut, text=f"dry line ({cut:g})", showarrow=False, xanchor="left", yanchor="top",
                       font=dict(size=ui.SIZE_S, color=ui.DRY_LINE), bgcolor="rgba(255,255,255,.7)")
    origin = pd.Period(o["forecast origin"].iloc[0], freq="M").to_timestamp()
    today = pd.Timestamp.today().normalize()
    for x, text, dash, side in ((origin, f"last data ({_month(origin)})", "solid", "right"), (today, "today", "dot", "left")):
        if x_start <= x <= x_f.max() + pd.Timedelta(days=31):
            fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line=dict(color=ui.MUTED, width=1, dash=dash))
            fig.add_annotation(x=x, y=1, yref="paper", text=text, showarrow=False, xanchor=side, yanchor="top",
                               xshift=-3 if side == "right" else 3, font=dict(size=ui.SIZE_S, color=ui.MUTED),
                               bgcolor="rgba(255,255,255,.8)")
    fig.update_layout(title=f"{INDEX_NAMES[index]}, {district}: last 24 months and the next 12", hovermode="closest")
    fig.update_yaxes(range=[y0, y1])
    fig = ui.style_fig(fig, 470, x_title="Month", y_title=f"{INDEX_NAMES[index]} (index value)")
    fig.update_layout(margin=dict(t=112), title=dict(y=0.985, yanchor="top"),
                      legend=dict(orientation="h", x=0, xanchor="left", y=1.03, yanchor="bottom",
                                  entrywidth=0, entrywidthmode="pixels"))      # 0: each entry as wide as its text
    return fig


def interval_skill_chart(t: dict, index: str, lead: int, level: float):
    """Interval skill against climatology by lead for the model and persistence (0 = climatology)."""
    s = t["intervals"]
    s = s[(s["target"] == index) & np.isclose(s["level"], level)]
    colour = INDEX_COLOURS[index.rstrip("13")]
    fig = go.Figure()
    m = s[s["forecast"] == MODEL].sort_values("lead")
    p = s[s["forecast"] == PERS].sort_values("lead")
    fig.add_trace(go.Scatter(x=m["lead"], y=m["interval_skill"], mode="lines+markers", name="model (direct)",
                             line=dict(color=colour, width=2.4), hovertemplate="lead %{x}: interval skill %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=p["lead"], y=p["interval_skill"], mode="lines", name="persistence",
                             line=dict(color=BENCH, width=1.6, dash="dot"), hovertemplate="lead %{x}: %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[1, 12], y=[0, 0], mode="lines", name="climatology (0)",
                             line=dict(color=BENCH, width=1.6, dash="dash"), hoverinfo="skip"))
    fig.add_vline(x=lead, line_color=ui.MUTED, line_width=1, line_dash="dot")
    fig.update_layout(title=f"{INDEX_NAMES[index]}: interval skill by lead ({level:.0%} range)")
    fig.update_xaxes(tickvals=list(range(1, 13)))
    return ui.style_fig(fig, 340, x_title="months ahead (lead)", y_title="interval skill (0 = climatology)")


def history_chart(h: pd.DataFrame, index: str, district: str, lead: int):
    """Observed index, the model forecast and its 90% band, with markers where the observed value fell outside."""
    colour = INDEX_COLOURS[index.rstrip("13")]
    rgb = f"{int(colour[1:3], 16)},{int(colour[3:5], 16)},{int(colour[5:7], 16)}"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(h["month"]) + list(h["month"][::-1]), y=list(h["hi"]) + list(h["lo"][::-1]),
                             fill="toself", fillcolor=f"rgba({rgb},0.18)", line=dict(width=0), name="90% range",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=h["month"], y=h["forecast"], mode="lines", name="forecast", line=dict(color=colour, width=1.4),
                             hovertemplate="%{x|%b %Y}: forecast %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=h["month"], y=h["obs"], mode="lines", name="observed", line=dict(color=ui.INK, width=1.2),
                             hovertemplate="%{x|%b %Y}: observed %{y:.2f}<extra></extra>"))
    o = h[h["outside"]]
    fig.add_trace(go.Scatter(x=o["month"], y=o["obs"], mode="markers", name="outside the range",
                             marker=dict(color=OUTSIDE, size=6, symbol="x"),
                             hovertemplate="%{x|%b %Y}: observed %{y:.2f}, outside<extra></extra>"))
    fig.add_hline(y=THRESHOLD[index], line_dash="dash", line_color=ui.DRY_LINE)
    fig.update_layout(title=f"{INDEX_NAMES[index]}, {district}: past forecasts {_months(lead)} ahead with the 90% range",
                      hovermode="closest")
    return ui.style_fig(fig, 430, x_title="Month", y_title=f"{INDEX_NAMES[index]} (index value)")


# ============================================================================= page sections

def _section_headline(t: dict, o: pd.DataFrame | None, district: str, cell: str, index: str, lead: int, reliable: int):
    """Headline numbers of the chosen lead, with the chance of a dry month and its gauge beside them."""
    row = None if o is None else o[o["lead"] == lead]
    if row is None or row.empty:
        missing(LIVE_FILE)
        return
    row = row.iloc[0]
    month = pd.Period(row["month"], freq="M").to_timestamp()
    origin = pd.Period(row["forecast origin"], freq="M").to_timestamp()
    left, right = st.columns([2.2, 1])
    with left:
        k1, k2, k3 = st.columns(3)
        k1.metric(f"{INDEX_NAMES[index]} forecast for {_month(month)}", _num(row["forecast"], sign=True), help="index value")
        k2.metric("90% range", f"{_num(row['lo'], sign=True)} to {_num(row['hi'], sign=True)}",
                  help="forecast plus the 5% and 95% quantiles of past forecast errors of this cell, index and lead")
        k3.metric("Expected class", row["class"])
        k4, k5 = st.columns(2)
        k4.metric("Chance of a dry month", P1._pct(row["probability dry"]),
                  help=f"share of past forecast errors of this cell, index and lead that would bring the forecast "
                       f"{_dry_rule(index)}")
        k5.metric(SHARPER.capitalize(), _months(reliable) if reliable else "none",
                  help=f"Leads in a row, from 1 month ahead, that are green in the tiles below (interval skill "
                       f"{GREEN_FROM:.2f} or more).")
    with right:
        st.markdown(f"**Chance of a dry month in {_month(month)}**")
        if pd.isna(row["probability dry"]):
            missing(FILES["oof"])
        else:
            st.plotly_chart(site_colours(P1.gauge(float(row["probability dry"]))), use_container_width=True, key="fv2i_gauge",
                            config={"displayModeBar": False})
    st.caption(f"90% range from the quantiles of past forecast errors of this cell, index and lead ({int(row['errors'])} "
               f"held-out months, all folds of {FILES['oof']}). Chance of a dry month: the share of those same past errors "
               f"that would bring the forecast {_dry_rule(index)}. Direct forecast from {_month(origin)} data ({LIVE_FILE}). "
               f"Data: NASA POWER monthly (MERRA-2) to {_month(origin)}."
               + (f" {district} has no grid cell of its own and uses {cell}'s." if district != cell else ""))


def _section_outlook_chart(t: dict, o: pd.DataFrame | None, district: str, cell: str, index: str, reliable: int):
    """The live 12-month outlook chart: last 24 observed months and the next 12 with their 90% range."""
    st.subheader("The next 12 months")
    if o is None or o["lo"].isna().all():
        missing(LIVE_FILE if o is None else FILES["oof"])
        return
    obs = None
    if t["obs"] is not None:
        obs = t["obs"][(t["obs"]["cell"] == cell) & (t["obs"]["target"] == index)].sort_values("month").tail(24)
    elif not OBS_FILE.exists():
        st.info(f"{NA}: {OBS_FILE.as_posix()} was not found, so only the forecast months are drawn.")
    ui.show_chart(outlook_chart(o, obs, index, district, reliable), key="fv2i_outlook",
                  caption="Black is what happened, the coloured line is the forecast with its 90% range (built from the "
                          "quantiles of past forecast errors of this cell, index and lead, as in the past-forecast chart "
                          "below). Below the dashed line (shaded background) is dry. Hatched months are beyond the "
                          f"{SHARPER}: treat them with care.")


def _section_tiles(s: pd.DataFrame | None, o: pd.DataFrame | None, lead: int):
    """The 12 range-sharper-than-climatology tiles with the colour rule written underneath."""
    st.subheader("How far ahead is the range sharper than climatology?")
    if s is None:
        missing(FILES["intervals"])
        return
    key = "".join(f"<span><span class='sw' style='background:{TILE_COLOURS[k]}'></span>{w}</span>"
                  for k, w in TILE_WORDS.items())
    st.markdown(f"<div class='fc-key'>{key}</div>" + _tiles(s, o, lead), unsafe_allow_html=True)
    st.caption(TILE_RULE)


def _section_map(t: dict, dmap: dict[str, str], index: str, lead: int):
    """The all-districts map of the forecast for the chosen lead."""
    st.subheader("All districts")
    m = None if t["live"] is None else t["live"][(t["live"]["index"] == index) & (t["live"]["lead"] == lead)]
    if m is None or m.empty:
        missing(LIVE_FILE)
        return
    d = {"map": m, "index": index, "lead": lead, "shared": {k: v for k, v in dmap.items() if k != v}}
    ui.show_map(P1.map_figure(d), key="fv2i_map",
                caption="Brown is drier than normal, blue wetter. Dots mark the districts that share a NASA grid cell with "
                        "a neighbour, so their forecast is the neighbour's. Hover for details.")


def _section_calibration_seasons(t: dict, index: str, lead: int):
    """Calibration of the saved dry-month chances (reliability.csv) and the point skill in Maha and Yala."""
    st.subheader("Did the chances come true?")
    if t["rel"] is None:
        missing(FILES["rel"])
    else:
        fig, used = P1.calibration_chart(t, index, lead)
        fig = site_colours(fig)
        notes = P1.calibration_notes(t, index)
        ui.show_chart(fig, key="fv2i_cal",
                      caption=("Chances saved in the held-out test of the direct model (reliability.csv). Points on the "
                               "dashed line mean the stated chance came true that often; below it, the chance was too "
                               "high. " + (f"Saved only for leads 1, 3, 6 and 12, so lead {used} is shown. " if used != lead else "")
                               + ("Chances were " + "; ".join(f"{v} at {_months(k)} ahead" for k, v in sorted(notes.items()))
                                  + ". " if notes else "")
                               + "These saved chances were made in the test itself; the live chance at the top of the page "
                                 "is computed from the past errors instead."))
    st.subheader("Skill in Maha and Yala")
    if t["season"] is None or t["season"][t["season"]["target"] == index].empty:
        missing(FILES["season"])
    else:
        ui.show_chart(site_colours(P1.season_chart(t, index)), key="fv2i_season",
                      caption="Point skill against climatology of the direct model in each growing season "
                              "(seasonal_scores.csv), with 95% ranges. Compare the two bars at each lead: the taller one is "
                              "the season this forecast handles better. April is in neither season.")


def _section_supporting(t: dict, index: str, lead: int):
    """One collapsed expander: point skill by lead, the point-measures table and the model comparison."""
    with st.expander(SUPPORT_TITLE, expanded=False):
        st.markdown(POINT_NOTE)
        if t["direct"] is None:
            missing(FILES["direct"])
            return
        ui.show_chart(site_colours(P1.skill_chart(t, index, lead)), key="fv2i_point_skill",
                      caption="Point skill against climatology of the direct model by lead, with its 95% range "
                              "(scores_indices_direct.csv). Persistence is read from scores_indices_two_stage.csv, where it "
                              "is saved; it is the same for every method.")
        pr = point_row(t, index, lead)
        if pr is None:
            missing(FILES["direct"])
        else:
            st.dataframe(pr.style.format({c: "{:.3f}" for c in pr.columns if c != "measure"}), width="stretch",
                         hide_index=True)
            st.caption(f"{INDEX_NAMES[index]}, {_months(lead)} ahead, direct model, from scores_indices_direct.csv.")
        df, take = P1.model_table(t, lead)
        st.markdown("**Model comparison.** " + take)
        if not df.empty:
            st.dataframe(df, width="stretch", hide_index=True)
            st.caption(f"Error is the held-out RMSE at {_months(lead)} ahead (index units; smaller is better), from "
                       "scores_indices_direct.csv. 'Chosen most often' is how often a model won the fair selection across "
                       "all folds, cells and leads (model_selection_by_fold.csv, drought-index targets only).")


# ============================================================================= page

def page_forecast_v2():
    """The Forecast page: the direct forecast as a range, with its outlook, map and interval evaluation."""
    st.markdown(P1.CSS, unsafe_allow_html=True)
    t = tables()
    dmap = districts(t)
    head = st.container()
    if not dmap:
        with head:
            ui.page_header("Drought forecast")
        missing(LIVE_FILE)
        return

    # ---- controls (drawn first so the header can use them)
    names = sorted(dmap)
    side = ui.selection()["district"]
    if "fv2i_district" not in st.session_state:
        st.session_state["fv2i_district"] = side if side in names else "Anuradhapura"
    c1, c2, c3 = st.columns([1, 1.5, 1.3])
    district = c1.selectbox("District", names, key="fv2i_district")
    more = st.toggle("More indices (SPI-1, SSI-1)", key="fv2i_more")
    offered = INDEX_NAMES if more else MAIN_INDICES
    index = c2.segmented_control("Index", list(offered), default="SPI3", key="fv2i_index", format_func=offered.get) or "SPI3"
    if index not in offered:
        index = "SPI3"
    lead = c3.slider("Lead (months ahead)", 1, 12, 1, key="fv2i_lead")
    cell = dmap[district]
    o = outlook(t, district, index)
    status = tile_status(t, index)
    reliable = reliable_leads(status)

    # ---- 1) outlook sentence and limits note, at the top
    with head:
        span = P1.forecast_span(o) if o is not None else f"Forecast {NA}"
        ui.page_header("Drought forecast", f"{span}. The direct forecast as a range, judged by how often the range holds "
                                           f"what happened and how narrow it is. {INDEX_NAMES[index]} measures "
                                           f"{INDEX_WORDS[index]}.")
        if o is not None:
            st.markdown(f"### {summary_sentence(o, district, index, reliable)}")
        st.info(limits_note(district, cell, index, reliable))

    # ---- 2) headline with the dry-month gauge
    _section_headline(t, o, district, cell, index, lead, reliable)
    st.markdown(skill_sentence(t, index, lead))

    # ---- 3) the 12-month outlook and the range-sharper-than-climatology tiles
    _section_outlook_chart(t, o, district, cell, index, reliable)
    _section_tiles(status, o, lead)

    # ---- 4) all districts
    _section_map(t, dmap, index, lead)

    # ---- interval reliability and sharpness
    st.subheader("How reliable and how sharp is the range?")
    level = st.segmented_control("Range level", [0.80, 0.90, 0.95], default=0.90, key="fv2i_level",
                                 format_func=lambda v: f"{v:.0%}") or 0.90
    df = interval_table(t, index, level)
    if df is None or df.empty:
        missing(FILES["intervals"])
    else:
        st.dataframe(_style_skill(df), width="stretch", hide_index=True)
        st.caption("PICP: share of months whose observed value fell inside the range (aim: the chosen level). MPIW: mean "
                   "width of the range (index units; narrower is better). Winkler: width plus a penalty for each miss "
                   "(lower is better). Interval skill: 1 - Winkler / Winkler of climatology; amber cells are 0 or below. "
                   "Pooled over the 19 grid cells.")
        ui.show_chart(interval_skill_chart(t, index, lead, level), key="fv2i_skill",
                      caption="Above the dashed line the model's range beats the climatology range.")

    # ---- past forecasts
    st.subheader("Past forecasts and their 90% range")
    h = history(t, cell, index, lead)
    if h is None:
        missing(FILES["oof"])
    else:
        ui.show_chart(history_chart(h, index, district, lead), key="fv2i_hist",
                      caption=f"Held-out forecasts for grid cell {cell}, {_months(lead)} ahead. Each test block's range uses only "
                              f"the errors of the other blocks. Crosses: observed outside the range "
                              f"({int(h['outside'].sum())} of {len(h)} months). The dashed line is the dry cut-off.")

    # ---- dry-month detection
    st.subheader("Does it catch dry months?")
    dt = dry_table(t, index)
    if dt is None:
        missing(FILES["direct"])
    else:
        st.dataframe(dt.style.format({c: "{:.3f}" for c in dt.columns if c not in ("lead", "dry months")}
                                     | {"dry months": "{:.0f}"}), width="stretch", hide_index=True)
        st.caption(f"Direct model, all 19 grid cells. A dry month is {INDEX_NAMES[index]} {_dry_rule(index)} "
                   "(-1 for SPI and SSI; -1.3 for MSDI-3 from the paper's Table 4). HSS: Heidke skill score (0 = no better "
                   "than chance). AUC: 0.5 = no better than chance. Low and high are the saved 95% ranges.")

    # ---- 5) calibration and the growing seasons
    _section_calibration_seasons(t, index, lead)

    # ---- 6) supporting evidence, collapsed
    _section_supporting(t, index, lead)

    # ---- how to read this
    with st.expander("How to read this", icon=":material/help:"):
        runs = [skill_run_sentence(t, k) for k in MAIN_INDICES]
        st.markdown("\n".join(f"- {p}" for p in HOW_TO_READ[:3] + runs + HOW_TO_READ[3:]))
