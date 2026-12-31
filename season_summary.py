"""
season_summary.py
=================
Drought by paddy season (Maha, Yala) for every district, from the existing index tables (read only).

Source: cache/index_tables.pkl, the tables the dashboard uses (SPI and SSI at 1, 3, 6 months, MSDI at 1, 3, 6).
The cache is only read; if it is older than the data files the script stops instead of rebuilding it.

A month is dry when:
    SPI, SSI   index <= -1 (the dashboard's dry line)
    MSDI       index <= the paper's Table 4 dry cut-off (MSDI-3: -1.3, MSDI-6: -0.8), as everywhere in the app.
               MSDI is not standardised, so -1 is not a drought line for it. MSDI-1 has no cut-off in the paper,
               so its dry share and event count are left empty.
A season has a drought event when at least one of its months is dry (one run of dry months or more).
A rolled index belongs to the season of the month its window ends in.

Writes season_outputs/season_drought_summary.csv.

    py -3.12 season_summary.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import common
import index_data as D
import thresholds as TH
from seasons import SEASONS, add_seasons

OUT = Path("season_outputs")
SCALES = (1, 3, 6)
INDICES = ("SPI", "SSI", "MSDI")


def read_tables() -> dict:
    """The saved index tables, read only. Stops if the file is missing or older than the data."""
    bundle = D._load(D.TABLE_CACHE)
    if bundle is None:
        raise SystemExit(f"STOP: {D.TABLE_CACHE} not found; open the dashboard once to build it.")
    if bundle.get("sources_mtime", 0) < D.sources_mtime():
        raise SystemExit(f"STOP: {D.TABLE_CACHE} is older than the data files; it was not rebuilt here.")
    return bundle["tables"]


def dry_rule(index: str, scale: int) -> str:
    """The dry-month rule used for this index and scale, in words."""
    if index != "MSDI":
        return "index <= -1"
    cut = TH.cutoff(scale)
    return "none (the paper gives MSDI-1 no cut-off)" if cut is None else f"MSDI <= {cut[1]} (Table 4)"


def with_dry(tables: dict, index: str, scale: int) -> pd.DataFrame:
    """One index table (all districts) with seasons and a dry column (NaN where no rule exists)."""
    t = tables[(index, scale)].dropna(subset=["value"])
    if index == "MSDI":
        t = TH.apply(t, scale)
        if TH.cutoff(scale) is None:
            t = t.assign(dry=np.nan)
    else:
        t = t.assign(dry=t["value"] <= common.DRY_THRESHOLD)
    return add_seasons(t)


def season_stats(t: pd.DataFrame) -> pd.DataFrame:
    """Per district and season: % of months dry, mean value, seasons with a drought event, seasons in record."""
    rows = []
    for (d, s), g in t.groupby(["District", "season"]):
        has_rule = g["dry"].notna().all()
        dry = g["dry"].astype(float)
        per_season = g.groupby("season_year")["dry"].apply(lambda x: bool(x.astype(bool).any()))
        rows.append({"district": d, "season": s,
                     "% of months dry": round(100 * dry.mean(), 2) if has_rule else np.nan,
                     "mean value": round(float(g["value"].mean()), 4),
                     "seasons with a drought event": int(per_season.sum()) if has_rule else np.nan,
                     "seasons in record": int(g["season_year"].nunique()),
                     "months": len(g)})
    return pd.DataFrame(rows)


def build() -> pd.DataFrame:
    """The full summary table for every district, index, scale and season."""
    tables = read_tables()
    parts = []
    for i in INDICES:
        for k in SCALES:
            s = season_stats(with_dry(tables, i, k))
            s.insert(1, "index", i)
            s.insert(2, "scale", k)
            s.insert(4, "dry rule", dry_rule(i, k))
            parts.append(s)
    out = pd.concat(parts, ignore_index=True)
    out["season"] = pd.Categorical(out["season"], SEASONS, ordered=True)
    return out.sort_values(["district", "index", "scale", "season"]).reset_index(drop=True)


if __name__ == "__main__":
    out = build()
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "season_drought_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(out)} rows written to {OUT / 'season_drought_summary.csv'}")
    print(out.groupby(["index", "scale", "season"], observed=True)[["% of months dry", "seasons with a drought event"]]
          .mean().round(1).to_string())
