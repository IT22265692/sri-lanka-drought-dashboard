"""
forecast_v2_intervals.py
========================
Interval evaluation of the forecast_v2 out-of-fold forecasts.

    py -3.12 forecast_v2_intervals.py

Reads forecast_v2_outputs/oof_indices.csv.gz (read only) and writes two NEW files:

    forecast_v2_outputs/interval_scores_v2.csv          pooled over the 19 grid cells
    forecast_v2_outputs/interval_scores_v2_by_cell.csv  one row per cell

Method (cross-conformal): for each cell, target, lead and forecast (model, climatology,
persistence), the interval for test fold k is the forecast plus the lower and upper
quantiles of the residuals (obs - forecast) of the OTHER folds of the same cell, target
and lead. The fold under test never shapes its own interval. Scores: coverage (PICP),
mean width (MPIW), width over the target's observed range (NMPIW), Winkler interval
score, CWC and interval skill against climatology.

It refuses to overwrite an existing output file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("forecast_v2_outputs")
SRC = OUT / "oof_indices.csv.gz"
POOLED = OUT / "interval_scores_v2.csv"
BY_CELL = OUT / "interval_scores_v2_by_cell.csv"
FORECASTS = {"sel": "model (direct)", "clim": "climatology", "pers": "persistence"}
LEVELS = (0.80, 0.90, 0.95)
CWC_ETA = 50.0


def load() -> pd.DataFrame:
    """Read the out-of-fold table and drop rows with a missing obs, sel, clim or pers."""
    d = pd.read_csv(SRC, usecols=["cell", "target", "lead", "fold", "t", "obs", "sel", "clim", "pers"])
    return d.dropna(subset=["obs", "sel", "clim", "pers"]).reset_index(drop=True)


def cross_conformal(obs: np.ndarray, fc: np.ndarray, fold: np.ndarray, level: float):
    """Interval ends for every row, using quantiles of the residuals of the other folds only."""
    res = obs - fc
    a = 1.0 - level
    lo = np.empty_like(fc)
    hi = np.empty_like(fc)
    for k in np.unique(fold):
        test = fold == k
        q_lo, q_hi = np.quantile(res[~test], [a / 2, 1 - a / 2])
        lo[test] = fc[test] + q_lo
        hi[test] = fc[test] + q_hi
    return lo, hi


def row_scores(obs, lo, hi, level):
    """Hit (inside the range), width and Winkler score for each row."""
    a = 1.0 - level
    hit = (lo <= obs) & (obs <= hi)
    width = hi - lo
    wink = width + (2 / a) * np.maximum(lo - obs, 0) + (2 / a) * np.maximum(obs - hi, 0)
    return hit, width, wink


def all_rows(d: pd.DataFrame) -> pd.DataFrame:
    """Hits, widths and Winkler scores for every row, forecast and level."""
    parts = []
    for (cell, target, lead), g in d.groupby(["cell", "target", "lead"], sort=True):
        obs, fold = g["obs"].to_numpy(), g["fold"].to_numpy()
        for col, name in FORECASTS.items():
            fc = g[col].to_numpy()
            for level in LEVELS:
                lo, hi = cross_conformal(obs, fc, fold, level)
                hit, width, wink = row_scores(obs, lo, hi, level)
                parts.append(pd.DataFrame({"cell": cell, "target": target, "lead": lead, "forecast": name,
                                           "level": level, "hit": hit, "width": width, "winkler": wink}))
    return pd.concat(parts, ignore_index=True)


def summarise(rows: pd.DataFrame, keys: list[str], obs_range: pd.Series) -> pd.DataFrame:
    """Pool rows over the given keys into PICP, MPIW, NMPIW, Winkler, CWC and interval skill."""
    s = rows.groupby(keys, sort=True).agg(n=("hit", "size"), PICP=("hit", "mean"),
                                         MPIW=("width", "mean"), Winkler=("winkler", "mean")).reset_index()
    s["NMPIW"] = s["MPIW"] / s["target"].map(obs_range)
    short = s["PICP"] < s["level"]
    s["CWC"] = np.where(short, s["NMPIW"] * (1 + np.exp(-CWC_ETA * (s["PICP"] - s["level"]))), s["NMPIW"])
    ref_keys = [k for k in keys if k != "forecast"]
    clim = s[s["forecast"] == "climatology"][ref_keys + ["Winkler"]].rename(columns={"Winkler": "Winkler_clim"})
    s = s.merge(clim, on=ref_keys, how="left")
    s["interval_skill"] = 1 - s["Winkler"] / s["Winkler_clim"]
    return s.drop(columns="Winkler_clim")[keys + ["n", "PICP", "MPIW", "NMPIW", "Winkler", "CWC", "interval_skill"]]


def main():
    """Compute both tables, refusing to overwrite, and print the 90% model coverage check."""
    for p in (POOLED, BY_CELL):
        if p.exists():
            raise SystemExit(f"{p} already exists; not overwriting.")
    d = load()
    obs_range = d.groupby("target")["obs"].agg(lambda x: x.max() - x.min())
    rows = all_rows(d)
    pooled = summarise(rows, ["target", "lead", "forecast", "level"], obs_range)
    by_cell = summarise(rows, ["cell", "target", "lead", "forecast", "level"], obs_range)
    pooled.to_csv(POOLED, index=False)
    by_cell.to_csv(BY_CELL, index=False)
    chk = pooled[(pooled["forecast"] == "model (direct)") & (pooled["level"] == 0.90)]
    print(chk.pivot(index="lead", columns="target", values="PICP").round(3).to_string())
    print(f"PICP range at 90% (model): {chk['PICP'].min():.4f} to {chk['PICP'].max():.4f}")


if __name__ == "__main__":
    main()
