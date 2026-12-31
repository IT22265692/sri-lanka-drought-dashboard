"""
spi_mixed.py
============
SPI with zero-inflation: a mixed distribution for months whose rainfall total can be exactly zero.

For each calendar month, on the k-month rolled totals:
    q    = share of totals at or below 0 (the "no rain" probability)
    G    = Gamma fitted (location fixed at 0) to the strictly positive totals only
    H(x) = q + (1 - q) * G(x)          (so a zero total gets H = q)
    SPI  = Phi^-1(H), with H kept inside [1e-4, 1 - 1e-4] as in spi_copula_analysis.compute_spi.

Where a calendar month has no zero totals (q = 0) every step is the one in compute_spi, so the values are
identical. If a calendar month has fewer than 10 positive totals, its SPI is left empty (NaN) and a warning
is logged. This module is new; compute_spi and every existing result are unchanged.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger("spi_mixed")
MIN_POSITIVE = 10
CLIP = (1e-4, 1 - 1e-4)


def mixed_fit(x: np.ndarray) -> tuple[float, float, float] | None:
    """Fit the mixed distribution to one calendar month's rolled totals (no NaN).
    Returns (q, Gamma shape, Gamma scale), or None if there are fewer than MIN_POSITIVE positive totals."""
    zero = x <= 0
    pos = x[~zero]
    if len(pos) < MIN_POSITIVE:
        return None
    shape, _, scale = stats.gamma.fit(pos, floc=0)
    return float(zero.mean()), float(shape), float(scale)


def compute_spi_mixed(df: pd.DataFrame, scale: int = 1, precip_col: str = "prcp") -> pd.DataFrame:
    """SPI-<scale> with zero-inflation. df: monthly table with Year, Month and precip_col (mm).

    Returns df sorted by date with two new columns: SPI<scale> (the mixed SPI) and q<scale> (the zero share of
    that row's calendar month, NaN where no fit was possible)."""
    df = df.sort_values(["Year", "Month"]).reset_index(drop=True).copy()
    p = df[precip_col].astype(float).values
    rolled = p.copy() if scale == 1 else pd.Series(p).rolling(window=scale, min_periods=scale).sum().values
    col, qcol = f"SPI{scale}", f"q{scale}"
    df[col], df[qcol] = np.nan, np.nan
    for month in range(1, 13):
        mask = ((df["Month"] == month) & pd.notna(rolled)).to_numpy()
        x = rolled[mask].copy()
        fit = mixed_fit(x)
        if fit is None:
            log.warning("SPI-%d, calendar month %d: %d positive totals (< %d), SPI left empty",
                        scale, month, int((x > 0).sum()), MIN_POSITIVE)
            continue
        q, shape, scale_g = fit
        # Positive totals are evaluated as in compute_spi (clipped at 0.001 mm); zero totals get G = 0, so H = q
        g = np.where(x > 0, stats.gamma.cdf(np.clip(x, 0.001, None), a=shape, scale=scale_g), 0.0)
        h = q + (1 - q) * g if q > 0 else g
        df.loc[mask, col] = stats.norm.ppf(np.clip(h, *CLIP))
        df.loc[mask, qcol] = q
    return df
