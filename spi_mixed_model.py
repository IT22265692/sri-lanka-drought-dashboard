"""
spi_mixed_model.py
==================
The SPI duration-severity model (events, marginals, copula, return periods) built on the zero-inflated SPI
of spi_mixed.py. The same steps as spi_copula_analysis.build_district_model, which is left unchanged; only
the SPI underneath differs (and only where a calendar month has zero-rain totals, in practice SPI-1).

    build_district_model_mixed(precip_df, district, scale)  ->  (DistrictModel, SPI table, events table)

New SPI fit cache (the old cache/copula_fits.pkl is not touched): cache/copula_fits_mixed_spi.pkl
"""
from __future__ import annotations

import pandas as pd

import common
from spi_copula_analysis import extract_drought_events, model_from_events
from spi_mixed import compute_spi_mixed

FIT_CACHE = common.CACHE_DIR / "copula_fits_mixed_spi.pkl"


def build_district_model_mixed(precip_df: pd.DataFrame, district: str, spi_scale: int):
    """Mixed SPI -> events -> duration-severity model for one district. Returns (model, SPI table, events)."""
    spi_df = compute_spi_mixed(precip_df, scale=spi_scale)
    events = extract_drought_events(spi_df, spi_col=f"SPI{spi_scale}")
    model = model_from_events(events, district, spi_scale, n_months=len(precip_df))
    return model, spi_df, events
