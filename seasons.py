"""
seasons.py
==========
The two paddy seasons of Sri Lanka.

    Maha  October to March  (months 10, 11, 12, 1, 2, 3), named by the year it starts:
          October 2005 to March 2006 is "Maha 2005/06".
    Yala  April to September (months 4 to 9), named by its calendar year: "Yala 2006".

A rolled index (3 or 6 months) is given the season of the month its window ends in.
"""
from __future__ import annotations

import pandas as pd

MAHA_MONTHS = (10, 11, 12, 1, 2, 3)
YALA_MONTHS = (4, 5, 6, 7, 8, 9)
SEASONS = ("Maha", "Yala")


def season_of(month: int) -> str:
    """'Maha' for October to March, 'Yala' for April to September."""
    if month not in range(1, 13):
        raise ValueError(f"month must be 1 to 12, got {month}")
    return "Maha" if month in MAHA_MONTHS else "Yala"


def season_year(year: int, month: int) -> int:
    """The year a season is named by: Maha by its starting year (January to March belong to the Maha that
    began the October before), Yala by its own year."""
    return year - 1 if month in (1, 2, 3) else year


def season_label(year: int, month: int) -> str:
    """'Maha 2005/06' or 'Yala 2006'."""
    s, y = season_of(month), season_year(year, month)
    return f"Maha {y}/{(y + 1) % 100:02d}" if s == "Maha" else f"Yala {y}"


def add_seasons(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of a table with Year and Month, plus season, season_year and season_label columns."""
    out = df.copy()
    out["season"] = out["Month"].map(season_of)
    out["season_year"] = [season_year(y, m) for y, m in zip(out["Year"], out["Month"])]
    out["season_label"] = [season_label(y, m) for y, m in zip(out["Year"], out["Month"])]
    return out
