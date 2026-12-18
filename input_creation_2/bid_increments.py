"""
The auction's bid increments: how far above the standing bid the next
bid must be, by price band and edition.

Used by the replay engine for one thing: an outbid team's upper bound.
A team outbid at N declined to bid N + increment, so its valuation is
below N + increment -- not below N, which is what the engine assumed
before (review finding M10).

The table is DATA and lives in the Kaggle inputs dataset, not in this
repo, next to player_archetypes.csv:

    ipl-auction-model-inputs/auction/bid_increments.csv

Columns (one row per edition and band):

    season          int    the IPL season, e.g. 2025
    from_lakh       float  band start, inclusive
    to_lakh         float  band end, exclusive; blank = no upper end
    increment_lakh  float  the required step inside the band
    source          str    where the row comes from (optional)

The Kaggle notebook `derive_bid_increments.ipynb` (kept outside the repo)
measures the steps actually used in each edition's auction trail, so
the table can be checked against the ladders rather than taken on
trust. The steps are NOT the same every edition: 2019 and 2026 used
20 L all the way above 2 Cr, 2018 and 2024 kept 20 L up to 10 Cr, and
the press-reported 1/2/5 Cr bands hold only in 2020-2023 and 2025. So
the table is per season and comes from the ladders.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("season", "from_lakh", "to_lakh", "increment_lakh")


def validate_increment_table(table):
    """Check the shape of the table; returns it cleaned, or raises."""
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"bid increment table is missing {missing}; "
                         f"got {list(table.columns)}")

    t = table.copy()
    t["season"] = pd.to_numeric(t["season"], errors="raise").astype(int)
    for c in ("from_lakh", "to_lakh", "increment_lakh"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["to_lakh"] = t["to_lakh"].fillna(np.inf)

    if t["from_lakh"].isna().any() or t["increment_lakh"].isna().any():
        raise ValueError("bid increment table has a blank from_lakh or "
                         "increment_lakh")
    if (t["increment_lakh"] <= 0).any():
        raise ValueError("every increment must be positive")
    if (t["to_lakh"] <= t["from_lakh"]).any():
        raise ValueError("every band must have to_lakh > from_lakh")

    for season, g in t.sort_values("from_lakh").groupby("season"):
        starts = g["from_lakh"].to_numpy()
        ends = g["to_lakh"].to_numpy()
        if (starts[1:] < ends[:-1]).any():
            raise ValueError(f"season {season}: bands overlap")
        if (starts[1:] > ends[:-1]).any():
            raise ValueError(f"season {season}: bands leave a gap")
    return t.reset_index(drop=True)


def load_increment_table(path):
    return validate_increment_table(pd.read_csv(path))


def increment_for(table, season, amount_lakh):
    """The step above `amount_lakh` in `season`, or NaN if not covered."""
    if amount_lakh is None or pd.isna(amount_lakh):
        return np.nan
    rows = table[(table["season"] == int(season))
                 & (table["from_lakh"] <= amount_lakh)
                 & (table["to_lakh"] > amount_lakh)]
    return float(rows["increment_lakh"].iloc[0]) if len(rows) else np.nan


def increment_fn(table, season):
    """
    A callable amount -> increment for one season, for the replay engine,
    or None when the table has no rows for that season (the engine then
    keeps the bound at the outbid amount and says so).
    """
    if table is None:
        return None
    season_rows = table[table["season"] == int(season)]
    if season_rows.empty:
        return None
    season_rows = season_rows.sort_values("from_lakh")

    def _fn(amount_lakh):
        return increment_for(season_rows, season, amount_lakh)

    return _fn
