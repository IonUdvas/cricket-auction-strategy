"""
Load / prepare the ball-by-ball frame exactly as the Regulus app does before fitting.
(Same type coercions as regulus-web/app/analytics/data_loader.py, then name canonicalisation.)
"""
from __future__ import annotations
import pandas as pd

from cape.names import canonicalize_player_names
from cape.venues import canonicalize_venues


def prepare(df: pd.DataFrame, gender: str = "men", canonical_venues: bool = True) -> pd.DataFrame:
    """Coerce types, canonicalise player names and (by default) venue names.

    canonical_venues=True merges spellings of the same ground ("Eden Gardens" /
    "Eden Gardens, Kolkata") via cape/data/venues_men.csv; the raw value is kept in
    `ground_raw`. Use False to reproduce the paper, which was fitted on raw ground names."""
    if "match_date" in df.columns:
        df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    for col in ("is_wicket", "batter_out", "is_boundary", "is_dot", "is_legal_ball"):
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(bool)
    for col in ("runs_off_bat", "over", "ball", "innings", "noball", "wide"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    for col in ("dismissal_type", "bowler_type_grp", "phase", "competition"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
    df = canonicalize_player_names(df, gender=gender)
    if canonical_venues:
        df = canonicalize_venues(df, gender=gender)
    return df


def load_parquet(path: str, gender: str = "men", canonical_venues: bool = True) -> pd.DataFrame:
    """Read the Regulus ball-by-ball parquet (e.g. t20-men.parquet) and prepare it."""
    return prepare(pd.read_parquet(path), gender=gender, canonical_venues=canonical_venues)
