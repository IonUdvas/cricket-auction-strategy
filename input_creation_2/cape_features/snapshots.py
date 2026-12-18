"""
Leak-free CAPE snapshots: one RAE / Impact fit per auction, on matches strictly
before that auction's date.

Why one fit per auction
-----------------------
The RAE expectation (scenario, era, wicket, bowler-type, venue and opposition
multipliers), the batting-side value function and the league hazard are all
FITTED quantities.  A single fit on the whole corpus prices a 2019 delivery
against multipliers estimated partly from 2024 deliveries, so a 2019-auction
feature built from it already contains the future.  `cape.fit(df, cutoff=D)`
keeps only matches before D and fits every component on them; a snapshot is
that fit plus the small tables the auction features are read from.

What a snapshot holds
---------------------
balls          one row per delivery used by the fit: ids, context, and the
               per-ball CAPE terms (rae_bat, rae_bowl, bat_imp, bowl_imp).
               Kept in memory only; it is the input to venue and player
               profiles and is too large to cache.
bat, bowl      player career and recent-window values from cape.batting_values
               / cape.bowling_values (exact paper aggregation).
bat_ground,    the same per (player, venue).
bowl_ground
venue_level    the fitted RAE venue multiplier per venue, recency-weighted over
               its 3-year buckets (log scale; > 0 = higher-scoring ground).

Per-ball Impact (used only for profiles)
----------------------------------------
    batting   bat_imp  = rae_bat  + xdar - cost * [striker was dismissed]
    bowling   bowl_imp = -rae_bowl - xdar + cost * [wicket on the ball]

Summing these over a player's balls reproduces his Impact except for one
term: a batter run out at the non-striker's end is charged in
cape.batting_values but not here (the row belongs to the striker).  That
is a rounding error for a profile and is why player TOTALS always come from
cape.batting_values / cape.bowling_values instead.

DAR is never used on its own anywhere downstream: it only enters through
Impact, next to RAE.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import cape
from cape.rae_model import RAE_VENUE_BUCKET

PHASES = ("Powerplay", "Middle Overs", "Death Overs")

# The five bowler sub-types of the RAE model, grouped the way venues act on
# them: seam movement and bounce help pace of either arm; grip and turn help
# finger spin; wrist spin is its own thing (drift and dip, less pitch-reliant).
BOWLER_GROUPS = {
    "Right-arm Pace": "pace",
    "Left-arm Pace": "pace",
    "Off-spin": "finger_spin",
    "Left-arm Spin": "finger_spin",
    "Leg-spin": "wrist_spin",
}
BOWLER_TYPES = ("Right-arm Pace", "Left-arm Pace", "Off-spin", "Left-arm Spin", "Leg-spin")
SPIN_TYPES = ("Off-spin", "Left-arm Spin", "Leg-spin")

# Spellings and renames of ONE physical ground that the cape canonicaliser
# keeps apart (it merges only same-city spelling variants, and deliberately
# not renames).  Merged here for venue profiles and similarity only; the RAE
# venue factor itself stays per name and 3-year bucket, which already lets a
# relaid pitch move.  Each group is a tuple of lower-case substrings: every
# ground matching any of them becomes one venue, named after its most-used
# spelling.  Found on t20-men.parquet (IPL grounds):
#   Feroz Shah Kotla (to 2019) / Arun Jaitley Stadium (2021-)   renamed 2019
#   PCA Stadium / PCA IS Bindra Stadium, Mohali                  renamed 2015
#   Maharaja Yadavindra Singh Stadium, Mullanpur / New Chandigarh
#   Ekana International / Bharat Ratna ... Ekana Stadium, Lucknow
#   MA Chidambaram Stadium, Chennai / ... Chepauk, Chennai
#   ACA-VDCA Stadium, Visakhapatnam (two spellings)
#   Sheikh Zayed Stadium / Zayed Cricket Stadium, Abu Dhabi      renamed 2020
# Rebuilt grounds are NOT merged: Sardar Patel Stadium (Motera) was
# demolished and replaced by the Narendra Modi Stadium, so its old data
# describes a different pitch.
SAME_GROUND = (
    ("feroz shah kotla", "arun jaitley"),
    ("punjab cricket association stadium, mohali", "punjab cricket association is bindra"),
    ("maharaja yadavindra singh",),
    ("ekana",),
    ("chidambaram",),
    ("aca-vdca",),
    ("sheikh zayed stadium", "zayed cricket stadium"),
)


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s).lower().replace(".", "")).strip()


def venue_key_map(grounds: pd.Series, dates: pd.Series | None = None) -> dict:
    """{cape ground name: venue key}.  Identity except for SAME_GROUND groups,
    which map every matching spelling onto one name: the CURRENT one (latest
    match) when `dates` is given, so a renamed ground carries its new name,
    else the most-used spelling."""
    counts = grounds.value_counts()
    last = (pd.to_datetime(dates).groupby(grounds.to_numpy()).max()
            if dates is not None else None)
    mapping = {g: g for g in counts.index}
    for group in SAME_GROUND:
        members = [g for g in counts.index if any(p in _norm(g) for p in group)]
        if len(members) < 2:
            continue
        if last is not None:
            target = max(members, key=lambda g: (last.get(g), counts[g]))
        else:
            target = max(members, key=lambda g: counts[g])
        for g in members:
            mapping[g] = target
    return mapping


def recency_weights(dates: pd.Series, cutoff, half_life_years: float | None) -> np.ndarray:
    """0.5 ** (age / half_life); 1 everywhere when half_life is None."""
    if not half_life_years:
        return np.ones(len(dates))
    age = (pd.Timestamp(cutoff) - pd.to_datetime(dates)).dt.days.to_numpy() / 365.25
    return np.power(0.5, np.clip(age, 0, None) / float(half_life_years))


def ball_frame(df: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    """The compact per-ball table every profile is built from (rows of T)."""
    d = df.loc[T.index]
    legal = T["legal"].to_numpy()
    wkt = T["wkt"].to_numpy()
    cost = T["cost"].to_numpy(dtype=float)
    striker_out = wkt & (T["victim"].astype(str).to_numpy() == d["batsman"].astype(str).to_numpy())
    grounds = d["ground"].fillna("").astype(str)
    out = pd.DataFrame({
        "match_uid": d["match_uid"].to_numpy(),
        "match_date": pd.to_datetime(d["match_date"]).to_numpy(),
        "innings": pd.to_numeric(d["innings"], errors="coerce").fillna(1).astype(int).to_numpy(),
        "phase": d["phase"].astype(str).to_numpy(),
        "ground": grounds.to_numpy(),
        "venue": grounds.map(venue_key_map(grounds, d["match_date"])).to_numpy(),
        "batsman": d["batsman"].astype(str).to_numpy(),
        "bowler": d["bowler"].astype(str).to_numpy(),
        "bowler_type": d["bowler_type_grp"].astype(str).to_numpy(),
        "batsman_hand": (d["batsman_hand"].astype(str).to_numpy()
                         if "batsman_hand" in d.columns else ""),
        "bowler_hand": (d["bowler_hand"].astype(str).to_numpy()
                        if "bowler_hand" in d.columns else ""),
        "competition": (d["competition"].astype(str).to_numpy()
                        if "competition" in d.columns else ""),
        "legal": legal,
        "rae_bat": T["rae_bat"].to_numpy(dtype=float),
        "rae_bowl": T["rae_bowl"].to_numpy(dtype=float),
        "bat_imp": np.where(legal, T["rae_bat"] + T["xdar"], 0.0) - cost * striker_out,
        "bowl_imp": np.where(legal, -T["rae_bowl"] - T["xdar"], 0.0) + cost * wkt,
    }, index=T.index)
    return out


def venue_levels(model, balls: pd.DataFrame, cutoff, half_life_years=3.0) -> pd.Series:
    """Recency-weighted mean log venue multiplier per venue key.

    The fitted multiplier is keyed on (ground name, 3-year bucket).  Each
    venue's level is the ball- and recency-weighted average of log gamma over
    the buckets it was played in, so a ground whose pitch flattened recently
    reads as flat."""
    lut = model.rae_lookup.get("__venue__") or {}
    if not lut:
        return pd.Series(dtype=float)
    yr = pd.to_datetime(balls["match_date"]).dt.year.to_numpy()
    bucket = (yr // RAE_VENUE_BUCKET) * RAE_VENUE_BUCKET
    keys = list(zip(balls["ground"].to_numpy(), bucket.astype(int)))
    gam = np.array([lut.get(k, 1.0) for k in keys], dtype=float)
    w = recency_weights(balls["match_date"], cutoff, half_life_years) * balls["legal"].to_numpy()
    f = pd.DataFrame({"venue": balls["venue"].to_numpy(), "w": w, "lw": w * np.log(np.clip(gam, 1e-6, None))})
    g = f.groupby("venue")[["w", "lw"]].sum()
    return (g["lw"] / g["w"].replace(0, np.nan)).rename("venue_log_level")


@dataclass
class CapeSnapshot:
    cutoff: str
    bat: pd.DataFrame
    bowl: pd.DataFrame
    bat_recent: pd.DataFrame
    bowl_recent: pd.DataFrame
    bat_ground: pd.DataFrame
    bowl_ground: pd.DataFrame
    venue_level: pd.Series
    balls: pd.DataFrame | None = None          # not cached
    info: dict = field(default_factory=dict)

    TABLES = ("bat", "bowl", "bat_recent", "bowl_recent", "bat_ground", "bowl_ground")

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        for name in self.TABLES:
            getattr(self, name).reset_index().to_parquet(os.path.join(directory, f"{name}.parquet"))
        self.venue_level.rename("venue_log_level").rename_axis("venue").reset_index().to_parquet(
            os.path.join(directory, "venue_level.parquet"))

    @classmethod
    def load(cls, directory: str, cutoff: str) -> "CapeSnapshot":
        def read(name, index):
            return pd.read_parquet(os.path.join(directory, f"{name}.parquet")).set_index(index)
        tables = {n: read(n, ["player", "venue"] if n.endswith("_ground") else "player")
                  for n in cls.TABLES}
        vl = read("venue_level", "venue")["venue_log_level"]
        return cls(cutoff=cutoff, venue_level=vl, **tables)


def _values(fn, df, T, rows=None, by=None):
    out = fn(df, T, rows=rows, by=by)
    if by:
        out.index = out.index.set_names(["player"] + [b if isinstance(b, str) else b.name for b in by])
    else:
        out.index = out.index.rename("player")
    return out


def build_snapshot(df: pd.DataFrame, cutoff, recent_years: float = 3.0,
                   half_life_years: float = 3.0, competitions=None,
                   keep_balls: bool = True, verbose: bool = False) -> CapeSnapshot:
    """Fit CAPE on matches strictly before `cutoff` and build the tables.

    `competitions`: optional list.  The FIT always uses every competition (the
    expectation model needs the volume); the player and venue tables can be
    restricted to stronger leagues, because the engine has no league-strength
    adjustment and runs made in weak leagues otherwise read as real."""
    cutoff = str(pd.Timestamp(cutoff).date())
    model, T = cape.fit(df, cutoff=cutoff, verbose=verbose)
    balls = ball_frame(df, T)

    rows = T.index
    if competitions:
        rows = balls.index[balls["competition"].isin(list(competitions))]
    recent_start = pd.Timestamp(cutoff) - pd.Timedelta(days=int(365.25 * recent_years))
    recent_rows = balls.loc[rows].index[balls.loc[rows, "match_date"] >= recent_start]
    venue = balls["venue"].rename("venue")
    dfx = df.loc[T.index].assign(venue=venue)

    snap = CapeSnapshot(
        cutoff=cutoff,
        bat=_values(cape.batting_values, dfx, T, rows),
        bowl=_values(cape.bowling_values, dfx, T, rows),
        bat_recent=_values(cape.batting_values, dfx, T, recent_rows),
        bowl_recent=_values(cape.bowling_values, dfx, T, recent_rows),
        bat_ground=_values(cape.batting_values, dfx, T, rows, by=["venue"]),
        bowl_ground=_values(cape.bowling_values, dfx, T, rows, by=["venue"]),
        venue_level=venue_levels(model, balls, cutoff, half_life_years),
        balls=(balls.loc[rows] if keep_balls else None),
        info={"n_legal_balls": model.n_legal_balls, "fit_seconds": model.fit_seconds,
              "competitions": list(competitions) if competitions else None},
    )
    return snap


# Columns read from the CAPE ball-by-ball file.  The file is wide (ball
# tracking, commentary); reading only these keeps it to ~1 GB in memory.
LOAD_COLUMNS = list(dict.fromkeys(list(cape.REQUIRED_COLUMNS) + [
    "year", "competition", "country", "batting_team", "bowling_team",
    "batsman_hand", "bowler_hand", "bowler_type", "ball_faced",
]))


def load_cape_deliveries(path: str, canonical_venues: bool = True) -> pd.DataFrame:
    """Read the CAPE men's file (t20-men.parquet) and canonicalise names and
    venues exactly as the engine expects (cape.prepare)."""
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(path).schema_arrow.names)
    cols = [c for c in LOAD_COLUMNS if c in have]
    return cape.prepare(pd.read_parquet(path, columns=cols), canonical_venues=canonical_venues)
