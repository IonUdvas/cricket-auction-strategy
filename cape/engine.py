"""
CAPE engine — fit once, score every ball, aggregate anything.

Paper: "Context-adjusted Player Evaluation for T20" (cape-t20, arXiv v2), Sections 3-5.

    model, T = fit(df, cutoff="2025-11-30")      # fit on deliveries BEFORE the cutoff
    bat  = batting_values(df, T)                  # one row per batter
    bowl = bowling_values(df, T, by=["ground"])   # one row per (bowler, ground)

`T` is the per-ball table (index = the rows of `df` that were used). Every player number is
a SUM of these fixed ball-level terms (paper §3.4 "Reading RAE at different scales"), so a
career, a season, a venue, a phase or a single innings is read off by summing over the
selected deliveries — never by re-fitting on a slice.

Per-ball table columns
    legal      delivery counts as a ball (see docs/DATA_SCHEMA.md for the no-ball caveat)
    rae_bat    RAE_b = r_b − μ̂(x_b), expectation with the opposition-BOWLER factor (eq. 1, 8)
    rae_bowl   RAE_b with the opposition-BATTER factor (bowler evaluation)
    cost       wicket cost c(s_b) from the batting-side value function          (eq. 12-13)
    hbar       league dismissal hazard h̄(phase, innings); 0 on non-legal rows   (Table S9)
    xdar       h̄ · c(s_b) on legal balls — the expected-DAR increment            (eq. 15)
    wkt        a dismissal happened on the row (W_b)                             (eq. 14)
    victim     player dismissed on the row (striker when the name is missing)

Player aggregates (eq. 8, 14-18)
    Batter i:  RAE = Σ_{balls faced} RAE_b       realDAR = Σ_{own dismissals} c(s_b)
               xDAR = Σ_{balls faced} h̄·c(s_b)   Impact = RAE − (realDAR − xDAR)
    Bowler i:  RAE = Σ_{balls bowled} RAE_b      (runs conceded above expected: LOWER is better)
               realDAR = Σ_{wickets on own balls} c(s_b)   xDAR = Σ_{balls bowled} h̄·c(s_b)
               Impact = −RAE + (realDAR − xDAR)
    Both Impacts are in runs above an average player in the same situations, on one scale.
    realDAR / xDAR are components of Impact and are not meant to be read on their own.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cape.rae_model import build_rae_lookup, compute_rae_series
from cape.dar_model import (
    build_batter_models, solve_value_function, wicket_cost_series,
    league_hazard, league_hazard_series,
)

REQUIRED_COLUMNS = [
    "match_uid", "innings", "over", "ball", "match_date", "batsman", "bowler",
    "dismissed_player", "runs_off_bat", "is_legal_ball", "is_wicket", "wickets_fallen",
    "phase", "bowler_type_grp", "ground",
]


@dataclass
class CapeModel:
    """Everything fitted. Apply to other deliveries with `score(df, model)`."""
    rae_lookup: dict
    dar_models: dict
    value_functions: list          # [V_innings1, V_innings2], arrays [m, w, i, j]
    hbar: np.ndarray               # [phase, innings]
    paper_compat: bool
    cutoff: str | None
    n_legal_balls: int
    fit_seconds: float = 0.0
    info: dict = field(default_factory=dict)


def _check(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing} — see docs/DATA_SCHEMA.md")


def restrict_before(df: pd.DataFrame, cutoff: str | None) -> pd.DataFrame:
    """Deliveries from matches strictly BEFORE `cutoff` (YYYY-MM-DD). None = all."""
    if cutoff is None:
        return df
    return df[pd.to_datetime(df["match_date"], errors="coerce") < pd.Timestamp(cutoff)]


def fit(df: pd.DataFrame, cutoff: str | None = None, paper_compat: bool = False,
        verbose: bool = False) -> tuple[CapeModel, pd.DataFrame]:
    """Fit RAE + DAR on the deliveries before `cutoff` and score those same deliveries.

    paper_compat=False (default) uses the corrected wickets-in-hand state in the wicket
    cost; True reproduces the arXiv v2 numbers exactly (see README, "Versions").
    Returns (model, T) where T is indexed by the rows of `df` that were used.
    Full men's corpus (2.8M rows): ~1.5-2.5 min on a laptop.
    """
    _check(df)
    t0 = time.time()
    log = (lambda m: print(f"[CAPE] {m} ({time.time() - t0:.0f}s)", flush=True)) if verbose else (lambda m: None)
    d = restrict_before(df, cutoff)
    if len(d) == 0:
        raise ValueError("no deliveries before the cutoff")

    lookup = build_rae_lookup(d)
    log("expected-runs model fitted")
    models = build_batter_models(d)
    models.pop("fresh", None)                       # closure (not picklable); set_cum is used
    Vs = [solve_value_function(models, 0), solve_value_function(models, 1)]
    hb = league_hazard(d)
    log("value function solved")

    model = CapeModel(rae_lookup=lookup, dar_models=models, value_functions=Vs, hbar=hb,
                      paper_compat=paper_compat, cutoff=cutoff,
                      n_legal_balls=int((d["is_legal_ball"] == True).sum()),          # noqa: E712
                      info={"base_rate": lookup.get("__grand__"),
                            "kappa": lookup.get("__kappa__"), "tau2": lookup.get("__tau2__")})
    T = score(d, model)
    model.fit_seconds = time.time() - t0
    log("ball table ready")
    return model, T


def score(df: pd.DataFrame, model: CapeModel) -> pd.DataFrame:
    """Per-ball CAPE table for `df` under a fitted model. `df` must contain COMPLETE innings
    (the wicket cost uses the balls left in the innings). Cells or players the model never
    saw get the neutral multiplier 1 / the middle quality tier."""
    _check(df)
    rae_bat = compute_rae_series(df, model.rae_lookup, opponent="bowler")
    rae_bowl = compute_rae_series(df, model.rae_lookup, opponent="batter")
    cost = wicket_cost_series(df, model.dar_models, model.value_functions,
                              paper_compat=model.paper_compat)
    hbar = league_hazard_series(df, model.hbar)

    legal = (df["is_legal_ball"] == True).to_numpy()                       # noqa: E712
    wkt = (df["is_wicket"] == True).to_numpy()                              # noqa: E712
    dis = df["dismissed_player"].fillna("").astype(str).to_numpy()
    bat = df["batsman"].fillna("").astype(str).to_numpy()
    c = cost.to_numpy(dtype=float)
    h = hbar.to_numpy(dtype=float)
    return pd.DataFrame({
        "legal":    legal,
        "rae_bat":  np.where(legal, rae_bat.to_numpy(dtype=float), 0.0),
        "rae_bowl": np.where(legal, rae_bowl.to_numpy(dtype=float), 0.0),
        "cost":     c,
        "hbar":     h,
        "xdar":     np.where(legal, h * c, 0.0),
        "wkt":      wkt,
        "victim":   np.where(wkt, np.where(dis != "", dis, bat), ""),
    }, index=df.index)


# ─────────────────────────────────────────────────────────────── aggregation

def _keys(df: pd.DataFrame, idx, player: np.ndarray, by: list | None) -> list:
    keys = [player]
    for c in by or []:
        keys.append((df.loc[idx, c] if isinstance(c, str) else c.loc[idx]).to_numpy())
    return keys


def _names(by: list | None) -> list[str]:
    return ["player"] + [c if isinstance(c, str) else str(c.name) for c in (by or [])]


def batting_values(df: pd.DataFrame, T: pd.DataFrame, rows=None,
                   by: list | None = None, players=None) -> pd.DataFrame:
    """Batting values over the deliveries `rows` (index labels of T; None = all of T),
    grouped by batter plus optional `by` items (df column names, or Series aligned to df
    such as a derived season). Faced terms (RAE, xDAR, Balls) use legal balls on strike;
    realDAR uses the rows on which the player was dismissed (incl. non-striker run-outs).
    Columns: Balls, RAE, RAE/Ball, realDAR, xDAR, Impact, Impact/Ball."""
    Ts = T if rows is None else T.loc[rows]
    ds = df.loc[Ts.index]
    names = _names(by)

    lg = Ts.index[Ts["legal"].to_numpy()]
    bat = ds.loc[lg, "batsman"].astype(str).to_numpy()
    sel = np.ones(len(lg), bool) if players is None else np.isin(bat, list(players))
    lg, bat = lg[sel], bat[sel]
    F = pd.DataFrame({"rae": Ts.loc[lg, "rae_bat"].to_numpy(), "x": Ts.loc[lg, "xdar"].to_numpy(), "n": 1})
    for k, v in zip(names, _keys(ds, lg, bat, by)):
        F[k] = v
    G = F.groupby(names, sort=False).agg(Balls=("n", "sum"), RAE=("rae", "sum"), xDAR=("x", "sum"))

    wk = Ts.index[Ts["wkt"].to_numpy()]
    vic = Ts.loc[wk, "victim"].astype(str).to_numpy()
    selw = np.ones(len(wk), bool) if players is None else np.isin(vic, list(players))
    wk, vic = wk[selw], vic[selw]
    W = pd.DataFrame({"c": Ts.loc[wk, "cost"].to_numpy()})
    for k, v in zip(names, _keys(ds, wk, vic, by)):
        W[k] = v
    R = W.groupby(names, sort=False)["c"].sum().rename("realDAR")

    out = G.join(R, how="outer")
    for c in ("Balls", "RAE", "xDAR", "realDAR"):
        out[c] = out[c].fillna(0.0)
    out["Balls"] = out["Balls"].astype(int)
    return _finish(out, sign=+1)


def bowling_values(df: pd.DataFrame, T: pd.DataFrame, rows=None,
                   by: list | None = None, players=None) -> pd.DataFrame:
    """Bowling values over `rows`, grouped by bowler (+ `by`). RAE = runs conceded above
    expected (lower is better). Columns: Balls, RAE, RAE/Ball, realDAR, xDAR, Impact,
    Impact/Ball."""
    Ts = T if rows is None else T.loc[rows]
    ds = df.loc[Ts.index]
    names = _names(by)
    bowl = ds["bowler"].astype(str).to_numpy()
    sel = np.ones(len(ds), bool) if players is None else np.isin(bowl, list(players))

    leg = Ts["legal"].to_numpy() & sel
    lg = Ts.index[leg]
    F = pd.DataFrame({"rae": Ts.loc[lg, "rae_bowl"].to_numpy(), "x": Ts.loc[lg, "xdar"].to_numpy(), "n": 1})
    for k, v in zip(names, _keys(ds, lg, bowl[leg], by)):
        F[k] = v
    G = F.groupby(names, sort=False).agg(Balls=("n", "sum"), RAE=("rae", "sum"), xDAR=("x", "sum"))

    wkm = Ts["wkt"].to_numpy() & sel
    wk = Ts.index[wkm]
    W = pd.DataFrame({"c": Ts.loc[wk, "cost"].to_numpy()})
    for k, v in zip(names, _keys(ds, wk, bowl[wkm], by)):
        W[k] = v
    R = W.groupby(names, sort=False)["c"].sum().rename("realDAR")

    out = G.join(R, how="outer")
    for c in ("Balls", "RAE", "xDAR", "realDAR"):
        out[c] = out[c].fillna(0.0)
    out["Balls"] = out["Balls"].astype(int)
    return _finish(out, sign=-1)


def _finish(out: pd.DataFrame, sign: int) -> pd.DataFrame:
    """sign=+1 batting: Impact = RAE − (realDAR − xDAR); sign=−1 bowling: −RAE + (realDAR − xDAR)."""
    n = out["Balls"].clip(lower=1)
    out["RAE/Ball"] = np.where(out["Balls"] > 0, out["RAE"] / n, np.nan)
    out["Impact"] = sign * (out["RAE"] - (out["realDAR"] - out["xDAR"]))
    out["Impact/Ball"] = np.where(out["Balls"] > 0, out["Impact"] / n, np.nan)
    return out[["Balls", "RAE", "RAE/Ball", "realDAR", "xDAR", "Impact", "Impact/Ball"]]


def player_rows(df: pd.DataFrame, T: pd.DataFrame, player: str, role: str):
    """Index labels of T that contribute to `player`: batters = balls faced + own dismissal
    rows (non-striker run-outs); bowlers = balls bowled."""
    d = df.loc[T.index]
    if role == "bat":
        m = (d["batsman"] == player).to_numpy() | (T["victim"] == player).to_numpy()
    else:
        m = (d["bowler"] == player).to_numpy()
    return d.index[m]
