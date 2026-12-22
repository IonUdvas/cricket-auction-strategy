"""
Rival-money features: can the teams that want this player pay for a war?

log phi already sees demand -- the team's own role needs, league-wide
counts of teams that still need each role and can still act, and
scarcity -- but not the money of the teams that want this player. A
war's price is set by the second-highest bidder, so what matters is how
far the richest rivals who need him could go. §11b's war model reads
exactly that (needy teams, the second-richest needy team's maximum bid)
and sizes wars far better than the network.

For every (lot, team) row, from the pre-lot team state of every team in
the same lot (no outcome is read):

    rival_needy       rivals (other teams) that could bid on him -- a
                      free slot, overseas room, a maximum bid of at
                      least base -- and are short of one of his
                      archetypes (role12 tags)
    rival_log_rich1   log(richest such rival's maximum bid / base), 0
                      with none
    rival_log_rich2   the same for the second-richest, 0 with fewer
                      than two: how far a war could go without this team
    own_log_max_bid   log(this team's maximum bid / base), clipped to
                      [-3, 6]: whether it could outbid them

A team's maximum bid is its purse less the money it must keep for the
minimum squad, as in AuctionReplayEngine.max_bid: purse - max(0,
min_squad - bought - 1) x the edition's lowest base price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


RIVAL_MONEY_COLUMNS = ("rival_needy", "rival_log_rich1", "rival_log_rich2",
                       "own_log_max_bid")

_LOT = ("auction_year", "auction_order")


def _flag(series):
    if series.dtype == bool:
        return series.to_numpy()
    s = series.astype(str).str.strip().str.lower()
    return s.isin(("true", "1", "yes", "y")).to_numpy()


def rival_money_features(frame, min_squad_size=18, overseas_limit=8):
    """
    The four columns of RIVAL_MONEY_COLUMNS for every row of `frame` (a
    replay training frame: one row per lot and team, with the team-state
    columns, basePrice, isPlayerOverseas and the role12_* tags), as a
    DataFrame on frame's index.
    """
    tags = [c for c in frame.columns if c.startswith("role12_")]
    if not tags:
        raise KeyError("rival-money features need the role12_* tags "
                       "(an archetype table in the build)")
    needed = [f"{c[len('role12_'):]}_needed" for c in tags]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise KeyError(f"rival-money features need {missing[:3]}...")

    base = pd.to_numeric(frame["basePrice"], errors="coerce").to_numpy(float)
    year = frame["auction_year"].to_numpy() if "auction_year" in frame else np.zeros(len(frame))
    reserve = (pd.Series(np.where(base > 0, base, np.nan)).groupby(year).transform("min")
               .fillna(0.0).to_numpy())
    purse = pd.to_numeric(frame["remaining_purse"], errors="coerce").to_numpy(float)
    bought = pd.to_numeric(frame["players_bought"], errors="coerce").fillna(0).to_numpy(float)
    unfilled = np.maximum(0.0, float(min_squad_size) - bought - 1.0) if min_squad_size else 0.0
    max_bid = purse - unfilled * reserve

    overseas = _flag(frame["isPlayerOverseas"])
    room = ~overseas | (pd.to_numeric(frame["overseas_bought"], errors="coerce")
                        .fillna(0).to_numpy() < overseas_limit)
    eligible = ((pd.to_numeric(frame["remaining_slots"], errors="coerce").fillna(0).to_numpy() > 0)
                & room & (max_bid >= base - 1e-9))
    role = frame[tags].to_numpy(float) > 0.5
    need = frame[needed].to_numpy(float) > 0
    needy = eligible & (role & need).any(axis=1)

    safe_base = np.maximum(base, 1e-9)
    money = np.where(needy, max_bid, -np.inf)
    keys = [frame[c].to_numpy() for c in _LOT if c in frame.columns]
    lots = pd.MultiIndex.from_arrays(keys).factorize()[0] if len(keys) > 1 else \
        pd.factorize(keys[0])[0]
    n_needy = np.zeros(len(frame))
    rich = np.full((len(frame), 2), -np.inf)
    for idx in pd.Series(np.arange(len(frame))).groupby(lots).indices.values():
        m = money[idx]
        for j, r in enumerate(idx):
            others = np.delete(m, j)
            n_needy[r] = np.isfinite(others).sum()
            top = -np.sort(-others)[:2]
            rich[r, :len(top)] = top
    with np.errstate(divide="ignore", invalid="ignore"):
        log_rich = np.where(np.isfinite(rich), np.log(np.maximum(rich, 1e-9) / safe_base[:, None]), 0.0)
    own_log = np.clip(np.log(np.maximum(max_bid, 1e-6) / safe_base), -3.0, 6.0)
    return pd.DataFrame({"rival_needy": n_needy,
                         "rival_log_rich1": np.maximum(log_rich[:, 0], 0.0),
                         "rival_log_rich2": np.maximum(log_rich[:, 1], 0.0),
                         "own_log_max_bid": own_log}, index=frame.index)


def add_rival_money_features(frame, min_squad_size=18, overseas_limit=8):
    """frame with RIVAL_MONEY_COLUMNS appended to the team-state block
    (attrs["team_state_columns"]), attrs kept."""
    feats = rival_money_features(frame, min_squad_size, overseas_limit)
    out = frame.copy()
    for c in RIVAL_MONEY_COLUMNS:
        out[c] = feats[c].to_numpy()
    out.attrs = dict(frame.attrs)
    cols = list(out.attrs.get("team_state_columns", []))
    out.attrs["team_state_columns"] = cols + [c for c in RIVAL_MONEY_COLUMNS if c not in cols]
    return out
