"""
The state of every team before every player of one auction, as arrays.

Everything is read from the replay's rows (input_creation_2/auction_replay_engine.py):
one row per player and team, with the team's money, places and players held just before
that player is called. Symbols as in the paper: B purse, B_max the most a team can pay,

    B_max = B - b_min * max(0, q - 1)

with q the players it is still short of the minimum squad and b_min the lowest base price.
"""

import warnings

import numpy as np
import pandas as pd

from input_creation_2.archetypes import ARCHETYPES, tags_for

ROLES = tuple(ARCHETYPES)
NUM_ROLES = len(ROLES)
OVERSEAS_LIMIT = 8

REQUIRED_COLUMNS = (
    "auction_order", "playerId", "team", "basePrice", "isPlayerOverseas",
    "remaining_purse", "remaining_slots", "players_bought", "overseas_bought",
    *(f"{r}_needed" for r in ROLES))

# Squad columns the predictions do not carry. None is money, so price normalisation leaves them alone.
STATE_COLUMNS = (("overseas_bought", "players_bought", "remaining_slots")
                 + tuple(f"{r}_needed" for r in ROLES) + tuple(f"{r}_bought" for r in ROLES))


def attach_team_state(preds, training_df):
    """
    `preds` with the squad columns of the dataset's rows. The two are aligned (evaluate_predictions
    keeps the order). Money comes from `preds`, already back in the money of its own season.
    """
    if len(preds) != len(training_df):
        raise ValueError(f"{len(preds)} predictions for {len(training_df)} rows")
    out, src = preds.copy(), training_df.reset_index(drop=True)
    for c in STATE_COLUMNS:
        if c in src.columns and c not in out.columns:
            out[c] = src[c].to_numpy()
    return out


def eligible_rows(frame):
    """Which rows are teams that could bid, from the replay."""
    return frame["could_bid"].astype(bool).to_numpy()


def role_tables(*frames):
    """
    {auction: table of players by role} from the role12_* columns the replay writes. One table for
    each auction, because the tags are as of that auction: one for all would tell the past the future.
    """
    columns = [f"role12_{r}" for r in ROLES]
    rows = pd.concat([f[["playerId", "auction_year", *columns]] for f in frames], ignore_index=True)
    out = {}
    for year, g in rows.groupby("auction_year"):
        t = g.drop_duplicates("playerId").set_index("playerId")[columns]
        t.columns = list(ROLES)
        out[year] = t.astype(float) > 0.5
    return out


def role_matrix(player_ids, roles_of):
    """(L, R) 0/1 roles of each player."""
    out = np.zeros((len(player_ids), NUM_ROLES))
    for i, pid in enumerate(player_ids):
        for r in tags_for(roles_of, pid):
            out[i, ROLES.index(r)] = 1.0
    return out


def role_penalty_vector(penalty):
    """(R,) the penalty for a place left empty in each role; nobody is short of an untagged player."""
    return np.array([0.0 if r == "untagged" else float(penalty) for r in ROLES])


def _flag(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() in ("true", "1", "yes", "y")


class EditionArrays:
    """One auction as (player, team) arrays, players in the order they were called."""

    def __init__(self, frame, roles_of, min_squad_size=18):
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            raise KeyError(f"the rows lack the columns {missing}")
        if frame["auction_year"].nunique() > 1:
            raise ValueError("one auction at a time")
        f = frame.copy()
        f["basePrice"] = pd.to_numeric(f["basePrice"], errors="coerce")
        f["remaining_purse"] = pd.to_numeric(f["remaining_purse"], errors="coerce")
        lots = (f.sort_values("auction_order").drop_duplicates("auction_order")
                [["auction_order", "playerId", "basePrice", "isPlayerOverseas"]].reset_index(drop=True))
        if lots["basePrice"].isna().any():
            raise ValueError("every player needs a base price")

        self.order = lots["auction_order"].to_numpy()
        self.base = lots["basePrice"].to_numpy(float)
        self.overseas = np.array([_flag(v) for v in lots["isPlayerOverseas"]])
        self.roles = role_matrix(lots["playerId"].to_numpy(), roles_of)
        self.teams = sorted(f["team"].unique())

        L, K = len(lots), len(self.teams)
        li = f["auction_order"].map({o: i for i, o in enumerate(self.order)}).to_numpy()
        ki = f["team"].map({t: k for k, t in enumerate(self.teams)}).to_numpy()
        self.has_row = np.zeros((L, K), dtype=bool)
        self.has_row[li, ki] = True

        def grid(values):
            g = np.full((L, K), np.nan)
            g[li, ki] = np.asarray(values, float)
            return g

        # The network's values. A team has no row for a player it could not bid for:
        # the average of the other teams stands in.
        known = "predicted_mu" in f
        mu, sigma, tau = (grid(f[c]) if known else np.full((L, K), np.nan)
                          for c in ("predicted_mu", "predicted_sigma", "predicted_tau"))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for g in (mu, sigma, tau):
                g[:] = np.where(np.isnan(g), np.nanmean(g, axis=1)[:, None], g)
            self.mu, self.sigma, self.tau = mu, sigma, np.nan_to_num(np.nanmean(tau, axis=1))     # one tau per player

        # Squads. A team's state changes only where it buys, and there it has a row, so its next
        # row is its state in a gap. After a team's last row the state is that row's, with the
        # purchase it made there, if any: a team that filled its squad has no rows afterwards.
        last = np.where(self.has_row.any(axis=0), L - 1 - np.argmax(self.has_row[::-1], axis=0), L)
        after, paid = np.zeros((L, K), dtype=bool), np.zeros(K)
        won = f["winner"].fillna(False).astype(bool).to_numpy()
        cost = pd.to_numeric(f["auctionPrice"], errors="coerce").to_numpy(float)
        for i, k, c in zip(li[won], ki[won], cost[won]):
            if i == last[k] and np.isfinite(c):
                after[i + 1:, k], paid[k] = True, c
        final = np.minimum(last, L - 1)

        def state(values, change=0.0):
            return pd.DataFrame(grid(values)).bfill().ffill().to_numpy() + after * change

        self.purse = state(f["remaining_purse"], -paid)
        self.slots = state(f["remaining_slots"], -1.0)
        self.bought = state(f["players_bought"], 1.0)
        self.overseas_room = np.maximum(
            OVERSEAS_LIMIT - state(f["overseas_bought"], self.overseas[final].astype(float)), 0)
        self.deficit = np.stack([np.maximum(state(f[f"{r}_needed"], -self.roles[final, m]), 0.0)
                                 for m, r in enumerate(ROLES)], axis=-1)
        self.reserve = float(np.nanmin(self.base))
        self.squad_short = np.maximum(int(min_squad_size) - self.bought, 0)
        self.max_bid = self.purse - self.reserve * np.maximum(int(min_squad_size) - self.bought - 1, 0)
