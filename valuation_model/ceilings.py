"""
The auction when teams bid up to a LIMIT that differs from the player's value.

Each row (one team, one lot) brings a curve: a few prices from the base
price to the most the team can bid, and the value at which it would pay
each. A simulated value is turned into a limit through that curve and the
lot goes for the second-highest limit. src/rl_double_training.py draws the
curves from its bidding agent.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from valuation_model.lookahead_backtest import eligible_rows


CURVE_POINTS = 8


def simulate_market(frame, bids=None, values=None, n_draws=4000, seed=0):
    """
    lookahead_backtest.market_sim with each simulated VALUE turned into a
    ceiling through the team's own curve before the auction is run: the
    lot goes for the second-highest ceiling. The draws are market_sim's,
    so the two are comparable on the same noise; without curves the value
    is the ceiling and the result is market_sim's.
    """
    p = frame.reset_index(drop=True)
    able = eligible_rows(p)
    paid = pd.to_numeric(p["auctionPrice"], errors="coerce")
    sold = (p[p["winner"].astype(bool) & paid.notna()]
            .drop_duplicates("playerId").set_index("playerId"))
    rows = []
    for pid, g in p[p["playerId"].isin(sold.index)].groupby("playerId", sort=True):
        g = g.sort_values("team")
        ix = g.index.to_numpy()
        rng = np.random.default_rng([seed, zlib.crc32(str(pid).encode())])
        z = rng.standard_normal((n_draws, len(g)))
        a = rng.standard_normal(n_draws)
        tau = float(g["predicted_tau"].mean()) if "predicted_tau" in g else 0.0
        base = float(g["basePrice"].iloc[0])
        lv = (g["predicted_mu_effective"].to_numpy(float)
              + g["predicted_sigma"].to_numpy(float) * z + tau * a[:, None])
        for c, j in enumerate(ix):
            if not able[j]:
                lv[:, c] = -np.inf
            elif bids is not None:
                lv[:, c] = np.interp(lv[:, c], np.log(values[j]), np.log(bids[j]),
                                     left=-np.inf)
        top = -np.sort(-lv, axis=1)
        t1 = top[:, 0]
        t2 = top[:, 1] if lv.shape[1] > 1 else np.full(n_draws, -np.inf)
        lb = np.log(base)
        # A ceiling equal to the base price is a bid at base.
        keep = t1 >= lb - 1e-12
        teams = g["team"].to_numpy()
        est, pc, war_est, wins = base, 0.0, np.nan, np.zeros(len(g))
        if keep.any():
            est = float(np.exp(np.median(np.maximum(t2[keep], lb))))
            war = t2[keep][t2[keep] > lb]
            pc = float(len(war) / keep.sum())
            war_est = float(np.exp(np.median(war))) if len(war) else np.nan
            wins = np.bincount(np.argmax(lv[keep], axis=1), minlength=len(g))
        ranked = teams[np.argsort(-wins, kind="stable")]
        buyer = sold.loc[pid, "team"]
        rank = (int(np.flatnonzero(ranked == buyer)[0]) + 1 if buyer in teams
                else len(g) + 1)
        rows.append({"playerId": pid, "base": base,
                     "actual": float(sold.loc[pid, "auctionPrice"]), "buyer": buyer,
                     "estimate": est, "p_contested": pc, "war_estimate": war_est,
                     "buyer_rank": rank,
                     "overseas": bool(str(g["isPlayerOverseas"].iloc[0]).lower()
                                      in ("true", "1", "yes"))})
    return pd.DataFrame(rows)


def ceiling_network_features(frame, bids, values, n_draws=2000):
    """
    player_war.network_features read from CEILINGS instead of values: the
    war models learn from what teams would bid. Same columns, same draws.
    A value too small for any bid sits as far below base as it falls short
    of the value a bid at base needs.
    """
    from valuation_model.player_war import LOT, NETWORK_FEATURES, NETWORK_PRICE

    p = frame.reset_index(drop=True)
    able = eligible_rows(p) & np.isfinite(bids[:, 0])
    rows = []
    for (year, order), g in p[able].groupby(LOT, sort=True):
        g = g.sort_values("team")
        lb = np.log(float(g["basePrice"].iloc[0]))
        curves = [(np.log(values[j]), np.log(bids[j]) - lb) for j in g.index]

        def ceilings(lv):
            return np.stack([
                np.where(lv[..., k] < x[0], lv[..., k] - x[0],
                         np.interp(lv[..., k], x, y))
                for k, (x, y) in enumerate(curves)], axis=-1)

        mu = g["predicted_mu_effective"].to_numpy(float)
        sigma = g["predicted_sigma"].to_numpy(float)
        tau = float(g["predicted_tau"].mean()) if "predicted_tau" in g else 0.0
        rng = np.random.default_rng([int(year), int(order)])
        draws = ceilings(mu + sigma * rng.standard_normal((n_draws, len(g)))
                         + tau * rng.standard_normal((n_draws, 1)))
        top = -np.sort(-draws, axis=1)
        sells = top[:, 0] >= -1e-12
        second = top[sells, 1] if len(g) > 1 else np.full(sells.sum(), -np.inf)
        war = second[second > 0]
        chance = np.clip(len(war) / max(sells.sum(), 1), 0.005, 0.995)
        best = -np.sort(-ceilings(mu))
        rows.append({"auction_year": year, "auction_order": order,
                     "nn_top1": best[0], "nn_top2": best[min(1, len(best) - 1)],
                     "nn_sigma": sigma.mean(), "nn_tau": tau,
                     "nn_war_logit": np.log(chance / (1 - chance)),
                     "nn_war_size": float(np.median(war)) if len(war) >= 10 else 0.0,
                     NETWORK_PRICE: (float(np.median(np.maximum(second, 0.0)))
                                     if sells.any() else 0.0)})
    return pd.DataFrame(rows, columns=LOT + list(NETWORK_FEATURES) + [NETWORK_PRICE])
