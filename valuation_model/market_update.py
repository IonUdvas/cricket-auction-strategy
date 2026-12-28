"""
Team values and limits that agree with the final price.

The simulated auction turns the teams' values into a price. The bidding-war
model and the mock auctions then move that price, but not the values, so a
player can end up with a price far above what any team is said to pay. No
team pays more than its limit: a higher price means that all of them value
him more than the model's inputs could tell. This step says how much more.

For each lot one number, the shift d, is added to the log value of EVERY
team, so all values move by the same factor exp(d):

    median price of the simulated auction( log values + d ) = final price

The auction is the one that made the simulated price
(ceilings.LotAuction): same draws, spreads, and curves from value to limit.
Values are moved, limits follow through each team's curve, so no limit
passes what the team can pay. The final price goes in and is never changed.

The price of a sold player who goes at base says only that at most one team
wanted him above base, not how little the others value him. There d = 0
(note "at base"). When too few teams can bid that high, d is the smallest shift
with the highest price they can reach ("out of reach"), and 0 when no shift
raises the price.

A team's value and limit here are the MIDDLE of a range. The price is set by
the second-highest of up to ten draws, so it usually lies above most middles.
The limit to hold against the price is the buyer's: `buyer_limit`, its median
over the simulated sales, which is never below the price.

From the output of the Kaggle notebook (folder for_frontend):

    python -m valuation_model.market_update for_frontend

writes market_update.csv (one row per lot) and team_values_updated.csv
(every team's value and limit, before and after) beside its tables.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

from valuation_model.ceilings import CURVE_POINTS, LotAuction

LOT = ["auction_year", "auction_order"]
CLOSE = 0.005           # log price: the final price counts as reached
STEPS = 40              # halvings of the search interval


def shift_to_price(auctions, target):
    """
    (d, note) for one lot. auctions: a LotAuction for each training run;
    their log prices over base are averaged, as in the forecast. target: the
    final log price over base.
    """
    price = lambda d: float(np.mean([a.price(d) for a in auctions]))
    if target <= CLOSE:
        return 0.0, "at base"
    now = price(0.0)
    if abs(now - target) <= CLOSE:
        return 0.0, "same price"
    up = target > now
    # Far enough up, every team bids all it can; far enough down, none opens.
    edge = 6.0 + max(a.span for a in auctions)
    far = price(edge if up else -edge)
    note = "raised" if up else "lowered"
    if up and far < target - CLOSE:
        target, note = far - CLOSE / 2, "out of reach"
        if now >= target:
            return 0.0, note
    lo, hi = (0.0, edge) if up else (-edge, 0.0)
    for _ in range(STEPS):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if price(mid) < target else (lo, mid)
    return hi, note


def update_values(teams, prices, n_draws=2000):
    """
    teams: one row per run, lot and team, with auction_year, auction_order,
        team, run, basePrice, predicted_mu_effective, predicted_sigma,
        predicted_tau and the curve price_0.., worth_0.. (nan where the
        team cannot bid).
    prices: one row per lot, with auction_year, auction_order, final_price.

    Returns (lots, teams): `lots` has the shift, the factor exp(shift), the
    simulated price and the buyer's limit before and after, and the note; `teams` gains value,
    limit, value_after and limit_after in lakh. A limit is that of the value
    itself: 0 where the team would not open the bidding, nan where it cannot.
    """
    p = teams.reset_index(drop=True)
    curve = lambda c: p[[f"{c}_{j}" for j in range(CURVE_POINTS)]].to_numpy(float)
    bids, values = curve("price"), curve("worth")
    can = np.isfinite(bids[:, 0])
    rows = {k: g.index.to_numpy() for k, g in p[can].groupby([*LOT, "run"], sort=True)}
    runs = sorted(p["run"].unique())
    shift, out = {}, []
    for lot in prices.itertuples():
        key = (int(lot.auction_year), int(lot.auction_order))
        auctions = [LotAuction(p.iloc[rows[(*key, r)]], bids, values, n_draws)
                    for r in runs if (*key, r) in rows]
        if not auctions:
            continue
        base = auctions[0].base
        d, note = shift_to_price(auctions, float(np.log(lot.final_price / base)))
        lakh = lambda what, s: base * float(np.exp(np.mean([getattr(a, what)(s) for a in auctions])))
        shift[key] = d
        out.append({"auction_year": key[0], "auction_order": key[1], "base": base,
                    "simulated_price": lakh("price", 0.0), "final_price": float(lot.final_price),
                    "shift": d, "factor": float(np.exp(d)), "price_after": lakh("price", d),
                    "buyer_limit": lakh("buyer_limit", 0.0),
                    "buyer_limit_after": lakh("buyer_limit", d), "note": note})
    d = np.array([shift.get((int(y), int(o)), np.nan) for y, o in p[LOT].to_numpy()])
    mu = p["predicted_mu_effective"].to_numpy(float)
    after = mu + d
    return pd.DataFrame(out), p.assign(
        value=np.exp(mu), limit=limits(mu, bids, values),
        value_after=np.exp(after), limit_after=limits(after, bids, values))


def limits(mu, bids, values):
    """The limit each team's own curve gives at log value mu."""
    out = np.full(len(mu), np.nan)
    for i in np.flatnonzero(np.isfinite(bids[:, 0]) & np.isfinite(mu)):
        x = np.log(values[i])
        out[i] = 0.0 if mu[i] < x[0] else np.exp(np.interp(mu[i], x, np.log(bids[i])))
    return out


def average_runs(teams):
    """One row per lot and team: values averaged in log over the runs, limits in lakh."""
    log_mean = lambda v: np.exp(np.log(v).mean())
    names = [c for c in ("playerId", "playerName", "basePrice", "auctionPrice") if c in teams]
    return teams.groupby([*LOT, "team"], as_index=False).agg(
        **{c: (c, "first") for c in names},
        value=("value", log_mean), limit=("limit", "mean"),
        value_after=("value_after", log_mean), limit_after=("limit_after", "mean"))


def main(folder):
    files = sorted(glob.glob(f"{folder}/team_values_and_limits*.csv"))
    if not files:
        raise SystemExit(f"no team_values_and_limits*.csv in {folder}")
    teams = pd.concat([pd.read_csv(f).assign(run=k + 1) for k, f in enumerate(files)],
                      ignore_index=True)
    teams["predicted_mu_effective"] = np.log(teams["value_lakh"])
    prices = pd.read_csv(f"{folder}/final_prices.csv")
    lots, teams = update_values(
        teams, prices.assign(final_price=prices["final_with_mocks"]))
    lots.to_csv(os.path.join(folder, "market_update.csv"), index=False, float_format="%.4f")
    sold = teams.merge(lots[LOT], on=LOT)
    average_runs(sold).to_csv(os.path.join(folder, "team_values_updated.csv"), index=False,
                              float_format="%.2f")
    print(f"{len(lots)} lots, {len(files)} training run(s)")
    print(lots.groupby("note")["factor"].agg(["size", "median"]).round(2).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
