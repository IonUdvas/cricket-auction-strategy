"""
How far to trust Impact: the numbers of cape_impact.py, corrected by what teams think of a player.

    python -m squad_rl.trust --results ... --impact <cape_impact output> --snapshots ... --balls ... --engine ... --out <folder>

An agent that buys on Impact ends up with the players whom Impact overrates, and those are often the ones teams pass over.
Two things are learned from earlier auctions and the seasons that followed them:

    rate     Impact per ball later  = a + b * (Impact per ball before) + c * market + d * (kept by his team)
    share    share of his usual balls that he really played = e + f * market + g * (kept by his team)

`market` is the log of the second-highest team valuation, as a share of the purse, which is known before the auction. The
valuations themselves are only read. A player's rate then becomes

    share * rate + (1 - share) * rate of a weak player

because somebody weaker plays when he does not. His balls per match stay as they are, so squads are scored as before, and rates are
counted from the average ball those players are expected to play. Without that, most values would be below 0, and a player who
faces few balls would look better than one who faces many.

An auction's numbers are learned only from auctions whose seasons were over by its date. The training auctions (--train) have
too few before them: each is learned from the other training auctions, all of them over before the first test auction.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from squad_rl.cape_impact import CUTOFF
from squad_rl.real_season import brought, real_season
from squad_rl.tables import FULL_PURSE, players_of, read

ROLES = ("bat", "bowl")
# What is believed before any data: mean and standard deviation of a, b, c, d. Impact is taken at its word, loosely.
BEFORE = np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.05, 0.5, 0.05, 0.05])
WEAK = 0.1                      # the weak player's rate is this quantile of his kind


def market_of(rows, year):
    """{auction_order: log of the second-highest team valuation as a share of the purse}"""
    second = rows.groupby("auction_order")["final: middle"].apply(lambda x: x.nlargest(2).iloc[-1])
    return np.log(second / FULL_PURSE[year])


def before(year, rows, impact):
    """Everything known before auction `year`: cape_impact's table in the order of `players_of`, with market and kept."""
    lots = rows.drop_duplicates("auction_order").sort_values("auction_order")
    first = rows.sort_values("auction_order").drop_duplicates("team").sort_values("team")
    x = players_of(year, lots, first, impact).reset_index()
    market = np.full(len(x), np.nan)
    market[: len(lots)] = market_of(rows, year).loc[lots["auction_order"]]
    return x.assign(year=year, market=market, kept=x["held"].astype(float))


def after(x, real):
    """What those players did next: per role the balls and the Impact per ball in all T20, and the share of their usual balls played."""
    ones = pd.Series(1.0, index=sorted(real["matches"]["match"].unique()))
    now = brought(x, real, ones)
    out = x.copy()
    name = x["player"].fillna("?")
    for k, role in enumerate(ROLES):
        s = real["season"][role]
        level = s["Impact"].to_numpy().sum() / s["Balls"].to_numpy().sum()
        ipl = pd.DataFrame({c: s[c].sum(axis=1) for c in ("Balls", "Impact")}).reindex(name).fillna(0.0)
        other = real["elsewhere"][role].reindex(name).fillna(0.0)
        balls = ipl["Balls"].to_numpy() + other["Balls"].to_numpy()
        impact = ipl["Impact"].to_numpy() + other["Impact"].to_numpy() - real["easier"][role] * other["Balls"].to_numpy()
        out[f"{role}_later_balls"], out[f"{role}_later"] = balls, impact / np.maximum(balls, 1) - level
    usual = (x["bat_balls"] + x["bowl_balls"]).to_numpy()
    out["share"] = np.clip((now[:, 1] + now[:, 3]) / np.maximum(usual, 1e-6), 0, 1)
    out["signed"] = x["held"] | x["status"].isin(("sold", "rtm"))
    return out


def center(x, middle):
    return (x["market"] - middle).fillna(0.0).to_numpy()


def learn(past):
    """The numbers of both equations from `after` tables of earlier auctions."""
    middle = past["market"].mean()
    numbers = {"middle": middle}
    for role in ROLES:
        d = past[past[f"{role}_later_balls"] >= 30]
        X = np.column_stack([np.ones(len(d)), d[f"{role}_rate"], center(d, middle), d["kept"]])
        y, balls = d[f"{role}_later"].to_numpy(), d[f"{role}_later_balls"].to_numpy()
        mean, sd = BEFORE
        beta, per_ball, lasting = mean.copy(), 2.5, 0.01
        for _ in range(20):                                     # noise per ball and real differences that last, in turns with the fit
            w = 1 / (per_ball / balls + lasting)
            A = (X * w[:, None]).T @ X + np.diag(1 / sd ** 2)
            beta = np.linalg.solve(A, (X * w[:, None]).T @ y + mean / sd ** 2)
            e = (y - X @ beta) ** 2
            Z = np.column_stack([1 / balls, np.ones(len(d))]) * balls[:, None]
            per_ball, lasting = np.maximum(np.linalg.lstsq(Z, e * balls, rcond=None)[0], (0.5, 1e-4))
        numbers[role] = beta
    s = past[past["signed"]]
    X = np.column_stack([np.ones(len(s)), center(s, middle), s["kept"]])
    numbers["share"] = np.linalg.lstsq(X, s["share"].to_numpy(), rcond=None)[0]
    return numbers


def correct(x, numbers):
    """cape_impact's table with corrected bat_rate and bowl_rate, and the chance-of-playing share next to them."""
    out, m = x.copy(), center(x, numbers["middle"])
    share = np.clip(np.column_stack([np.ones(len(x)), m, x["kept"]]) @ numbers["share"], 0.05, 1.0)
    for role in ROLES:
        rate = np.column_stack([np.ones(len(x)), x[f"{role}_rate"], m, x["kept"]]) @ numbers[role]
        weak = pd.Series(rate).groupby(x["listed"].to_numpy()).transform(lambda r: r.quantile(WEAK)).to_numpy()
        rate = share * rate + (1 - share) * weak
        played = share * x[f"{role}_balls"].to_numpy()
        out[f"{role}_rate"] = rate - (rate * played).sum() / played.sum()
    return out.assign(playing_share=share)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("results", "impact", "snapshots", "balls", "engine", "out"):
        a.add_argument(f"--{n}", required=True)
    a.add_argument("--train", type=int, nargs="+", default=[2022, 2023, 2024])
    a.add_argument("--years", type=int, nargs="+", default=[2022, 2023, 2024, 2025, 2026, 2027])
    a = a.parse_args()
    sys.path.insert(0, a.engine)
    cape = importlib.import_module("cape")
    balls = pd.read_parquet(a.balls)
    balls["match_date"] = pd.to_datetime(balls["match_date"])
    rows, _ = read(a.results)
    tables = {y: pd.read_csv(Path(a.impact) / f"impact_{y}.csv") for y in a.years}
    known = {y: before(y, rows[rows["auction_year"] == y], tables[y]) for y in a.years}
    over = [y for y in a.years if y + 1 in CUTOFF]              # a season is over when there is a fit after it
    seen = {y: after(known[y], real_season(y, a.snapshots, balls, cape)) for y in over}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for y in a.years:
        past = [p for p in over if (p in a.train and p != y if y in a.train else p < y)]
        numbers = learn(pd.concat([seen[p] for p in past]))
        print(y, "learned from", past, {k: np.round(v, 3).tolist() for k, v in numbers.items()})
        new = correct(known[y], numbers).set_index("playerId")
        table = tables[y].drop_duplicates("playerId").set_index("playerId")
        for c in ("bat_rate", "bowl_rate"):
            table[c] = new[c].reindex(table.index).fillna(table[c])
        table["playing_share"] = new["playing_share"].reindex(table.index)
        table.reset_index().to_csv(out / f"impact_{y}.csv", index=False)
    pd.concat(seen.values()).to_pickle(out / "seen.pkl")


if __name__ == "__main__":
    main()
