"""
Real auctions from the valuation model's result tables: the first step of plugging in the real inputs.

Reads three files of the final results, which are not part of this repository:

    forecast_teams.csv              players, base prices, real purses and squads
    valuation_distributions.csv     the final curve of every team for every player
    learned_rule_numbers.csv        the numbers of the bar

Known gaps. The curves were worked out at the squads teams REALLY had at each player, so here they do not move
with the squads of the simulation; only purses, places and overseas places do. The files hold no Impact scores,
so `impact` has to be given before anything that uses the reward is run. The retained players are only counted.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from squad_rl.scenario import FOR_SALE, Pool, Scenario
from squad_rl.valuation import TableValuation

MEGA = {2018: True, 2022: True, 2025: True}
FULL_PURSE = {2022: 9000.0, 2023: 9500.0, 2024: 10000.0, 2025: 12000.0, 2026: 12500.0, 2027: 12500.0}
KIND = {"BATTER": 0, "BOWLER": 1, "ALL-ROUNDER": 2, "WICKETKEEPER": 3}
HELD = ("batters_bought", "bowlers_bought", "allrounders_bought", "wicketkeepers_bought")
IMPACT = ("bat_rate", "bat_balls", "bowl_rate", "bowl_balls")


def read(folder):
    folder = Path(folder)
    use = ["playerId", "playerName", "team", "role", "basePrice", "auctionPrice", "auction_year", "auction_order", "remaining_purse", "remaining_slots",
           "players_bought", "isPlayerOverseas", "winner", "overseas_bought", *HELD]
    teams = pd.read_csv(folder / "forecast_teams.csv", usecols=use)
    curves = pd.read_csv(folder / "valuation_distributions.csv").rename(columns={"auction": "auction_year", "place in the auction": "auction_order"})
    return teams.merge(curves, on=["auction_year", "auction_order", "team"], validate="1:1"), pd.read_csv(folder / "learned_rule_numbers.csv")


def auction(rows, rule, steps=None, impact=None):
    """One real auction. impact: a table by playerId with the columns IMPACT, or None for zeros."""
    year = int(rows["auction_year"].iloc[0])
    lots = rows.drop_duplicates("auction_order").sort_values("auction_order")
    first = rows.sort_values("auction_order").drop_duplicates("team").sort_values("team")
    names, L = list(first["team"]), len(lots)
    at = {o: i for i, o in enumerate(lots["auction_order"])}
    r, c = rows["auction_order"].map(at).to_numpy(), rows["team"].map({t: i for i, t in enumerate(names)}).to_numpy()

    def grid(column, log=False):
        x = np.full((L, len(names)), np.nan)
        x[r, c] = np.log(rows[column]) if log else rows[column]
        # A team that could not bid at the time has no curve; if it can here, it gets the average of the others.
        return np.where(np.isnan(x), np.nanmean(x, axis=1, keepdims=True), x)

    middle, spread = grid("final: middle", log=True), grid("final: spread")
    tau, own = grid("spread shared by all teams"), grid("spread of its own")
    kind, overseas, owner = [KIND[x] for x in lots["role"]], list(lots["isPlayerOverseas"].astype(bool)), [FOR_SALE] * L
    for t, (_, f) in enumerate(first.iterrows()):                       # the players a team kept, as many as it had
        abroad = int(f["overseas_bought"])
        have = [k for k, n in enumerate(HELD) for _ in range(int(f[n]))]
        have += [0] * (int(f["players_bought"]) - len(have))
        kind += have[: int(f["players_bought"])]
        overseas += [i < abroad for i in range(int(f["players_bought"]))]
        owner += [t] * int(f["players_bought"])
    kind, P = torch.tensor(kind), len(kind)
    roles = torch.stack([kind == 3, kind == 0, torch.zeros(P, dtype=torch.bool), kind == 2, kind == 1, torch.zeros(P, dtype=torch.bool)], 1)
    numbers = {n: torch.zeros(P) for n in IMPACT}
    if impact is not None:
        found = impact.reindex(lots["playerId"])
        if found[list(IMPACT)].isna().any(axis=None):
            raise ValueError(f"{year}: no Impact for {int(found.isna().any(axis=1).sum())} players")
        for n in IMPACT:
            numbers[n][:L] = torch.tensor(found[n].to_numpy(np.float32))
    bar = tuple(rule.loc[rule["auction"] == year, ["theta_0", "gamma", "eta"]].mean())
    f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    pad = lambda x, fill: torch.cat([f32(x), torch.full((P - L, len(names)), fill)])
    extra = {} if steps is None else {"steps": steps}
    s = Scenario(base=torch.cat([f32(lots["basePrice"]), torch.ones(P - L)]), overseas=torch.tensor(overseas), kind=kind, roles=roles, owner=torch.tensor(owner),
                 purse=f32(first["remaining_purse"]), full_purse=FULL_PURSE[year], mega=MEGA.get(year, False), bar=bar, name=str(year),
                 player_names=list(lots["playerName"]), **numbers, **extra)
    return s, pad(middle, 0.0), pad(spread, 1.0), pad(tau ** 2 / (tau ** 2 + own ** 2), 0.5)


def load(folder, cfg, years=(2022, 2023, 2024, 2025, 2026, 2027), steps=None, impact=None):
    """Pool, valuation, and the real outcome (auction_year, auction_order, paid in lakh or nan, base). steps: {year: bands}."""
    rows, rule = read(folder)
    rows = rows[rows["auction_year"].isin(years)]
    made = [auction(g, rule, (steps or {}).get(y), impact) for y, g in rows.groupby("auction_year")]
    scenarios, middle, spread, shared = zip(*made)
    pool = Pool(scenarios, cfg.rules, cfg.score)
    real = rows.drop_duplicates(["auction_year", "auction_order"]).sort_values(["auction_year", "auction_order"])
    real = real[["auction_year", "auction_order", "basePrice"]].assign(paid=real["auctionPrice"].where(rows.groupby(["auction_year", "auction_order"])["winner"].transform("any").loc[real.index]))
    return pool, TableValuation(pool, middle, spread, shared), real


def bid_steps(path):
    """{season: bands} from the table of bid steps."""
    return {int(y): tuple(zip(g["from_lakh"].astype(float), g["increment_lakh"].astype(float))) for y, g in pd.read_csv(path).sort_values("from_lakh").groupby("season")}
