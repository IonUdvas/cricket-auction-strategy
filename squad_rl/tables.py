"""
Real auctions from the valuation model's result tables: the first step of plugging in the real inputs.

Reads three files of the final results, which are not part of this repository:

    forecast_teams.csv              players, base prices, real purses and squads
    valuation_distributions.csv     the final curve of every team for every player
    learned_rule_numbers.csv        the numbers of the bar

Known gaps. The curves were worked out at the squads teams REALLY had at each player, so here they do not move
with the squads of the simulation; only purses, places and overseas places do. The files hold no Impact scores,
so the tables of cape_impact.py have to be given before anything that uses the reward is run. Without them the
retained players are only counted.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from squad_rl.scenario import FOR_SALE, ROLES, Pool, Scenario
from squad_rl.valuation import TableValuation

MEGA = {2018: True, 2022: True, 2025: True}
FULL_PURSE = {2022: 9000.0, 2023: 9500.0, 2024: 10000.0, 2025: 12000.0, 2026: 12500.0, 2027: 13000.0}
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


def players_of(year, lots, first, impact):
    """The players for sale in the order called, then those each team kept, from the table cape_impact.py writes."""
    x = impact.drop_duplicates("playerId").set_index("playerId")
    missing = [n for i, n in zip(lots["playerId"], lots["playerName"]) if i not in x.index]
    if missing:
        raise ValueError(f"{year}: no row of Impact for {missing[:5]}")
    held = x[x["status"].isin(("retained", "traded", "drafted")) & ~x.index.isin(lots["playerId"])]
    count, real = held.groupby("team").size(), first.set_index("team")["players_bought"]
    if not (count.reindex(real.index).fillna(0) == real).all():
        raise ValueError(f"{year}: kept players do not match the squads: {count.to_dict()} and {real.to_dict()}")
    return pd.concat([x.loc[lots["playerId"]].assign(held=False), held.sort_values("team").assign(held=True)])


def auction(rows, rule, steps=None, impact=None):
    """One real auction. impact: the table of cape_impact.py for this auction, or None to run without the reward."""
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
    if impact is None:                                                  # only how many players of each kind a team kept
        kind, overseas, owner = [KIND[x] for x in lots["role"]], list(lots["isPlayerOverseas"].astype(bool)), [FOR_SALE] * L
        for t, (_, f) in enumerate(first.iterrows()):
            have = [k for k, n in enumerate(HELD) for _ in range(int(f[n]))]
            have = (have + [0] * int(f["players_bought"]))[: int(f["players_bought"])]
            kind, owner = kind + have, owner + [t] * len(have)
            overseas += [i < int(f["overseas_bought"]) for i in range(len(have))]
        kind, P = torch.tensor(kind), len(kind)
        roles = torch.stack([kind == 3, kind == 0, torch.zeros(P, dtype=torch.bool), kind == 2, kind == 1, torch.zeros(P, dtype=torch.bool)], 1)
        numbers, who = {n: torch.zeros(P) for n in IMPACT}, list(lots["playerName"])
    else:
        x = players_of(year, lots, first, impact)
        kind, overseas, P = torch.tensor(x["listed"].to_numpy()), x["overseas"].tolist(), len(x)
        owner = [names.index(t) if h else FOR_SALE for t, h in zip(x["team"], x["held"])]
        roles = torch.tensor(x[[f"backup {r}" for r in ROLES]].to_numpy(bool))
        numbers = {n: torch.tensor(x[n].to_numpy(np.float32)) for n in IMPACT}
        who = list(x["playerName"])
    bar = tuple(rule.loc[rule["auction"] == year, ["theta_0", "gamma", "eta"]].mean())
    f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    pad = lambda x, fill: torch.cat([f32(x), torch.full((P - L, len(names)), fill)])
    extra = {} if steps is None else {"steps": steps}
    s = Scenario(base=torch.cat([f32(lots["basePrice"]), torch.ones(P - L)]), overseas=torch.tensor(overseas), kind=kind, roles=roles, owner=torch.tensor(owner),
                 purse=f32(first["remaining_purse"]), full_purse=FULL_PURSE[year], mega=MEGA.get(year, False), bar=bar, name=str(year),
                 player_names=who, **numbers, **extra)
    return s, pad(middle, 0.0), pad(spread, 1.0), pad(tau ** 2 / (tau ** 2 + own ** 2), 0.5)


def load(folder, cfg, years=(2022, 2023, 2024, 2025, 2026, 2027), steps=None, impact=None, copies=0, seed=0):
    """
    Pool, valuation, and the real outcome (auction_year, auction_order, paid in lakh or nan, base).
    steps: {year: bands}. impact: the folder with impact_<year>.csv. copies: this many varied copies of each auction
    instead of the auction itself, to train on (`varied`).
    """
    rows, rule = read(folder)
    rows = rows[rows["auction_year"].isin(years)]
    tables = {y: None if impact is None else pd.read_csv(Path(impact) / f"impact_{y}.csv") for y in years}
    made = [auction(g, rule, (steps or {}).get(y), tables[y]) for y, g in rows.groupby("auction_year")]
    if copies:
        g = torch.Generator().manual_seed(seed)
        made = [varied(*m, g) for m in made for _ in range(copies)]
    scenarios, middle, spread, shared = zip(*made)
    pool = Pool(scenarios, cfg.rules, cfg.score)
    real = rows.drop_duplicates(["auction_year", "auction_order"]).sort_values(["auction_year", "auction_order"])
    real = real[["auction_year", "auction_order", "basePrice"]].assign(paid=real["auctionPrice"].where(rows.groupby(["auction_year", "auction_order"])["winner"].transform("any").loc[real.index]))
    return pool, TableValuation(pool, middle, spread, shared), real


def varied(s, middle, spread, shared, g, drop=0.1, places=15.0, mix=0.5, level=0.015, price=0.2, purse=0.15):
    """
    A training copy of a real auction that is like it but not it, so that the agent cannot learn single players by heart:
    a tenth of the players for sale left out, the order shaken by about `places`, and noise on Impact, curves and purses.

    The noise on Impact keeps its spread: a share `mix` of a player's distance from the average is his own luck instead, within his kind. Noise
    added on top would fill the training auctions with stars that real ones do not have. Each copy also has its own level and
    spread of Impact, so that the agent learns who is better than whom and not which number is good.
    """
    P, K, L = len(s.base), len(s.purse), int((s.owner == FOR_SALE).sum())
    z = lambda *shape: torch.randn(shape, generator=g)
    keep = torch.rand(L, generator=g) >= drop
    order = torch.argsort(torch.arange(L) + places * z(L))
    at = torch.cat([order[keep[order]], torch.arange(L, P)])
    new = {n: getattr(s, n)[at] for n in ("base", "overseas", "kind", "roles", "owner", *IMPACT)}
    for n in ("bat", "bowl"):
        x, w = new[f"{n}_rate"], new[f"{n}_balls"]              # by balls: a rate over few balls is wild and hardly counts
        mean, sd = torch.zeros_like(x), torch.zeros_like(x)
        for k in new["kind"].unique():
            m = new["kind"] == k
            mean[m] = (x[m] * w[m]).sum() / w[m].sum().clamp(min=1e-6)
            sd[m] = ((x[m] - mean[m]) ** 2 * w[m]).sum().div(w[m].sum().clamp(min=1e-6)).sqrt()
        own = (1 - mix ** 2) ** 0.5 * (x - mean) + mix * sd * z(len(at))
        new[f"{n}_rate"] = mean + level * z(1) + torch.exp(0.15 * z(1)) * own
        new[f"{n}_balls"] = (new[f"{n}_balls"] * torch.exp(0.15 * z(len(at)))).clamp(max=24 if n == "bowl" else 60)
    out = Scenario(**new, purse=(s.purse * torch.exp(purse * z(K))).clamp(max=s.full_purse), full_purse=s.full_purse, mega=s.mega, bar=s.bar, steps=s.steps, name=f"{s.name} varied")
    return out, middle[at] + price * z(len(at), 1) + price * z(len(at), K), spread[at], shared[at]


def bid_steps(path):
    """{season: bands} from the table of bid steps."""
    return {int(y): tuple(zip(g["from_lakh"].astype(float), g["increment_lakh"].astype(float))) for y, g in pd.read_csv(path).sort_values("from_lakh").groupby("season")}
