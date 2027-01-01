"""
Made-up auctions, for tests and for trying out the agent until the real inputs are plugged in.

Sizes, purses, base prices and the shape of the valuation curves are set close to the mini and mega auctions of
2022 to 2027, but no player is real. How closely valuations follow Impact (`agreement`) is a guess, and it decides
how many bargains there are, so a gain measured on these auctions says nothing about a real one.
"""

import torch

from squad_rl.impact import season_value
from squad_rl.scenario import FOR_SALE, Pool, Scenario
from squad_rl.valuation import TableValuation

BASES = ((30.0, 0.50), (50.0, 0.10), (75.0, 0.10), (100.0, 0.06), (150.0, 0.06), (200.0, 0.18))
KIND_SHARE = (0.19, 0.38, 0.32, 0.11)
SHAPE = {"mini": dict(lots=(125, 160), held=(13, 20), purse=(900.0, 5000.0), full=12500.0, level=-0.80, common=0.80, team=0.34, spread=1.75, rho=0.86, bar=(0.4, 0.75, 3.0)),
         "mega": dict(lots=(270, 300), held=(3, 6), purse=(4500.0, 9000.0), full=12000.0, level=-0.12, common=0.55, team=0.34, spread=1.12, rho=0.84, bar=(0.4, 0.75, 3.0))}


def _players(n, g):
    u, z = lambda *s: torch.rand(s, generator=g), lambda *s: torch.randn(s, generator=g)
    kind = torch.multinomial(torch.tensor(KIND_SHARE), n, replacement=True, generator=g)
    bats, bowls, allr, keeps = (kind == i for i in range(4))
    low = u(n) < 0.35                                                                   # bats down the order
    pace = u(n) < 0.6
    roles = torch.stack([keeps, (bats | keeps) & ~low, (bats | keeps | allr) & low, allr, (bowls | allr) & pace, (bowls | allr) & ~pace], 1)
    bat_balls = torch.where(bowls, 2.5, torch.where(allr, 9.0, torch.where(low, 10.0, 18.0))) * torch.exp(0.25 * z(n))
    bowl_balls = (torch.where(bowls, 20.0, torch.where(allr, 13.0, 0.0)) * torch.exp(0.15 * z(n))).clamp(max=24)
    bat_rate = torch.where(bowls, -0.25, torch.where(allr, -0.02, 0.0)) + 0.12 * z(n)
    bowl_rate = torch.where(bowls, 0.0, -0.03) + 0.10 * z(n)
    return dict(kind=kind, roles=roles, bat_balls=bat_balls, bowl_balls=bowl_balls, bat_rate=bat_rate, bowl_rate=bowl_rate * (bowl_balls > 0))


def auction(kind, seed, agreement=0.5):
    """One made-up auction and its valuation curves: Scenario, middle, spread, shared (P, K)."""
    g, c, K = torch.Generator().manual_seed(seed), SHAPE[kind], 10
    between = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(s, generator=g)
    lots = int(between(*c["lots"], 1))
    held = between(c["held"][0], c["held"][1] + 0.999, K).long()
    P = lots + int(held.sum())
    x = _players(P, g)
    value = season_value(x["bat_rate"], x["bat_balls"], x["bowl_rate"], x["bowl_balls"])
    standing = (value - value.mean()) / value.std()
    liked = agreement * standing + (1 - agreement ** 2) ** 0.5 * torch.randn(P, generator=g)    # what teams think of him
    prices, share = (torch.tensor(t) for t in zip(*BASES))
    base = prices[torch.searchsorted(share.cumsum(0)[:-1], torch.special.ndtr(0.6 * liked + 0.8 * torch.randn(P, generator=g)))]
    owner = torch.cat([torch.full((lots,), FOR_SALE), torch.repeat_interleave(torch.arange(K), held)])
    overseas = torch.rand(P, generator=g) < 0.37
    for t in range(K):                                                                          # no team starts above its overseas places
        mine = ((owner == t) & overseas).nonzero()[:, 0]
        overseas[mine[6 if kind == "mini" else 2:]] = False
    # Players teams kept are better than those for sale, and the best are called first more often.
    boost = torch.where(owner >= 0, 0.06, 0.0)
    x["bat_rate"] += boost * (x["bat_balls"] > 5)
    x["bowl_rate"] += boost * (x["bowl_balls"] > 5)
    middle = torch.log(base)[:, None] + c["level"] + c["common"] * liked[:, None] + c["team"] * torch.randn(P, K, generator=g)
    first = torch.argsort(-(liked[:lots] + 1.0 * torch.randn(lots, generator=g)))
    order = torch.cat([first, torch.arange(lots, P)])
    short = (18 - held).clamp(min=0)
    purse = torch.maximum(between(*c["purse"], K).div(5).round() * 5, 30.0 * short + 300)
    s = Scenario(base=base[order], overseas=overseas[order], owner=owner[order], purse=purse, full_purse=c["full"], mega=kind == "mega", bar=c["bar"],
                 name=f"{kind} {seed}", **{k: v[order] for k, v in x.items()})
    return s, middle[order], torch.full((P, K), c["spread"]), torch.full((P, K), c["rho"])


def make_pool(cfg, mini=8, mega=8, seed=0, agreement=0.5, device="cpu"):
    """A Pool of made-up auctions and the stand-in valuation for it."""
    made = [auction("mini", 1000 * seed + i, agreement) for i in range(mini)] + [auction("mega", 1000 * seed + 500 + i, agreement) for i in range(mega)]
    scenarios, middle, spread, shared = zip(*made)
    pool = Pool(scenarios, cfg.rules, cfg.score, device)
    return pool, TableValuation(pool, middle, spread, shared, need_weight=0.12, cover_weight=0.25)
