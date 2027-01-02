"""
Bidders at real prices: what each would have bought in the real auction, with no valuation used for the prices.

    python -m squad_rl.real_prices --results ... --steps ... --impact <folder> --agents run1/agent.pt ...

Our seat takes the place of each of the ten teams in turn. To get a player it has to go above what he really cost; if it does not,
he goes to the team that bought him, at his real price. Players nobody bought can be had at their base price. The other teams do not react
when we take somebody from them, and our own bids still come from our valuation curve.

Scored with the Impact in --score (the same folder as --impact if left out), as known before the season.
"""

import argparse

import numpy as np
import pandas as pd
import torch

from squad_rl.agent import Learned
from squad_rl.build import build
from squad_rl.config import load as load_config
from squad_rl.evaluate import play, summary
from squad_rl.policies import FixedQuantile, ImpactRule, Ordinary
from squad_rl.rivals import Draws
from squad_rl.simulator import Simulator
from squad_rl.tables import bid_steps, load, read
from squad_rl.train import load_agent



class RealBids:
    """In place of rivals.Draws: the buyer goes up to the real price, and one more team to just below it."""

    def __init__(self, draws, paid, buyer, base):
        self.draws, self.paid, self.buyer, self.base, self.sim = draws, paid, buyer, base, None
        self.mu, self.sigma = draws.mu, draws.sigma

    def limits(self, curve, lot):
        ordinary, tie = self.draws.limits(curve, lot)
        rows, teams = torch.arange(len(lot)), torch.arange(ordinary.shape[1])[None]
        buyer, paid, sim = self.buyer[lot], self.paid[lot], self.sim
        sold, above_base = buyer >= 0, paid > self.base[lot] * 1.001
        out = torch.zeros_like(ordinary)
        other = sim.can_bid & (teams != buyer[:, None]) & (teams != sim.seat[:, None])
        second = (other * (1 + sim.purse)).argmax(1)            # anybody who can pay: only his bid matters
        fight = sold & above_base
        out[rows[fight], second[fight]] = paid[fight] * 0.999
        out[rows[sold], buyer[sold]] = paid[sold]
        return out, tie


def real_sales(rows, real, pool):
    """(P,) price in lakh and buyer (-1: nobody) of every player of one auction."""
    names, P, L = sorted(rows["team"].unique()), pool.num_players, int(pool.num_lots[0])
    paid, buyer = torch.zeros(P), torch.full((P,), -1)
    paid[:L] = torch.tensor(real["paid"].fillna(0).to_numpy(np.float32))
    won = rows[rows["winner"].astype(float) > 0].set_index("auction_order")["team"]
    for i, order in enumerate(sorted(rows["auction_order"].unique())):
        if order in won.index:
            buyer[i] = names.index(won[order])
    return paid, buyer


def compare_year(year, cfg, a):
    steps = bid_steps(a.steps)
    pool, valuation, real = load(a.results, cfg, (year,), steps, a.impact)
    pool, valuation, observer, _ = build(cfg, pool, valuation)
    judge, judged_valuation, _ = load(a.results, cfg, (year,), steps, a.score or a.impact)
    reward = build(cfg, judge, judged_valuation)[3]
    rows = read(a.results)[0]
    paid, buyer = real_sales(rows[rows["auction_year"] == year], real, pool)
    policies = {"real teams": Ordinary(), "always q = 0.7": FixedQuantile(0.7), "Impact rule": ImpactRule()}
    for i, path in enumerate(a.agents):
        agent, reward.scale, unit = load_agent(path, cfg, observer.widths)
        policies[f"agent, run {i + 1}"] = (agent, unit)
    seats, out = torch.arange(pool.teams), []
    for name, policy in policies.items():
        if isinstance(policy, tuple):
            observer.unit = policy[1]
            policy = Learned(policy[0], observer.bind(valuation))
        draws = Draws.sample(pool.teams, pool.num_players, pool.teams, cfg.rivals, torch.Generator().manual_seed(1))
        bids, sim = RealBids(draws, paid, buyer, pool.base[0]), Simulator(pool, valuation, cfg)
        bids.sim = sim
        end = play(sim, policy, torch.zeros_like(seats), seats, bids)
        x = summary(end, reward)
        ours = (end["owner"] == seats[:, None]) & (end["price"] > 0)
        out.append(dict(year=year, policy=name, D=float(x["D"].mean()), ours=float(x["ours"].mean()), incomplete=float(x["incomplete"].mean()), bought=float(ours.sum(1).float().mean()),
                        unsold=float((ours & (buyer < 0)).sum() / ours.sum()), crore=float((end["price"] * ours).sum(1).mean() / 100)))
    return pd.DataFrame(out)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("results", "steps", "impact"):
        a.add_argument(f"--{n}", required=True)
    a.add_argument("--score")
    a.add_argument("--agents", nargs="+", default=[])
    a.add_argument("--years", type=int, nargs="+", default=[2025, 2026, 2027])
    a.add_argument("--config")
    a = a.parse_args()
    cfg = load_config(a.config)
    cfg.rivals.main_case = True
    print(pd.concat([compare_year(y, cfg, a) for y in a.years]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
