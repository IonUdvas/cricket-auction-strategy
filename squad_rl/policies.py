"""Bidders that do not learn. A policy is anything with `bid(sim)` -> (N,) lakh."""

import torch

from squad_rl.actions import BASE, BID, PASS, highest_bid


class Ordinary:
    """Our seat bids as an ordinary rival would there, with the same draws: the main comparison."""

    def bid(self, sim):
        return sim.our(sim.limits)


class FixedQuantile:
    """Always the q-th quantile of our own valuation."""

    def __init__(self, q=0.5):
        self.q = q

    def bid(self, sim):
        n = torch.full_like(sim.base, self.q)
        return highest_bid(sim, torch.full_like(sim.lot, BID), n)


class ImpactRule:
    """
    A rule of thumb that reads Impact: a high bid for a player who would improve our first 12 and is among the
    best of his auction, a middle bid if he only improves it, the base price while we are short of 18 players.
    """

    def __init__(self, high=0.85, middle=0.5, top=0.25):
        self.high, self.middle, self.top, self.cut = high, middle, top, None

    def bid(self, sim):
        if self.cut is None or self.cut[0] is not sim.pool:
            v = torch.where(sim.pool.for_sale, sim.pool.value, torch.nan)
            self.cut = sim.pool, torch.nanquantile(v, 1 - self.top, dim=1)
        v = sim.pool.value[sim.scenario, sim.lot]
        better, best = v > sim.our(sim.front).amin(1), v >= self.cut[1][sim.scenario]
        short = sim.our(sim.size) < sim.cfg.rules.min_squad
        choice = torch.where(better, BID, torch.where(short, BASE, PASS))
        return highest_bid(sim, choice, torch.where(best, self.high, self.middle))
