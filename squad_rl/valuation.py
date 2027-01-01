"""
How high each team would go for the player called: the interface to the valuation model.

The simulator only needs an object with two methods:

    curve(state, lot)      a Curve for N auctions and K teams, given every team's squad and purse now
    typical_price()        (S, P) a rough price in lakh of every player, which tells the agent what is
                           still to come

and a Curve only needs `quantile(u)`, `chance(price)` and `shared`. The curves are the FINAL ones of the
valuation model, after the push of a fight, so the simulator adds no push of its own.
"""

from typing import Protocol

import torch


class Curve(Protocol):
    shared: torch.Tensor                                        # (N, K) rho, the part of the spread all teams share

    def quantile(self, u: torch.Tensor) -> torch.Tensor: ...    # (N, K) -> lakh
    def chance(self, price: torch.Tensor) -> torch.Tensor: ...  # (N, K) chance that the team goes to this price


class Valuation(Protocol):
    def curve(self, state, lot: torch.Tensor) -> Curve: ...
    def typical_price(self) -> torch.Tensor: ...


class LogNormalCurve:
    def __init__(self, middle, spread, shared):
        self.middle, self.spread, self.shared = middle, spread, shared      # of log(price in lakh)

    def quantile(self, u):
        return torch.exp(self.middle + self.spread * torch.special.ndtri(u.clamp(1e-6, 1 - 1e-6)))

    def chance(self, price):
        return torch.special.ndtr((self.middle - torch.log(price)) / self.spread)


class TableValuation:
    """
    One log-normal per player and team, (S, P, K), plus an effect of the squad a team holds by then:

        middle + need_weight * (players of his role it is short of, at most 3) - cover_weight * (players beyond target)

    With both weights at 0 a curve never changes, and a purchase acts only through the purse, the places
    and the overseas places. This is the stand-in for the valuation model, and also reads its exported curves.
    """

    TARGETS = (2.0, 7.0, 3.0, 5.0, 6.0, 5.0)        # players a squad wants in each of scenario.ROLES

    def __init__(self, pool, middle, spread, shared, need_weight=0.0, cover_weight=0.0):
        P, d = pool.num_players, pool.device

        def stack(tables, fill):
            out = torch.full((pool.size, P, pool.teams), fill, device=d)
            for s, t in enumerate(tables):
                out[s, : len(t)] = t.to(d)
            return out

        self.pool = pool
        self.middle, self.spread, self.shared = stack(middle, 0.0), stack(spread, 1.0), stack(shared, 0.5)
        self.need, self.cover = need_weight, cover_weight
        self.targets = torch.tensor(self.TARGETS, device=d)

    def curve(self, state, lot):
        s = state.scenario
        middle = self.middle[s, lot]
        if self.need or self.cover:
            gap = self.targets - state.roles                                                    # (N, K, 6)
            can = self.pool.roles[s, lot][:, None].float()                                      # (N, 1, 6)
            need = (gap.clamp(0, 3) * can).amax(2)
            over = torch.where(can > 0, (-gap).clamp(min=0), torch.inf).amin(2)
            over = torch.where(torch.isfinite(over), over, 0.0)
            middle = middle + self.need * need - self.cover * over
        return LogNormalCurve(middle, self.spread[s, lot], self.shared[s, lot])

    def typical_price(self):
        second = torch.exp(self.middle.topk(2, dim=2).values[..., 1])
        return torch.maximum(second, self.pool.base) * self.pool.for_sale
