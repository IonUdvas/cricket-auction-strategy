"""
Whole auctions, many at once.

    sim.start(scenario, seat, draws)     N auctions, `seat` is our team in each
    while not sim.done.all():
        sim.step(bid)                    (N,) our highest bid for the player called, NO_BID to pass

One call of `step` sells (or fails to sell) one player in every auction that is still running. Unsold
players come back in further rounds, until every squad is full or a whole round passes with no sale.
The simulator knows nothing of the reward or the agent.
"""

import torch

from squad_rl.rivals import Draws
from squad_rl.rules import NO_BID, bid_step, fight_bar, most_it_can_pay, resolve
from squad_rl.scenario import FOR_SALE

PLACES_IN_FRONT = 12        # the best players of each team, kept as a quick measure of its strength


class Simulator:
    PER_AUCTION = ("scenario", "seat", "owner", "price", "purse", "size", "overseas", "kinds", "roles", "front",
                   "round", "at", "sales", "done", "lot", "drained", "fights", "at_base")

    def __init__(self, pool, valuation, cfg):
        self.pool, self.valuation, self.cfg = pool, valuation, cfg
        self.weak = pool.weak_kind
        self.weak_value = cfg.score.matches * (self.weak[..., 0] * self.weak[..., 1] + self.weak[..., 2] * self.weak[..., 3]).mean(1)

    # ---- start --------------------------------------------------------

    def _fresh(self, scenario, seat):
        p, n, d = self.pool, len(scenario), self.pool.device
        zero = lambda: torch.zeros(n, device=d)
        owner = p.owner[scenario].clone()
        front = self.weak_value[scenario][:, None, None].repeat(1, p.teams, PLACES_IN_FRONT)
        mine = owner[:, None] == torch.arange(p.teams, device=d)[None, :, None]
        best = torch.where(mine, p.value[scenario][:, None], -torch.inf).topk(PLACES_IN_FRONT, dim=2).values
        return dict(scenario=scenario, seat=seat, owner=owner, price=torch.zeros(owner.shape, device=d),
                    purse=p.purse[scenario].clone(), size=p.start_size[scenario].clone(), overseas=p.start_overseas[scenario].clone(),
                    kinds=p.start_kinds[scenario].clone(), roles=p.start_roles[scenario].clone(),
                    front=torch.cat([best, front], 2).topk(PLACES_IN_FRONT, dim=2).values,
                    round=zero(), at=torch.full((n,), -1, device=d), sales=zero(), done=torch.zeros(n, dtype=torch.bool, device=d),
                    lot=torch.zeros(n, dtype=torch.long, device=d), drained=zero(), fights=zero(), at_base=zero())

    def start(self, scenario, seat, draws):
        for name, x in self._fresh(scenario, seat).items():
            setattr(self, name, x)
        self.rows, self.draws = torch.arange(len(scenario), device=self.pool.device), draws
        self._call()
        return self

    def restart(self, where, scenario, seat, generator=None):
        """New auctions in the places `where` (indices), with new draws."""
        for name, x in self._fresh(scenario, seat).items():
            getattr(self, name)[where] = x
        self.draws.put(where, Draws.sample(len(where), self.pool.num_players, self.pool.teams, self.cfg.rivals, generator, self.pool.device))
        self._call()

    # ---- the player called ---------------------------------------------

    def _call(self):
        """Who comes next, what every team can pay, and how far each would go."""
        p = self.pool
        places = torch.arange(p.num_players, device=p.device)
        waiting = self.owner == FOR_SALE
        ahead = waiting & (places > self.at[:, None])
        over = ~ahead.any(1)                                    # the round is over
        full = (self.size >= self.cfg.rules.max_squad).all(1)
        self.done = self.done | full | (over & ((self.sales == 0) | ~waiting.any(1)))
        again = over & ~self.done
        self.round = self.round + again
        self.sales = torch.where(again, 0.0, self.sales)
        self.at = torch.where(again, -1, self.at)               # so that `_call` can be repeated without moving on
        self.lot = torch.where(over[:, None], waiting, ahead).int().argmax(1)
        s = self.scenario
        self.base = torch.where(self.done, 1.0, p.base[s, self.lot])
        self.abroad = p.overseas[s, self.lot]
        self.cap = most_it_can_pay(self.purse, self.size, p.lowest_base[s], self.cfg.rules.min_squad)
        self.can_bid = ((self.size < self.cfg.rules.max_squad) & (self.cap >= self.base[:, None] * (1 - 1e-6)) & ~self.done[:, None]
                        & (~self.abroad[:, None] | (self.overseas < self.cfg.rules.max_overseas)))
        self.share_over = torch.where(self.round > 0, 1.0, self.lot / p.num_lots[s])
        if self.cfg.rules.fight_rule == "bar":
            step = bid_step(self.base, p.step_from[s], p.step_size[s])
            self.bar = fight_bar(self.base, self.share_over, p.bar[s], step)
        else:
            self.bar = self.base
        self.curve = self.valuation.curve(self, self.lot)
        limits, self.tie = self.draws.limits(self.curve, self.lot)
        self.limits = torch.where(self.can_bid, torch.minimum(limits, self.cap), NO_BID)         # hidden from the agent

    def our(self, x):
        return x[self.rows, self.seat]

    # ---- one sale -------------------------------------------------------

    def step(self, bid):
        """bid: (N,) lakh. It is cut to what we can pay; below the base price, or without a place, it is a pass."""
        p, s, rows = self.pool, self.scenario, self.rows
        bids = self.limits.clone()
        bids[rows, self.seat] = torch.where(self.our(self.can_bid), torch.minimum(bid, self.our(self.cap)), NO_BID)
        bands = p.step_from[s], p.step_size[s]
        sold, winner, price, fight = resolve(bids, self.base, self.bar, *bands, self.tie)
        without = bids.clone()
        without[rows, self.seat] = NO_BID
        _, _, price_without, _ = resolve(without, self.base, self.bar, *bands, self.tie)
        sold = sold & ~self.done

        r, w, k = rows[sold], winner[sold], self.lot[sold]
        sc = s[sold]
        self.owner[r, k], self.price[r, k] = w, price[sold]
        self.purse[r, w] -= price[sold]
        self.size[r, w] += 1
        self.overseas[r, w] += p.overseas[sc, k].float()
        self.kinds[r, w, p.kind[sc, k]] += 1
        self.roles[r, w] += p.roles[sc, k].float()
        front = self.front[r, w]
        last = front.argmin(1)
        front[torch.arange(len(r), device=r.device), last] = torch.maximum(front.amin(1), p.value[sc, k])
        self.front[r, w] = front
        self.sales = self.sales + sold
        self.fights = self.fights + (fight & sold)
        self.at_base = self.at_base + (sold & (price <= self.base * (1 + 1e-6)))
        self.drained = self.drained + torch.where(sold & (winner != self.seat), price - price_without, 0.0)
        self.at = torch.where(self.done, self.at, self.lot)
        self._call()
        self.last = dict(sold=sold, winner=winner, price=price, fight=fight)
        return self.last

    def to_dict(self):
        """The final state of the auctions, cloned."""
        return {n: getattr(self, n).clone() for n in self.PER_AUCTION}
