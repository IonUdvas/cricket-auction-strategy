"""
What the agent sees before each bid: ourselves and the nine rivals, the player called, what is left, and
the auction. Money is a share of the season's purse. No names, and nothing about the rivals' hidden limits:
those go into `hidden`, which only the critic reads, and only in training.
"""

import torch

from squad_rl.scenario import FOR_SALE, KINDS, ROLES

QUANTILES = (0.25, 0.5, 0.75, 0.9)


class Observer:
    def __init__(self, pool, rules, score):
        self.pool, self.rules, self.score = pool, rules, score
        self.unit = pool.value[pool.owner != -2].std().clamp(min=1e-6)

    def _good(self):
        """(S, P) whether a player for sale is among the best quarter of his auction."""
        v = torch.where(self.pool.for_sale, self.pool.value, torch.nan)
        return self.pool.for_sale & (self.pool.value >= torch.nanquantile(v, 0.75, dim=1)[:, None])

    def bind(self, valuation):
        """Needs the valuation's rough prices once, for what is still to come."""
        r = self.pool.roles.float() * self.pool.for_sale[..., None]
        v, good = self.pool.value / self.unit, self._good()
        cost = (valuation.typical_price() / self.pool.full_purse[:, None])[..., None]
        self.left = torch.cat([r / 20, r * v[..., None].clamp(min=0) / 20, r * good[..., None] / 5, r * cost,
                               self.pool.for_sale[..., None] / 100.0, (self.pool.for_sale & self.pool.overseas)[..., None] / 50.0], 2)
        return self

    def __call__(self, sim):
        p, s, k, rows = self.pool, sim.scenario, sim.lot, sim.rows
        full = p.full_purse[s]
        K = p.teams
        v = p.value[s, k] / self.unit
        front = sim.front / self.unit
        gap = lambda need, have: (need - have).clamp(min=0) / need
        kinds = sim.kinds
        prices = torch.stack([torch.log1p(sim.curve.quantile(torch.full_like(sim.cap, q)) / full[:, None] * 100) for q in QUANTILES], 2)
        gain = (v[:, None] - front.amin(2)).clamp(min=0)
        team = torch.cat([
            torch.stack([sim.purse / full[:, None], sim.cap / full[:, None], sim.size / 25, gap(self.rules.min_squad, sim.size),
                         1 - sim.overseas / self.rules.max_overseas, sim.can_bid.float(),
                         front.mean(2), front.amin(2), gain,
                         gap(self.score.min_bowl, kinds[..., 1] + kinds[..., 2]), gap(self.score.min_bat, kinds[..., 0] + kinds[..., 2] + kinds[..., 3]),
                         gap(self.score.min_keeper, kinds[..., 3]),
                         sim.curve.chance(sim.base[:, None].expand(-1, K)), sim.curve.chance(sim.bar[:, None].expand(-1, K))], 2),
            sim.roles / 5, prices], 2)
        kind = torch.nn.functional.one_hot(p.kind[s, k], len(KINDS)).float()
        player = torch.cat([torch.stack([torch.log1p(sim.base / full * 100), sim.abroad.float(), v,
                                         p.bat_rate[s, k] * p.bat_balls[s, k] * self.score.matches / self.unit,
                                         p.bowl_rate[s, k] * p.bowl_balls[s, k] * self.score.matches / self.unit], 1),
                            p.roles[s, k].float(), kind], 1)
        waiting = (sim.owner == FOR_SALE)
        waiting = waiting.scatter(1, k[:, None], False).float()
        later = waiting * (torch.arange(p.num_players, device=p.device)[None] > k[:, None])
        left = torch.bmm(torch.stack([waiting, later], 1), self.left[s]).flatten(1)
        stage = torch.stack([p.mega[s].float(), sim.share_over, (sim.round > 0).float(), (sim.round / 5).clamp(max=1)], 1)

        ours = team[rows, sim.seat]
        others = torch.ones(len(rows), K, dtype=torch.bool, device=p.device).scatter(1, sim.seat[:, None], False)
        rivals = team[others].view(len(rows), K - 1, -1)
        limits = torch.where(sim.can_bid, torch.log1p(sim.limits.clamp(min=0) / full[:, None] * 100), -1.0)[others].view(len(rows), K - 1)
        strongest = limits.sort(1, descending=True).values[:, :3]
        hidden = torch.cat([strongest, sim.draws.mu[:, None], sim.draws.sigma[:, None]], 1)
        return dict(ours=ours, rivals=rivals, rest=torch.cat([player, left, stage], 1), hidden=hidden)

    @property
    def widths(self):
        player = 5 + len(ROLES) + len(KINDS)
        return dict(team=14 + len(ROLES) + len(QUANTILES), rest=player + 2 * (4 * len(ROLES) + 2) + 4, hidden=5)
