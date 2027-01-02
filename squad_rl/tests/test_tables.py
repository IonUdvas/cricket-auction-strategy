"""Training copies of a real auction: like it, but not it."""

from dataclasses import replace

import torch

from squad_rl.tables import varied


def test_copies_keep_the_spread_of_impact(parts):
    pool = parts[1]
    s = pool.scenarios[0]
    P, K = len(s.base), len(s.purse)
    s = replace(s, bowl_balls=torch.where(s.kind == 0, 0.0, s.bowl_balls))              # batters who never bowl
    table = torch.zeros(P, K)
    g = torch.Generator().manual_seed(0)
    copies = [varied(s, table, table + 1, table + 0.5, g, drop=0.0)[0] for _ in range(200)]
    value = lambda x: x.bat_rate * x.bat_balls
    spread = torch.stack([value(c).std() for c in copies]).mean()
    assert 0.85 < spread / value(s).std() < 1.2
    assert all(torch.isfinite(c.bowl_rate).all() for c in copies)
    assert not torch.equal(copies[0].bat_rate, copies[1].bat_rate)
