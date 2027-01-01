"""Our action: pass, base price only, or a bid at the q-th quantile of our own valuation."""

import torch

from squad_rl.rules import NO_BID

PASS, BASE, BID = 0, 1, 2


def highest_bid(sim, choice, q):
    """(N,) lakh. A quantile below the base price is a pass; the simulator cuts the rest to what we can pay."""
    wide = q[:, None].expand(-1, sim.pool.teams)
    h = sim.our(sim.curve.quantile(wide))
    return torch.where(choice == BID, h, torch.where(choice == BASE, sim.base, NO_BID))


def reading(choice, q, push=0.8):
    """Names for the results: 0 pass, 1 bargain, 2 target, 3 push. The cut-off is for reading only."""
    return torch.where(choice == BID, torch.where(q >= push, 3, 2), choice)
