"""
The rivals' highest bids.

    i = Phi(mu + sigma (sqrt(rho) A + sqrt(1 - rho) E)),     limit = F^-1(i), at most what the team can pay

A is shared by all teams for one player, E is each team's own. Both are drawn for the whole auction at
its start, so an unsold player who returns meets the same i, and two policies can be compared on the same draws.
"""

from dataclasses import dataclass

import torch


@dataclass
class Draws:
    mu: torch.Tensor        # (N,)
    sigma: torch.Tensor     # (N,)
    shared: torch.Tensor    # (N, P)
    own: torch.Tensor       # (N, P, K)

    @classmethod
    def sample(cls, n, players, teams, cfg, generator=None, device="cpu"):
        u = lambda *shape: torch.rand(shape, generator=generator, device=device)
        z = lambda *shape: torch.randn(shape, generator=generator, device=device)
        if cfg.main_case:
            mu, sigma = torch.zeros(n, device=device), torch.ones(n, device=device)
        else:
            (a, b), (c, d) = cfg.level, cfg.sigma
            mu, sigma = torch.special.ndtri(a + (b - a) * u(n)), c + (d - c) * u(n)
        return cls(mu, sigma, z(n, players), z(n, players, teams))

    def put(self, where, other):
        for n in ("mu", "sigma", "shared", "own"):
            getattr(self, n)[where] = getattr(other, n)

    def limits(self, curve, lot):
        """(N, K) the limit of every team, before the cap. Also of our own seat: what an ordinary bidder would do there."""
        rows = torch.arange(len(lot), device=lot.device)
        rho, own = curve.shared, self.own[rows, lot]
        x = rho.sqrt() * self.shared[rows, lot][:, None] + (1 - rho).sqrt() * own
        return curve.quantile(torch.special.ndtr(self.mu[:, None] + self.sigma[:, None] * x)), torch.special.ndtr(own)
