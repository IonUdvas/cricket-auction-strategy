"""
One number at the end of an auction.

    D = I_0 - kappa (1 / beta) log(mean_j exp(beta I_j))        over the nine rivals
    R = D if our squad is complete, else -(M + M / 18 m)

m is the smallest number of players that would complete it: 18 players and a 12 that meets the rules.
"""

from dataclasses import dataclass

import torch

from squad_rl.squad_score import SquadScore, squads_of


@dataclass
class Scale:
    beta: float
    penalty: float


class Reward:
    def __init__(self, pool, cfg, scale=None):
        self.pool, self.cfg, self.score, self.scale = pool, cfg, SquadScore(cfg.score, pool.device), scale

    def squads(self, scenario, owner, chunk=256):
        """impact, fillers and size (N, K); plays and backup (N, K, 25) with the players' numbers in `index`."""
        out = []
        for s, o in zip(scenario.split(chunk), owner.split(chunk)):
            q = squads_of(self.pool, s, o, self.cfg.rules.max_squad)
            at = s.repeat_interleave(self.pool.teams)
            r = self.score(q, self.pool.weak_kind[at], self.pool.weak_role[at])
            out.append({**r, "size": q["member"].sum(1).float(), "index": q["index"], "member": q["member"]})
        return {k: torch.cat([x[k] for x in out]).unflatten(0, (len(scenario), self.pool.teams)) for k in out[0]}

    def soft_maximum(self, impact, seat, beta):
        others = torch.ones_like(impact, dtype=torch.bool).scatter(1, seat[:, None], False)
        x = torch.where(others, beta * impact, -torch.inf)
        return (torch.logsumexp(x, 1) - torch.log(others.sum(1).float())) / beta

    def parts(self, scenario, seat, owner, beta):
        q = self.squads(scenario, owner)
        rows = torch.arange(len(seat), device=seat.device)
        ours = q["impact"][rows, seat]
        missing = torch.maximum((self.cfg.rules.min_squad - q["size"][rows, seat]).clamp(min=0), q["fillers"][rows, seat])
        return q, ours, self.soft_maximum(q["impact"], seat, beta), missing

    def __call__(self, scenario, seat, owner, details=False):
        if self.scale is None:
            raise RuntimeError("call calibrate first, or give beta and penalty")
        q, ours, rivals, missing = self.parts(scenario, seat, owner, self.scale.beta)
        d = ours - self.cfg.reward.kappa * rivals
        m = self.scale.penalty
        r = torch.where(missing > 0, -(m + m / self.cfg.rules.min_squad * missing), d)
        return (r, dict(D=d, ours=ours, rivals=rivals, missing=missing, squads=q)) if details else r


def calibrate(reward, scenario, seat, owner):
    """Set beta and M from finished trial auctions, unless the settings give them."""
    q = reward.squads(scenario, owner)
    beta = reward.cfg.reward.beta or float(1 / q["impact"].std(1).mean())
    _, ours, rivals, missing = reward.parts(scenario, seat, owner, beta)
    if not (missing == 0).any():
        raise RuntimeError("no trial auction ended with a complete squad, so the penalty cannot be set")
    d = (ours - reward.cfg.reward.kappa * rivals)[missing == 0].abs().max()
    reward.scale = Scale(beta, float(reward.cfg.reward.penalty or reward.cfg.reward.penalty_factor * d))
    return reward.scale
