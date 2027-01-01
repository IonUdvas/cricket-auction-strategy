"""
From Impact scores to what a player is expected to add over a league season.

The Impact scores themselves are an input. Anything that gives, per player, the Impact per ball and
the balls per match up to the auction date can be plugged in: `expected` pulls a player with few
matches towards the average of his role, and the four results go into a Scenario.
"""

import torch

from squad_rl.scenario import KINDS, ROLES


def expected(own, matches, role_average, n0):
    """A player's own number counts n / (n + n0), the average for his position or bowling role the rest."""
    share = matches / (matches + n0)
    return share * own + (1 - share) * role_average


def season_value(bat_rate, bat_balls, bowl_rate, bowl_balls, matches=14):
    """v = 14 (a x + w y), runs above average."""
    return matches * (bat_rate * bat_balls + bowl_rate * bowl_balls)


def weak_players(pool, real, matches, share=0.1):
    """
    The weak player who stands in an empty place: the 10th percentile of v.
    Returns (S, 4, 4) bat rate, bat balls, bowl rate, bowl balls of a weak player of each kind (typical
    balls, and the one rate that gives his v), and (S, 6) the v of a weak player in each backup role.
    """
    S = pool.value.shape[0]
    kind, role = torch.zeros(S, len(KINDS), 4), torch.zeros(S, len(ROLES))
    for s in range(S):
        for k in range(len(KINDS)):
            m = real[s] & (pool.kind[s] == k)
            if m.any():
                x, y = pool.bat_balls[s][m].median(), pool.bowl_balls[s][m].median()
                rate = pool.value[s][m].quantile(share) / (matches * (x + y)).clamp(min=1e-6)
                kind[s, k] = torch.stack([rate, x, rate, y])
        for r in range(len(ROLES)):
            m = real[s] & pool.roles[s, :, r]
            role[s, r] = pool.value[s][m if m.any() else real[s]].quantile(share)
    return kind.to(pool.device), role.to(pool.device)
