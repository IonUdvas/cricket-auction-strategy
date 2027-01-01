"""Our action: pass, base price only, or a bid at the q-th quantile of our own valuation."""

import torch

from squad_rl.rules import NO_BID

PASS, BASE, BID = 0, 1, 2


def still_needed(size, kinds, rules, score):
    """
    The fewest players that complete a squad: enough for the smallest squad, and for a keeper, the bowlers and the
    batters of a playing 12 (an all-rounder is both). kinds: (N, 4) players of each of scenario.KINDS. The limit of four
    overseas players in the 12 is left out, so the reward can still find a squad short that passes here.
    """
    bat, bowl, both, keep = kinds.unbind(1)
    keeper = (score.min_keeper - keep).clamp(min=0)
    bowlers = (score.min_bowl - bowl - both).clamp(min=0)
    batters = (score.min_bat - bat - both - keep - keeper).clamp(min=0)
    return torch.maximum((rules.min_squad - size).clamp(min=0), keeper + torch.maximum(bowlers, batters))


def complete(sim, bid):
    """
    Two rules next to the one that keeps money back for 18 players. We do not take a player who would leave too few
    places for those still needed. And from the second round on, while we are short, we offer at least the base price
    to everyone who helps.
    """
    rules, score = sim.cfg.rules, sim.cfg.score
    size, kinds = sim.our(sim.size), sim.our(sim.kinds)
    now = still_needed(size, kinds, rules, score)
    him = torch.nn.functional.one_hot(sim.pool.kind[sim.scenario, sim.lot], kinds.shape[1])
    then = still_needed(size + 1, kinds + him, rules, score)
    bid = torch.where((sim.round > 0) & (then < now), torch.maximum(bid, sim.base), bid)
    return torch.where((then > 0) & (rules.max_squad - size - 1 < then), NO_BID, bid)


def highest_bid(sim, choice, q):
    """(N,) lakh. A quantile below the base price is a pass; the simulator cuts the rest to what we can pay."""
    wide = q[:, None].expand(-1, sim.pool.teams)
    h = sim.our(sim.curve.quantile(wide))
    bid = torch.where(choice == BID, h, torch.where(choice == BASE, sim.base, NO_BID))
    return complete(sim, bid) if sim.cfg.rules.keep_complete else bid


def reading(choice, q, push=0.8):
    """Names for the results: 0 pass, 1 bargain, 2 target, 3 push. The cut-off is for reading only."""
    return torch.where(choice == BID, torch.where(q >= push, 3, 2), choice)
