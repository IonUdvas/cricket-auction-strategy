"""
The facts of an auction: who is for sale, in which order, and where the ten teams start.

A Scenario is one auction. A Pool stacks several, padded to the same number of players, so that
many auctions run side by side. Players for sale come first, in the order in which they are called;
the players teams already hold come after them.

Impact enters only as four numbers per player (squad_rl/impact.py makes them), money is in lakh.
"""

from dataclasses import dataclass, field

import torch

# What a player counts as in a playing 12. An all-rounder is a batter and a bowler, a keeper also bats.
KINDS = ("batter", "bowler", "all-rounder", "keeper")
# The jobs that need a backup. A player can be able to do several, but is backup for one.
ROLES = ("keeper", "top order", "finisher", "all-rounder", "pace", "spin")
FOR_SALE, NOBODY = -1, -2       # owner of a player not sold yet, and of a padding row


@dataclass
class Scenario:
    base: torch.Tensor          # (P,) base price, lakh
    overseas: torch.Tensor      # (P,) bool
    kind: torch.Tensor          # (P,) index into KINDS
    roles: torch.Tensor         # (P, 6) bool over ROLES
    bat_rate: torch.Tensor      # (P,) expected Impact per ball faced
    bat_balls: torch.Tensor     # (P,) expected balls faced per match
    bowl_rate: torch.Tensor     # (P,) expected Impact per ball bowled
    bowl_balls: torch.Tensor    # (P,) expected balls bowled per match
    owner: torch.Tensor         # (P,) team that holds him, FOR_SALE for the players of the auction
    purse: torch.Tensor         # (K,) lakh
    full_purse: float           # the season's purse before retentions; money is shown to the agent as a share of it
    mega: bool
    bar: tuple = (0.4, 0.75, 3.0)   # theta_0, gamma, eta of the bar
    steps: tuple = ((0.0, 5.0), (100.0, 10.0), (200.0, 20.0), (500.0, 25.0))    # (from, bid step), lakh
    name: str = ""
    player_names: list = field(default_factory=list)

    def check(self):
        sale = self.owner == FOR_SALE
        lots = int(sale.sum())
        if not bool(sale[:lots].all()):
            raise ValueError("players for sale must come before the players teams hold")
        if (self.owner < FOR_SALE).any() or (self.base[:lots] <= 0).any():
            raise ValueError("bad owner or base price")
        for n in ("bat_rate", "bat_balls", "bowl_rate", "bowl_balls", "purse"):
            if not torch.isfinite(getattr(self, n)).all():
                raise ValueError(f"{n} has a missing value")
        return self


class Pool:
    """S scenarios as tensors: (S, P) per player, (S, K) per team."""

    PLAYER = ("base", "overseas", "kind", "roles", "bat_rate", "bat_balls", "bowl_rate", "bowl_balls")

    def __init__(self, scenarios, rules, score, device="cpu"):
        from squad_rl.impact import season_value, weak_players
        scenarios = [s.check() for s in scenarios]
        self.scenarios, self.device = scenarios, device
        P = self.num_players = max(len(s.base) for s in scenarios)
        lots = max(int((s.owner == FOR_SALE).sum()) for s in scenarios)
        self.max_lots, self.size = lots, len(scenarios)

        def place(s, x, fill=0):
            out = torch.full((P, *x.shape[1:]), fill, dtype=x.dtype)
            out[: len(x)] = x
            return out

        for n in self.PLAYER:
            setattr(self, n, torch.stack([place(s, getattr(s, n)) for s in scenarios]).to(device))
        self.owner = torch.stack([place(s, s.owner.long(), NOBODY) for s in scenarios]).to(device)
        self.for_sale = self.owner == FOR_SALE
        self.num_lots = self.for_sale.sum(1)
        self.purse = torch.stack([s.purse.float() for s in scenarios]).to(device)
        self.teams = self.purse.shape[1]
        self.full_purse = torch.tensor([s.full_purse for s in scenarios], dtype=torch.float32, device=device)
        self.mega = torch.tensor([s.mega for s in scenarios], device=device)
        self.bar = torch.tensor([s.bar for s in scenarios], dtype=torch.float32, device=device)
        most = max(len(s.steps) for s in scenarios)
        bands = [list(s.steps) + [(float("inf"), 0.0)] * (most - len(s.steps)) for s in scenarios]
        self.step_from = torch.tensor([[b[0] for b in x] for x in bands], device=device)
        self.step_size = torch.tensor([[b[1] for b in x] for x in bands], device=device)
        self.lowest_base = torch.where(self.for_sale, self.base, torch.inf).min(1).values

        real = self.owner != NOBODY
        self.value = season_value(self.bat_rate, self.bat_balls, self.bowl_rate, self.bowl_balls, score.matches) * real
        self.weak_kind, self.weak_role = weak_players(self, real, score.matches)
        # What the teams hold at the start.
        K = self.teams
        held = (self.owner[..., None] == torch.arange(K, device=device)).float()                      # (S, P, K)
        self.start_size = held.sum(1)
        self.start_overseas = torch.einsum("spk,sp->sk", held, self.overseas.float())
        if (self.start_size > rules.max_squad).any() or (self.start_overseas > rules.max_overseas).any():
            raise ValueError("a team starts with more players than the rules allow")
        self.start_kinds = torch.einsum("spk,spc->skc", held, torch.nn.functional.one_hot(self.kind, len(KINDS)).float())
        self.start_roles = torch.einsum("spk,spr->skr", held, self.roles.float())
