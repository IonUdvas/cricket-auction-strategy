"""
phi, the value network's effect of needs and of the state of the auction, at squads that were
never recorded.

The network says log value = mu + log phi(S, A). S is the squad the team holds, A the auction:
what is left in each role and how many teams still want it. In a practice auction every purchase
changes S of the buyer and A for all the others, so log phi is worked out again at every player from
the squads held there, with the same inputs, scaling and weights as on a recorded row.

A squad is (places left, overseas places left, held), held counting the players of each of ROLES
and then of each of KINDS, kept players included.
"""

import numpy as np
import torch

from input_creation_2.archetypes import ARCHETYPE_TARGETS
from valuation_model.squads import NUM_ROLES, OVERSEAS_LIMIT, ROLES

KINDS = {"BATTER": "batters_bought", "BOWLER": "bowlers_bought",
         "ALL-ROUNDER": "allrounders_bought", "WICKETKEEPER": "wicketkeepers_bought"}
HELD = tuple(f"{r}_bought" for r in ROLES) + tuple(KINDS.values())
TARGETS = np.array([float(ARCHETYPE_TARGETS.get(r, 0)) for r in ROLES])


def wants(slots, held):
    """(..., R) whether a team counts as demand for each role."""
    return (np.asarray(slots)[..., None] > 0) & (held[..., :NUM_ROLES] < TARGETS)


def own_roles(lots):
    """(L, R) the roles of each player; one without any counts as "untagged"."""
    roles = lots[[f"role12_{r}" for r in ROLES]].to_numpy(float)
    return np.where(roles.any(axis=1)[:, None], roles, [float(r == "untagged") for r in ROLES]) > 0


def scarcity_of(demand, left, own):
    """(N,) teams that need the role over players as good as him left in it, for the scarcest of his roles."""
    return np.where(own, demand / np.maximum(left, 1.0), 0.0).max(axis=1)


class NeedsEffect:
    """log phi at every player of one auction for any squads. rows: that auction's rows of the training table."""

    def __init__(self, model, scalers, rows):
        first, *self.rest = [*model.auction.network, model.auction.head]
        self.limit = model.auction.max_log_phi
        blocks = [scalers["team_state_columns"], scalers["auction_state_columns"]]
        self.columns = [c for b in blocks for c in b.columns]
        self.log_mask, self.mean, self.std = (
            np.concatenate([np.asarray(getattr(b, a)) for b in blocks]) for a in ("log_mask", "mean", "std"))

        lots = rows.sort_values("auction_order").drop_duplicates("auction_order")
        self.own = own_roles(lots)
        kinds = lots["role"].astype(str).str.upper().to_numpy()
        self.gives = np.concatenate([self.own.astype(float), kinds[:, None] == list(KINDS)], axis=1)    # what buying him adds to `held`
        self.left = lots[[f"{r}_worth_left" for r in ROLES]].to_numpy(float)
        self.from_abroad = lots["isPlayerOverseas"].to_numpy(float)

        # Inputs of the player alone enter the first layer once, those of the squad at every call.
        moving = self._moving(0, np.zeros(1), np.zeros(1), np.zeros((1, len(HELD))), np.zeros((1, NUM_ROLES)))
        unknown = set(self.columns) - set(moving) - {"players_remaining"}
        if unknown:
            raise NotImplementedError(f"no rule for the inputs {sorted(unknown)} in a practice auction")
        fixed = np.array([c not in moving for c in self.columns], dtype=bool)
        weight = first.weight.detach().cpu().numpy().astype(np.float32)
        x = np.zeros((len(lots), len(self.columns)))
        x[:, fixed] = self._scaled(lots[[c for c in self.columns if c not in moving]].to_numpy(float), fixed)
        self.base = x.astype(np.float32) @ weight.T + first.bias.detach().cpu().numpy()
        self.at, self.names = ~fixed, [c for c in self.columns if c in moving]
        self.weight = weight[:, self.at].T

    def _scaled(self, raw, which):
        raw = np.where(self.log_mask[which], np.log1p(np.maximum(raw, 0.0)), raw)
        return np.clip((raw - self.mean[which]) / self.std[which], -10.0, 10.0)

    def _moving(self, i, slots, overseas, held, demand):
        """{index: (N,) values} of everything a purchase can change (valuation_model/scarcity.py)."""
        have, own = held[:, :NUM_ROLES], self.own[i]
        need = np.maximum(TARGETS - have, 0.0)
        return {"focus_team_needed_max": need[:, own].max(1), "needed_total": need.sum(1), "focus_team_bought_max": have[:, own].max(1),
                "remaining_slots": slots, "overseas_used": self.from_abroad[i] * (OVERSEAS_LIMIT - overseas) / OVERSEAS_LIMIT,
                "focus_demand_max": demand[:, own].max(1), "worth_scarcity": scarcity_of(demand, self.left[i], own)}

    def __call__(self, i, slots, overseas, held, demand):
        """
        (N,) log phi at player i for N teams with these places, overseas places and (N, H) players
        held, when `demand` (N, R) teams, the team itself included, still want each role.
        """
        slots, overseas, held, demand = (np.asarray(a, float) for a in (slots, overseas, held, demand))
        values = self._moving(i, slots, overseas, held, demand)
        raw = np.stack([values[c] for c in self.names], axis=1)
        x = torch.from_numpy(self.base[i] + self._scaled(raw, self.at).astype(np.float32) @ self.weight)
        with torch.no_grad():
            for layer in self.rest:
                if not isinstance(layer, torch.nn.Dropout):
                    x = layer(x)
            return (self.limit * torch.tanh(x[:, 0])).numpy().astype(float)

    def recorded(self, rows):
        """(N,) log phi on `rows`, from their squads and their demand columns: the network's own number."""
        lot = {o: i for i, o in enumerate(sorted(rows["auction_order"].unique()))}
        at, out = rows["auction_order"].map(lot).to_numpy(), np.zeros(len(rows))
        demand = rows[[f"{r}_demand" for r in ROLES]].to_numpy(float)
        for i in range(len(lot)):
            k = np.flatnonzero(at == i)
            r = rows.iloc[k]
            out[k] = self(i, r["remaining_slots"], OVERSEAS_LIMIT - r["overseas_bought"], r[list(HELD)].to_numpy(float), demand[k])
        return out
