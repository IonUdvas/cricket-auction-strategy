"""
phi, the value network's adjustment for needs and the state of the auction,
at squads that were never recorded.

The network says log value = mu(player, team) + log phi(S, A): S is the
squad the team holds (places left, players by role, what it still needs
among this player's roles), A the auction (what is left in each role, how
many teams still want it). In a simulated auction every purchase changes S
of the buyer and A for all the others, so log phi is worked out again at
every lot from the squads held there: the same inputs, scaling and weights
as on a recorded row. NeedsEffect.recorded returns the network's own number.

A squad is (slots, overseas places, held), held counting the players of
each of ROLES and then of each of KINDS, kept players included.
"""

from __future__ import annotations

import numpy as np
import torch

from input_creation_2.archetypes import ARCHETYPE_TARGETS
from valuation_model.lookahead import NUM_ROLES, ROLES

KINDS = {"BATTER": "batters_bought", "BOWLER": "bowlers_bought",
         "ALL-ROUNDER": "allrounders_bought", "WICKETKEEPER": "wicketkeepers_bought"}
HELD = tuple(f"{r}_bought" for r in ROLES) + tuple(KINDS.values())
TARGETS = np.array([float(ARCHETYPE_TARGETS.get(r, 0)) for r in ROLES])
OVERSEAS_LIMIT = 8

# Inputs that depend on the lot alone: the players still to come are known.
_LOT = ({"auction_order", "players_completed", "players_remaining", "focus_n_archetypes",
         "focus_substitutes_remaining", "focus_supply_min", "focus_supply_mean",
         "remaining_batters", "remaining_bowlers", "remaining_allrounders",
         "remaining_wicketkeepers", "remaining_overseas"} | {f"{r}_remaining" for r in ROLES})


def wants(slots, held):
    """(..., R) whether a team counts as demand for each role."""
    return (np.asarray(slots)[..., None] > 0) & (held[..., :NUM_ROLES] < TARGETS)


def _own_roles(lots):
    """(L, R) the roles of each lot's player, and (L, H) what buying him adds to a squad."""
    roles = lots[[f"role12_{r}" for r in ROLES]].to_numpy(float)
    own = np.where(roles.any(axis=1)[:, None], roles, [float(r == "untagged") for r in ROLES]) > 0
    kinds = lots["role"].astype(str).str.upper().to_numpy()
    return own, np.concatenate([own.astype(float), kinds[:, None] == list(KINDS)], axis=1)


class NeedsEffect:
    """log phi of one edition's lots for any squads. `rows`: the edition's
    rows of the dataset's training frame."""

    def __init__(self, model, scalers, rows):
        net = model.auction
        if net.role_head:
            raise NotImplementedError("the role-coupled head is not supported here")
        first, *self.rest = [*net.network, net.head]
        self.limit = net.max_log_phi
        blocks = [scalers["team_state_columns"], scalers["auction_state_columns"]]
        self.columns = [c for b in blocks for c in b.columns]
        self.log_mask, self.mean, self.std = (
            np.concatenate([np.asarray(getattr(b, a)) for b in blocks])
            for a in ("log_mask", "mean", "std"))

        lots = rows.sort_values("auction_order").drop_duplicates("auction_order")
        self.roles = lots[[f"role12_{r}" for r in ROLES]].to_numpy(float)
        self.own, self.gives = _own_roles(lots)
        self.supply = np.maximum(lots[[f"{r}_remaining" for r in ROLES]].to_numpy(float), 1.0)
        # what valuation_model/scarcity.py adds to the rows
        self.left = lots[[f"{r}_worth_left" for r in ROLES]].to_numpy(float) if "worth_scarcity" in lots else None
        self.from_abroad = lots["isPlayerOverseas"].to_numpy(float) if "overseas_used" in lots else None
        self.squad = (rows["players_bought"] + rows["remaining_slots"]).astype(float).unique()
        if len(self.squad) != 1:
            raise ValueError("players_bought + remaining_slots differs between rows")
        self.squad = float(self.squad[0])

        # Lot inputs enter the first layer once; squad inputs at every call.
        moving = self._moving(0, np.zeros(1), np.zeros(1), np.zeros((1, len(HELD))),
                              np.zeros((1, NUM_ROLES)))
        unknown = [c for c in self.columns if c not in _LOT and c not in moving]
        if unknown:
            raise NotImplementedError(f"no rule for the network's state inputs {unknown}")
        fixed = np.array([c not in moving for c in self.columns], dtype=bool)
        weight = first.weight.detach().cpu().numpy().astype(np.float32)
        x = np.zeros((len(lots), len(self.columns)))
        if fixed.any():
            names = [c for c, f in zip(self.columns, fixed) if f]
            x[:, fixed] = self._scaled(lots[names].fillna(0.0).to_numpy(float), fixed)
        self.base = x.astype(np.float32) @ weight.T + first.bias.detach().cpu().numpy()
        self.at = ~fixed
        self.names = [c for c, f in zip(self.columns, fixed) if not f]
        self.weight = weight[:, self.at].T

    def _scaled(self, raw, which):
        log = self.log_mask[which]
        raw = np.where(log, np.log1p(np.maximum(raw, 0.0)), raw)
        return np.clip((raw - self.mean[which]) / self.std[which], -10.0, 10.0)

    def _moving(self, i, slots, overseas, held, demand):
        """{input: (N,) values} of everything a purchase can change."""
        have, need = held[:, :NUM_ROLES], np.maximum(TARGETS - held[:, :NUM_ROLES], 0.0)
        scarce, own = demand / self.supply[i], self.own[i]
        out = {"players_bought": self.squad - slots, "remaining_slots": slots,
               "overseas_bought": OVERSEAS_LIMIT - overseas}
        out.update({c: held[:, NUM_ROLES + j] for j, c in enumerate(KINDS.values())})
        for j, r in enumerate(ROLES):
            out.update({f"{r}_bought": have[:, j], f"{r}_needed": need[:, j],
                        f"{r}_demand": demand[:, j], f"{r}_scarcity": scarce[:, j]})
        for name, table in (("team_bought", have), ("team_needed", need)):
            mine = table[:, own]
            out.update({f"focus_{name}_min": mine.min(1), f"focus_{name}_max": mine.max(1),
                        f"focus_{name}_mean": mine.mean(1)})
        for name, table in (("demand", demand), ("scarcity", scarce)):
            mine = table[:, own]
            out.update({f"focus_{name}_max": mine.max(1), f"focus_{name}_mean": mine.mean(1)})
        out["focus_team_wants_any"] = (need[:, own] > 0).any(1).astype(float)
        if self.left is not None:
            out["needed_total"] = need.sum(1)
            out["overseas_used"] = self.from_abroad[i] * (OVERSEAS_LIMIT - overseas) / OVERSEAS_LIMIT
            out["worth_scarcity"] = (demand[:, own] / np.maximum(self.left[i][own], 1.0)).max(1)
        return out

    def __call__(self, i, slots, overseas, held, demand):
        """
        (N,) log phi on lot i for N teams with these slots, overseas places
        and (N, H) players held, when `demand` (N, R) teams, the team itself
        included, still want each role.
        """
        slots, overseas, held, demand = (np.asarray(a, float) for a in (slots, overseas, held, demand))
        values = self._moving(i, slots, overseas, held, demand)
        raw = (np.stack([values[c] for c in self.names], axis=1) if self.names
               else np.zeros((len(slots), 0)))
        x = torch.from_numpy(self.base[i] + self._scaled(raw, self.at).astype(np.float32) @ self.weight)
        with torch.no_grad():
            for layer in self.rest:
                if not isinstance(layer, torch.nn.Dropout):
                    x = layer(x)
            return (self.limit * torch.tanh(x[:, 0])).numpy().astype(float)

    def recorded(self, rows):
        """(N,) log phi on `rows`, from their squads and their demand columns."""
        lot = {o: i for i, o in enumerate(sorted(rows["auction_order"].unique()))}
        at, out = rows["auction_order"].map(lot).to_numpy(), np.zeros(len(rows))
        demand = rows[[f"{r}_demand" for r in ROLES]].to_numpy(float)
        for i in range(len(lot)):
            k = np.flatnonzero(at == i)
            r = rows.iloc[k]
            out[k] = self(i, r["remaining_slots"], OVERSEAS_LIMIT - r["overseas_bought"],
                          r[list(HELD)].to_numpy(float), demand[k])
        return out
