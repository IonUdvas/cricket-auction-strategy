"""
The needs-and-state part of a value as a short formula instead of a network.

    log value = log m(player, team) + sum over the terms k of  b_k * z_k

Every term z_k is a number between 0 and 1 that can be worked out by hand from
the squad a team holds, and 0 means "no effect".
b_k is learned from the bids: a team at z_k = 1 values the player exp(b_k) times
as much as one at z_k = 0.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

OVERSEAS_LIMIT = 8


def _gap(s):
    """Places his roles are short of target (the biggest gap): 0, 1/2, 2/3, 3/4 for 0, 1, 2, 3 missing."""
    return s["gap"] / (1.0 + s["gap"])


def _overseas_used(s):
    """Share of the 8 overseas places already used; 0 for an Indian player."""
    return s["overseas_player"] * s["overseas_held"] / OVERSEAS_LIMIT


TERMS = {"gap": _gap, "overseas_used": _overseas_used}


def situation(rows):
    """What the terms read, from a frame of the training data."""
    col = lambda c: rows[c].to_numpy(float)
    return {"gap": col("focus_team_needed_max"), "overseas_player": col("isPlayerOverseas"),
            "overseas_held": col("overseas_bought")}


def with_terms(frame, terms):
    """`frame` with one column per term, and those columns as the network's only team inputs."""
    out = frame.copy()
    s = situation(frame)
    for t in terms:
        out[f"term_{t}"] = TERMS[t](s)
    out.attrs = dict(frame.attrs)
    out.attrs["team_state_columns"] = [f"term_{t}" for t in terms]
    return out


class StateFormula(nn.Module):
    """log phi = w . z on the (standardised) terms. No bias, no hidden layer, no bound."""

    SPEED = 10.0                      # the weights learn this much faster than the network's

    def __init__(self, count):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(count))
        self.network = nn.Sequential()       # nothing to penalise in the column lasso
        self.max_log_phi = float("inf")
        self.formula = True

    def forward(self, team_state, auction_state, role_tags=None):
        return (team_state @ (self.SPEED * self.raw))[:, None]

    def regularization(self):
        return self.raw.new_zeros(())

    def coefficients(self, scaler):
        """b_k on the terms themselves (0 to 1), not on their standardised values."""
        return dict(zip(scaler.columns, (self.SPEED * self.raw.detach().cpu().numpy()) / np.asarray(scaler.std)))


class FormulaEffect:
    """log phi of one edition's lots for any squads: NeedsEffect for the formula, same call."""

    def __init__(self, model, scalers, rows):
        from valuation_model.needs import HELD, TARGETS, _own_roles
        b = scalers["team_state_columns"]
        self.terms = [c[len("term_"):] for c in b.columns]
        self.mean, self.std = np.asarray(b.mean, float), np.asarray(b.std, float)
        assert not np.any(b.log_mask)
        self.weight = StateFormula.SPEED * model.auction.raw.detach().cpu().numpy().astype(float)
        lots = rows.sort_values("auction_order").drop_duplicates("auction_order")
        self.own, self.gives = _own_roles(lots)
        self.lot = situation(lots)
        self.targets, self.held = TARGETS, list(HELD)

    def __call__(self, i, slots, overseas, held, demand):
        slots, overseas, held = (np.asarray(a, float) for a in (slots, overseas, held))
        own, n = self.own[i], len(self.targets)
        gap = np.maximum(self.targets - held[:, :n], 0.0)[:, own].max(1)
        s = {"gap": gap, "overseas_player": self.lot["overseas_player"][i], "overseas_held": OVERSEAS_LIMIT - overseas}
        z = np.stack([np.broadcast_to(TERMS[t](s), slots.shape) for t in self.terms], axis=1)
        return np.clip((z - self.mean) / self.std, -10.0, 10.0) @ self.weight
