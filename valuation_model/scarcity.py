"""
The eight indices of needs and auction state (the inputs of NN_phi), among them the scarcity:

    scarcity of player i = teams that still need his role / players as good as him still to come

A player still to come in that role counts min(1, his value / the value of i): as good or better
counts 1, half as good counts 1/2. Player i himself counts 1. If he has several roles, the scarcest
one counts.

The value of a player is the network's own value for him before needs and auction state, averaged
over the teams. For an auction the network is trained on it comes from a network that did not see
that auction, so no bid of an auction ever enters its own index (src/auction_model.py).
"""

import numpy as np

from valuation_model.needs import own_roles, scarcity_of
from valuation_model.squads import OVERSEAS_LIMIT, ROLES

# z^S: own need, other needs, cover, room, overseas places. z^A: demand, scarcity, stage.
TEAM = ("focus_team_needed_max", "needed_total", "focus_team_bought_max", "remaining_slots", "overseas_used")
AUCTION = ("focus_demand_max", "worth_scarcity", "players_remaining")
LEFT = tuple(f"{r}_worth_left" for r in ROLES)


def worth_left(roles, value=None):
    """(L, R) players still to come in each role, in units of the player called. value: (L,) logs, None counts each as 1."""
    v = np.zeros(len(roles)) if value is None else np.asarray(value, float)
    return np.array([(np.minimum(1.0, np.exp(v[i:] - v[i]))[:, None] * roles[i:]).sum(axis=0) for i in range(len(roles))])


def with_scarcity(frame, value=None):
    """
    `frame` with the eight indices as the inputs of needs and auction state.
    value: per row, the log value of the player before needs (None: every player counts 1).
    """
    out = frame.copy()
    out["_value"] = 0.0 if value is None else np.asarray(value, float)
    for _, rows in out.groupby("auction_year"):
        lots = rows.sort_values("auction_order").drop_duplicates("auction_order")
        own = own_roles(lots)
        left = worth_left(own.astype(float), rows.groupby("auction_order")["_value"].mean().sort_index().to_numpy())
        at = rows["auction_order"].map({o: i for i, o in enumerate(lots["auction_order"])}).to_numpy()
        demand = rows[[f"{r}_demand" for r in ROLES]].to_numpy(float)
        out.loc[rows.index, list(LEFT)] = left[at]
        out.loc[rows.index, "worth_scarcity"] = scarcity_of(demand, left[at], own[at])
    out["needed_total"] = out[[f"{r}_needed" for r in ROLES]].to_numpy(float).sum(axis=1)
    out["overseas_used"] = out["isPlayerOverseas"].to_numpy(float) * out["overseas_bought"].to_numpy(float) / OVERSEAS_LIMIT
    out.attrs = {**frame.attrs, "team_state_columns": list(TEAM), "auction_state_columns": list(AUCTION)}
    return out.drop(columns="_value")
