"""
Target board: for one team at one moment of the auction, who to go for,
who to keep in reserve, who to ignore, and how much to pay for each.

It is read off the lookahead (valuation_model/lookahead.py) at the
team's current state, with war-model planning prices (war_model.py):

needs     each role the team is still short of: deficit, tier
          (must / want), the penalty, players left who carry it, rival
          teams also short of it, and how much of the purse the plan
          spends on it.
budget    purse, the legal maximum bid, the WAR CHEST (what the plan
          spends on the open roles at war-quantile prices) and the free
          money left after it.
board     every player still to come, with his value to this team, his
          chance of a contested sale and of a war (5x base), the median
          and war-quantile prices, how much of him the plan buys, his
          tier (primary_for / backup_for name the open roles) and
          his ceiling IF HE CAME UP NEXT:
            primary   the plan's pick for an open role (the plan buys
                      him); a role the plan gives up has no primary
            backup    the next best for that role; his ceiling jumps
                      once the primary goes elsewhere (re-run the board
                      after each lot)
            reserve   not a pick for an open role, but worth a bid up to
                      his ceiling if he comes up now (spare money)
            ignore    not a pick, and his ceiling is below base once the
                      war chest and the slot he would use are paid for:
                      do not bid

The ceiling "if next" treats every other player still to come as the
continuation pool, so it answers: if the auctioneer called him now, what
should we go to?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from valuation_model.lookahead import (
    ROLES,
    LookaheadParams,
    Pool,
    continuation_value,
    need_adjusted_value,
    reservation_price,
    risk_adjusted_value,
)
from valuation_model.lookahead_replay import EditionArrays, WarPricer, team_params
from valuation_model.war_model import WAR_MULTIPLE, war_probability


def target_board(frame, tag_table, team, at_order, war_model, params=None,
                 war_quantile=0.8, mega=False, tiers=None, values=None,
                 n_backups=2, min_squad_size=18, overseas_limit=8,
                 slot_reserve_price=None):
    """
    The board for `team` just before lot `at_order` (an auction_order
    value). Returns a dict of DataFrames/values: needs, budget, board.
    `values`: (L, K) planning values in place of the network's.
    """
    params = team_params(params or LookaheadParams(), tiers)
    arr = EditionArrays(frame, tag_table, min_squad_size=min_squad_size,
                        overseas_limit=overseas_limit,
                        slot_reserve_price=slot_reserve_price)
    L, K = arr.mu.shape
    k = arr.teams.index(team)
    i = int(np.searchsorted(arr.order, at_order))
    if i >= L or arr.order[i] != at_order:
        raise ValueError(f"no lot with auction_order {at_order}")

    if values is not None:
        value = np.asarray(values, float)
    else:
        value = risk_adjusted_value(arr.mu, arr.sigma_total, params.kappa)

    pricer = WarPricer(arr, war_model, war_quantile, mega)
    lots = np.arange(i, L)                      # lot i is still to come
    plan_price, median, war, p_c = pricer.prices(i, lots, k)
    mix = pricer.mixture(i, lots, k)
    p_war = war_probability(mix["p_contested"], mix["mult_mean"], mix["mult_sd"],
                            WAR_MULTIPLE)

    state = arr.team_state(i, k)
    v_team = need_adjusted_value(value[lots, k], arr.roles[lots], state.deficit,
                                 params.bench_factor)
    pool = Pool(value=v_team, price=plan_price, roles=arr.roles[lots],
                overseas=arr.overseas[lots])
    plan = continuation_value(state, pool, params)

    deficit = state.deficit
    open_roles = deficit > 0
    fills = (arr.roles[lots] @ open_roles.astype(float)) > 0

    # Ceiling if he came up next: everyone else still to come is the pool.
    ceilings = np.zeros(len(lots))
    for jj, j in enumerate(lots):
        rest = np.delete(np.arange(len(lots)), jj)
        rest_pool = Pool(value=pool.value[rest], price=pool.price[rest],
                         roles=pool.roles[rest], overseas=pool.overseas[rest])
        c = reservation_price(v_team[jj], arr.roles[j], arr.overseas[j],
                              arr.base[j], state, rest_pool, params)
        ceilings[jj] = c.ceiling

    board = pd.DataFrame({
        "auction_order": arr.order[lots],
        "playerId": arr.player_id[lots],
        "base": arr.base[lots],
        "overseas": arr.overseas[lots],
        "roles": [", ".join(r for r, x in zip(ROLES, row) if x)
                  for row in arr.roles[lots]],
        "open_roles_filled": [", ".join(r for r, x, o in zip(ROLES, row, open_roles)
                                        if x and o) for row in arr.roles[lots]],
        "value": value[lots, k],
        "value_for_team": v_team,
        "p_contested": p_c,
        "p_war": np.asarray(p_war),
        "price_median": median,
        "price_war": war,
        "planned": plan.plan,
        "ceiling_if_next": ceilings,
    })

    # Tiers: per open role, the plan's picks first, then by surplus at the
    # planning price. The first `deficit` carriers are primaries, the next
    # n_backups backups; a primary for any role stays a primary.
    board["surplus"] = board["value_for_team"] - plan_price
    tier = pd.Series(index=board.index, dtype=object)
    primary_for = {ix: [] for ix in board.index}
    backup_for = {ix: [] for ix in board.index}
    for m in np.flatnonzero(open_roles):
        carriers = board.index[arr.roles[lots][:, m] > 0]
        ranked = board.loc[carriers].sort_values(["planned", "surplus"],
                                                 ascending=False).index
        need = int(np.ceil(deficit[m]))
        # Primaries are players the plan buys; when it gives a role up
        # (too dear for its penalty) the role has backups only.
        bought = [ix for ix in ranked[:need] if board.at[ix, "planned"] >= 0.5]
        for ix in bought:
            tier.loc[ix] = "primary"
            primary_for[ix].append(ROLES[m])
        for ix in [ix for ix in ranked if ix not in bought][:n_backups]:
            backup_for[ix].append(ROLES[m])
            if tier.get(ix) != "primary":
                tier.loc[ix] = "backup"
    rest = tier.isna()
    tier[rest] = np.where(board.loc[rest, "ceiling_if_next"] > 0, "reserve", "ignore")
    board["tier"] = tier
    board["primary_for"] = [", ".join(primary_for[ix]) for ix in board.index]
    board["backup_for"] = [", ".join(backup_for[ix]) for ix in board.index]

    tier_rank = {"primary": 0, "backup": 1, "reserve": 2, "ignore": 3}
    board = board.assign(_t=board["tier"].map(tier_rank)).sort_values(
        ["_t", "ceiling_if_next"], ascending=[True, False]).drop(columns="_t")

    rival_short = (arr.deficit[i] > 0).sum(axis=0) - open_roles.astype(int)
    spend = plan.plan * plan_price
    needs = pd.DataFrame({
        "role": list(ROLES),
        "deficit": deficit,
        "penalty": np.asarray(params.role_penalty, float),
        "players_left": arr.supply_from[i],
        "rivals_short": rival_short,
        "planned_fill": arr.roles[lots].T @ plan.plan,
        "planned_spend": arr.roles[lots].T @ spend,
        "shortfall": plan.shortfall,
    })
    needs = needs[needs["deficit"] > 0].reset_index(drop=True)

    chest = float((spend * fills).sum())
    budget = {
        "purse": state.purse,
        "max_bid": state.max_bid,
        "slots": state.slots,
        "overseas_slots": state.overseas,
        "war_chest": chest,
        "free_money": float(state.purse - chest),
        "planned_spend_total": float(spend.sum()),
        "money_dual": plan.pi,
    }
    return {"needs": needs, "budget": budget, "board": board.reset_index(drop=True)}
