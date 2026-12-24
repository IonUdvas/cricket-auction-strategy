"""
Does the lookahead make things better? Two tests on a replayed edition.

1. Decision test: follow_policy / policy_table
----------------------------------------------
One team bids by a policy and the rest of the auction is the recorded
market (the single-team view: rivals do not react). Lot by lot:

* a lot that sold at P to this team: the team wins if its ceiling
  reaches P, and pays P;
* a lot that sold at P to another team: the team wins if its ceiling
  reaches P + one bid increment, and pays that (optimistic: the real
  winner might have gone higher, which flatters every policy that bids
  high);
* an unsold lot: the team wins at base if its ceiling reaches base.

The team's own purse, slots, overseas count and role needs follow its
own purchases; rivals keep their recorded states. Policies:

    actual      what the team really did
    value       bid up to the network's planning value
    lookahead   bid up to the lookahead ceiling (prices simulated from
                the network, or from a war model when one is given)

The summary scores every policy on the same yardstick: players bought,
spend, the network value bought, the roles and squad places left short
at the end, money spent in bidding wars (5x base or more), and the
lookahead's own objective (value - alpha spend - penalties).

2. Market test: market_sim / market_metrics
-------------------------------------------
The master notebook's simulated auction (every eligible team's log
valuation m + a + sigma z, a shared per lot; price = max(base, second
highest)) read once with the network alone and once with each team's
lookahead adjustment added: delta = log(reservation / value), and a
team whose reservation is not positive drops out. If teams really plan
for their needs, the adjusted auction should predict prices, contested
lots and buyers better.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from valuation_model.lookahead import (
    LookaheadParams,
    Pool,
    TeamState,
    need_adjusted_value,
    reservation_price,
    risk_adjusted_value,
)
from valuation_model.lookahead_replay import (
    EditionArrays,
    WarPricer,
    price_to_beat,
    team_params,
)
from valuation_model.war_model import WAR_MULTIPLE

POLICIES = ("actual", "value", "lookahead")


def default_increment(amount_lakh):
    """IPL steps when no increment table is given: 5 L below 1 Cr, 10 L
    to 2 Cr, 20 L to 5 Cr, 25 L above."""
    if amount_lakh < 100:
        return 5.0
    if amount_lakh < 200:
        return 10.0
    if amount_lakh < 500:
        return 20.0
    return 25.0


def _winners(frame, arr):
    """Recorded buyer of each lot (None if unsold), in arr's lot order."""
    if "winner" not in frame.columns:
        return np.array([None] * len(arr.order), dtype=object)
    w = frame[frame["winner"].astype(bool)].drop_duplicates("auction_order")
    by_lot = dict(zip(w["auction_order"], w["team"]))
    return np.array([by_lot.get(o) for o in arr.order], dtype=object)


def follow_policy(frame, tag_table, team, policy="lookahead", params=None,
                  war_model=None, war_quantile=0.8, mega=False, tiers=None,
                  values=None, targets=None, min_squad_size=18,
                  overseas_limit=8, slot_reserve_price=None, price_draws=256,
                  seed=0, increment=None, arrays=None):
    """
    Replay one edition with `team` bidding by `policy` against the
    recorded market. Returns (one row per lot, summary dict).
    increment: callable price -> next bid step (default_increment).
    arrays: a prebuilt EditionArrays for the frame (saves rebuilding it).
    """
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    params = team_params(params or LookaheadParams(), tiers)
    increment = increment or default_increment
    arr = arrays or EditionArrays(frame, tag_table, targets=targets,
                                  min_squad_size=min_squad_size,
                                  overseas_limit=overseas_limit,
                                  slot_reserve_price=slot_reserve_price)
    L, K = arr.mu.shape
    k = arr.teams.index(team)
    if values is not None:
        value = np.asarray(values, float)
    elif arr.has_predictions:
        value = risk_adjusted_value(arr.mu, arr.sigma_total, params.kappa)
    else:
        raise KeyError("the frame has no predictions; pass values=")
    winners = _winners(frame, arr)

    pricer = None
    if policy == "lookahead":
        if war_model is not None:
            pricer = WarPricer(arr, war_model, war_quantile, mega)
        else:
            rng = np.random.default_rng(seed)
            draws_z = rng.standard_normal((int(price_draws), L, K))
            draws_a = rng.standard_normal((int(price_draws), L))

    s0 = arr.team_state(0, k)
    purse, slots = s0.purse, s0.slots
    bought = int(arr.bought[0, k])
    os_bought = int(arr.overseas_bought[0, k])
    deficit = s0.deficit.copy()
    start_deficit = deficit.copy()

    rows = []
    for i in range(L):
        base = float(arr.base[i])
        price = float(arr.price[i]) if np.isfinite(arr.price[i]) else np.nan
        sold = bool(arr.sold[i]) and np.isfinite(price)
        winner = winners[i]
        os_room = max(overseas_limit - os_bought, 0)
        max_bid = purse - arr.reserve * max(min_squad_size - bought - 1, 0)
        eligible = (slots > 0 and max_bid >= base - 1e-9
                    and (not arr.overseas[i] or os_room > 0))
        fills = bool((arr.roles[i] @ (deficit > 0)) > 0)
        v_team = need_adjusted_value(value[i, k], arr.roles[i], deficit,
                                     params.bench_factor)

        ceiling = 0.0
        if policy == "actual":
            ceiling = np.inf if (sold and winner == team) else 0.0
        elif eligible and policy == "value":
            ceiling = min(float(value[i, k]), max_bid)
            ceiling = ceiling if ceiling >= base - 1e-9 else 0.0
        elif eligible:
            state = TeamState(purse=purse, slots=slots, overseas=os_room,
                              deficit=deficit.copy(),
                              squad_short=max(min_squad_size - bought, 0),
                              max_bid=max_bid)
            future = np.arange(i + 1, L)
            if pricer is not None:
                plan_price = pricer.prices(i, future, k, deficit=deficit)[0]
            else:
                plan_price = price_to_beat(arr, i, future, draws_z, draws_a)[:, k]
            pool = Pool(value=need_adjusted_value(value[future, k], arr.roles[future],
                                                  deficit, params.bench_factor),
                        price=plan_price, roles=arr.roles[future],
                        overseas=arr.overseas[future])
            ceiling = reservation_price(v_team, arr.roles[i], arr.overseas[i], base,
                                        state, pool, params).ceiling

        if policy == "actual":
            won, paid = bool(sold and winner == team), (price if sold else 0.0)
        elif not eligible or ceiling <= 0:
            won, paid = False, 0.0
        elif not sold:
            won, paid = ceiling >= base - 1e-9, base
        elif winner == team:
            won, paid = ceiling >= price - 1e-9, price
        else:
            to_beat = price + increment(price)
            won, paid = ceiling >= to_beat - 1e-9, to_beat
        if won and policy != "actual" and paid > max_bid + 1e-9:
            won = False
        paid = paid if won else 0.0

        rows.append({
            "auction_order": arr.order[i], "playerId": arr.player_id[i],
            "base": base, "price": price, "sold": sold, "winner": winner,
            "eligible": bool(eligible), "fills_open_role": fills,
            "value": float(value[i, k]), "value_for_team": float(v_team),
            "ceiling": float(ceiling) if np.isfinite(ceiling) else np.nan,
            "won": bool(won), "paid": float(paid),
        })
        if won:
            purse -= paid
            slots -= 1
            bought += 1
            os_bought += int(arr.overseas[i])
            deficit = np.maximum(deficit - arr.roles[i], 0.0)

    lots = pd.DataFrame(rows)
    got = lots[lots["won"]]
    lam = np.asarray(params.role_penalty, float)
    squad_short = max(min_squad_size - bought, 0)
    war = got["paid"] >= WAR_MULTIPLE * got["base"] - 1e-9
    summary = {
        "team": team, "policy": policy,
        "bought": int(len(got)), "spend": float(got["paid"].sum()),
        "purse_left": float(purse),
        "value_bought": float(got["value"].sum()),
        "value_per_lakh": (float(got["value"].sum() / got["paid"].sum())
                           if got["paid"].sum() > 0 else np.nan),
        "needed_bought": int(got["fills_open_role"].sum()),
        "role_slots_short_start": float(start_deficit.sum()),
        "role_slots_short_end": float(deficit.sum()),
        "roles_left_short": int((deficit > 0).sum()),
        "squad_short": int(squad_short),
        "wars_won": int(war.sum()), "war_spend": float(got.loc[war, "paid"].sum()),
        "objective": float(got["value"].sum() - params.money_weight * got["paid"].sum()
                           - lam @ deficit - params.squad_penalty * squad_short),
    }
    return lots, summary


def policy_table(frame, tag_table, teams=None, policies=POLICIES, **kwargs):
    """follow_policy for every team and policy: (summary table, lot rows)."""
    arr = kwargs.pop("arrays", None) or EditionArrays(
        frame, tag_table, targets=kwargs.get("targets"),
        min_squad_size=kwargs.get("min_squad_size", 18),
        overseas_limit=kwargs.get("overseas_limit", 8),
        slot_reserve_price=kwargs.get("slot_reserve_price"))
    tiers_by_team = kwargs.pop("role_tiers", None) or {}
    summaries, lots = [], []
    for team in (teams or arr.teams):
        for policy in policies:
            rows, summary = follow_policy(frame, tag_table, team, policy, arrays=arr,
                                          tiers=tiers_by_team.get(team), **kwargs)
            summaries.append(summary)
            lots.append(rows.assign(team=team, policy=policy))
    return pd.DataFrame(summaries), pd.concat(lots, ignore_index=True)


########################################################################
# Market test
########################################################################


def eligible_rows(frame):
    """
    Which rows are teams that could bid. Read from could_bid when the
    frame has it. Frames saved before that column fall back to the label:
    a never-bidder whose upper bound is above base could not bid (no
    slot, overseas room or purse).
    """
    if "could_bid" in frame.columns:
        return frame["could_bid"].astype(bool).to_numpy()
    base = frame["basePrice"].to_numpy(float)
    up = frame["upper_bid"].to_numpy(float) if "upper_bid" in frame else np.full(len(frame), np.inf)
    never = (frame["observation_type"].to_numpy() == "left") if "observation_type" in frame \
        else np.zeros(len(frame), bool)
    ineligible = never & ~frame["winner"].to_numpy(bool) & (up > base * (1 + 1e-4) + 1e-6)
    return ~ineligible


def market_sim(frame, look=None, n_draws=4000, seed=0):
    """
    The simulated auction on every sold lot. One row per sold player:
    base, actual price, buyer, estimate (median simulated price),
    p_contested (share of selling draws with two teams above base),
    war_estimate (median simulated price over those contested draws:
    the size of the war if there is one; NaN if no draw is contested)
    and buyer_rank (the buyer's place by share of draws won). `look`: the
    lookahead rows (run_lookahead output) whose adjustment is added.
    Draws are seeded per lot, so two calls compare on the same noise.
    """
    p = frame.copy()
    p["_elig"] = eligible_rows(p)
    p["_delta"] = 0.0
    if look is not None:
        l = look[["auction_order", "team", "reservation", "value", "eligible"]]
        p = p.merge(l, on=["auction_order", "team"], how="left")
        ok = p["eligible"].fillna(False).astype(bool) & (p["reservation"] > 0)
        p["_elig"] = p["_elig"] & ok
        p["_delta"] = np.where(ok, np.log(np.maximum(p["reservation"], 1e-12)
                                          / p["value"]), 0.0)
    p["auctionPrice"] = pd.to_numeric(p["auctionPrice"], errors="coerce")
    sold = (p[p["winner"].astype(bool) & p["auctionPrice"].notna()]
            .drop_duplicates("playerId").set_index("playerId"))
    rows = []
    for pid, g in p[p["playerId"].isin(sold.index)].groupby("playerId", sort=True):
        g = g.sort_values("team")
        rng = np.random.default_rng([seed, zlib.crc32(str(pid).encode())])
        z = rng.standard_normal((n_draws, len(g)))
        a = rng.standard_normal(n_draws)
        tau = float(g["predicted_tau"].mean()) if "predicted_tau" in g else 0.0
        base = float(g["basePrice"].iloc[0])
        lv = (g["predicted_mu_effective"].to_numpy(float) + g["_delta"].to_numpy(float)
              + g["predicted_sigma"].to_numpy(float) * z + tau * a[:, None])
        lv = np.where(g["_elig"].to_numpy()[None, :], lv, -np.inf)
        top = -np.sort(-lv, axis=1)
        t1 = top[:, 0]
        t2 = top[:, 1] if lv.shape[1] > 1 else np.full(n_draws, -np.inf)
        lb = np.log(base)
        keep = t1 >= lb
        teams = g["team"].to_numpy()
        if keep.any():
            est = float(np.exp(np.median(np.where(t2[keep] > lb, t2[keep], lb))))
            war = t2[keep][t2[keep] > lb]
            pc = float(len(war) / keep.sum())
            war_est = float(np.exp(np.median(war))) if len(war) else np.nan
            wins = np.bincount(np.argmax(lv[keep], axis=1), minlength=len(g))
        else:
            est, pc, war_est, wins = base, 0.0, np.nan, np.zeros(len(g))
        ranked = teams[np.argsort(-wins, kind="stable")]
        buyer = sold.loc[pid, "team"]
        rank = int(np.flatnonzero(ranked == buyer)[0]) + 1 if buyer in teams else len(g) + 1
        rows.append({"playerId": pid, "base": base,
                     "actual": float(sold.loc[pid, "auctionPrice"]), "buyer": buyer,
                     "estimate": est, "p_contested": pc, "war_estimate": war_est,
                     "buyer_rank": rank,
                     "overseas": bool(str(g["isPlayerOverseas"].iloc[0]).lower()
                                      in ("true", "1", "yes"))})
    return pd.DataFrame(rows)


def _auc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.all() or (~label).all():
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    n1 = label.sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(label) - n1)))


def price_metrics(estimate, actual, base, p_contested=None, war_price=None):
    """
    Point-forecast errors on sold lots, overall and on the contested
    ones (sold above base), where a model that says "base" everywhere
    cannot hide:

        MdAPE, medAE, median_log_ratio, mean_abs_log, spearman  all lots
        *_contested   the same on contested lots
        mean_abs_log_atbase   on lots sold at base
        contested_auc         p_contested against contested, when given
        war_size_mean_abs_log mean |log(war_price / price)| on contested
                              lots: the size of the war, given there is
                              one, when war_price is given
    """
    est, act = np.asarray(estimate, float), np.asarray(actual, float)
    base = np.asarray(base, float)
    if len(est) < 3:
        return {"n": int(len(est))}
    lr = np.log(est / act)
    contested = act > base * (1 + 1e-6)
    out = {
        "n": int(len(est)), "share_contested": float(contested.mean()),
        "MdAPE": float(np.median(np.abs(est - act) / act) * 100),
        "medAE": float(np.median(np.abs(est - act))),
        "median_log_ratio": float(np.median(lr)),
        "mean_abs_log": float(np.mean(np.abs(lr))),
        "spearman": float(spearmanr(est, act).correlation),
    }
    if p_contested is not None:
        out["contested_auc"] = _auc(p_contested, contested)
    if contested.any():
        c = contested
        out["medAE_contested"] = float(np.median(np.abs(est[c] - act[c])))
        out["MdAPE_contested"] = float(np.median(np.abs(est[c] - act[c]) / act[c]) * 100)
        out["mean_abs_log_contested"] = float(np.mean(np.abs(lr[c])))
        out["median_log_ratio_contested"] = float(np.median(lr[c]))
        if war_price is not None:
            w = np.asarray(war_price, float)[c]
            ok = np.isfinite(w) & (w > 0)
            out["war_size_mean_abs_log"] = (float(np.mean(np.abs(np.log(w[ok] / act[c][ok]))))
                                            if ok.any() else np.nan)
            out["war_size_n"] = int(ok.sum())
    if (~contested).any():
        out["mean_abs_log_atbase"] = float(np.mean(np.abs(lr[~contested])))
    return out


def market_metrics(sim):
    """The master notebook's headline price metrics, from market_sim rows
    (price_metrics, plus the buyer's rank)."""
    if len(sim) < 3:
        return {"n": int(len(sim))}
    out = price_metrics(sim["estimate"], sim["actual"], sim["base"],
                        p_contested=sim["p_contested"],
                        war_price=sim["war_estimate"] if "war_estimate" in sim else None)
    out["buyer_top1"] = float((sim["buyer_rank"] == 1).mean())
    out["buyer_top3"] = float((sim["buyer_rank"] <= 3).mean())
    return out