"""
Run the single-team lookahead (valuation_model/lookahead.py) over a
replayed auction, lot by lot, for every team.

Input: one edition's prediction frame, one row per (lot, team), as
evaluate_predictions returns it, with the team-state columns the replay
engine wrote (attach_team_state copies the ones evaluate_predictions
leaves out). Output: one row per (lot, team) with the team's value, the
price it would expect to pay, its lookahead ceiling and the two numbers
behind it -- the price of its money and the need relief.

No future information
---------------------
At lot i a team may use only what it knew before lot i:

* its own state, read from its row at lot i (a pre-sale snapshot);
* the auction list from lot i on -- who is still to come, base prices,
  role tags, overseas flags. The list is published before the auction;
* the network's INTRINSIC valuations (predicted_mu, predicted_sigma,
  predicted_tau) of the players still to come. Those are functions of
  the player, the team embedding and pre-auction features only.

It never reads auctionPrice, winner, auctionStatus or bids of any lot,
and never reads predicted_mu_effective or the team state of a LATER
lot, since both move with purchases made after lot i. The tests check
this by perturbing every one of those columns on future lots.

Rivals' eligibility for a future lot (a free slot, overseas room, a
maximum bid at or above the base price) is judged from their state at
lot i, for the same reason.

The price a team expects to pay
-------------------------------
For a future lot j, team k pays what it takes to beat every other
eligible team: max(base_j, the highest rival value). That is simulated
from the model's own distributions with the shared lot effect,

    log v_jk' = mu_jk' + a_j + e_jk',  a_j ~ N(0, tau_j^2),
                                        e_jk' ~ N(0, sigma_jk'^2),

and the median over draws is the planning price. Common random numbers
are drawn once per edition, so the forecasts move smoothly from lot to
lot as rivals drop out. `rival_shift` moves every rival's log value
(a calibration knob, 0 by default).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from input_creation_2.archetypes import ARCHETYPE_TARGETS, tags_for
from valuation_model.lookahead import (
    NUM_ROLES,
    ROLES,
    LookaheadParams,
    Pool,
    TeamState,
    continuation_value,
    reservation_price,
    risk_adjusted_value,
)


REQUIRED_COLUMNS = (
    "auction_order", "playerId", "team", "basePrice", "isPlayerOverseas",
    "remaining_purse", "remaining_slots", "players_bought",
    "overseas_bought", "predicted_mu", "predicted_sigma",
)

# Team-state columns evaluate_predictions does not carry. None of them
# is money, so they are unaffected by price normalisation and can be
# copied straight from the dataset's training frame.
STATE_COLUMNS = (
    ("overseas_bought", "players_bought", "remaining_slots")
    + tuple(f"{a}_needed" for a in ROLES)
    + tuple(f"{a}_bought" for a in ROLES)
)


def attach_team_state(preds, training_df, columns=STATE_COLUMNS):
    """
    Copy the non-money team-state columns from the dataset's training
    frame onto evaluate_predictions' output. The two are row-aligned
    (evaluate_predictions keeps dataset order). Money columns
    (remaining_purse, basePrice) are taken from `preds`, which
    denormalise_predictions has already put back in season money.
    """
    if len(preds) != len(training_df):
        raise ValueError(
            f"preds has {len(preds)} rows and training_df {len(training_df)}; "
            f"they must be the same dataset in the same order")
    out = preds.copy()
    src = training_df.reset_index(drop=True)
    for c in columns:
        if c in src.columns and c not in out.columns:
            out[c] = src[c].to_numpy()
    return out


def _flag(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() in ("true", "1", "yes", "y")


def role_matrix(player_ids, tag_table):
    """(L, R) 0/1 archetype tags per player, from build_archetype_tags."""
    out = np.zeros((len(player_ids), NUM_ROLES))
    for i, pid in enumerate(player_ids):
        for a in tags_for(tag_table, pid):
            out[i, ROLES.index(a)] = 1.0
    return out


def _deficits(rows, targets):
    needed = [f"{a}_needed" for a in ROLES]
    bought = [f"{a}_bought" for a in ROLES]
    if all(c in rows.columns for c in needed):
        return rows[needed].to_numpy(float)
    if all(c in rows.columns for c in bought):
        t = np.array([float(targets.get(a, 0)) for a in ROLES])
        return np.maximum(t[None, :] - rows[bought].to_numpy(float), 0.0)
    raise KeyError(
        "the frame needs the archetype `<tag>_needed` (or `<tag>_bought`) "
        "columns; build it with the archetype table and use attach_team_state")


class EditionArrays:
    """One edition's frame as (lot, team) arrays, with gaps filled."""

    def __init__(self, frame, tag_table, targets=None, min_squad_size=18,
                 overseas_limit=8, slot_reserve_price=None):
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            raise KeyError(f"lookahead frame is missing columns: {missing}")
        if "auction_year" in frame.columns and frame["auction_year"].nunique() > 1:
            raise ValueError("run the lookahead one edition at a time")

        targets = targets or ARCHETYPE_TARGETS
        f = frame.copy()
        f["basePrice"] = pd.to_numeric(f["basePrice"], errors="coerce")
        f["remaining_purse"] = pd.to_numeric(f["remaining_purse"], errors="coerce")

        lots = (f.sort_values("auction_order")
                 .drop_duplicates("auction_order")[
                     ["auction_order", "playerId", "basePrice", "isPlayerOverseas"]]
                 .reset_index(drop=True))
        if lots["basePrice"].isna().any():
            raise ValueError("every lot needs a numeric basePrice")
        teams = sorted(f["team"].unique())

        self.order = lots["auction_order"].to_numpy()
        self.player_id = lots["playerId"].to_numpy()
        self.base = lots["basePrice"].to_numpy(float)
        self.overseas = np.array([_flag(v) for v in lots["isPlayerOverseas"]])
        self.roles = role_matrix(self.player_id, tag_table)
        self.teams = teams
        self.year = (f["auction_year"].iloc[0]
                     if "auction_year" in f.columns else None)

        L, K = len(lots), len(teams)
        lot_ix = {o: i for i, o in enumerate(self.order)}
        team_ix = {t: k for k, t in enumerate(teams)}
        li = f["auction_order"].map(lot_ix).to_numpy()
        ki = f["team"].map(team_ix).to_numpy()

        self.has_row = np.zeros((L, K), dtype=bool)
        self.has_row[li, ki] = True

        def grid(values):
            g = np.full((L, K), np.nan)
            g[li, ki] = np.asarray(values, float)
            return g

        # Intrinsic valuation of each player to each team. A team's row
        # is missing only where it could not bid on an unsold lot; the
        # lot's mean over teams stands in (the intrinsic tower differs by
        # team only through the embedding).
        mu = grid(f["predicted_mu"])
        sig = grid(f["predicted_sigma"])
        tau = grid(f["predicted_tau"]) if "predicted_tau" in f else np.zeros((L, K))
        for g in (mu, sig, tau):
            lot_mean = np.nanmean(np.where(np.isnan(g), np.nan, g), axis=1)
            fill = np.where(np.isnan(lot_mean), 0.0, lot_mean)
            g[:] = np.where(np.isnan(g), fill[:, None], g)
        self.mu = mu
        self.sigma = sig
        self.tau = np.nanmean(tau, axis=1)  # one tau per lot
        self.sigma_total = np.sqrt(sig ** 2 + self.tau[:, None] ** 2)

        # Team state before each lot. A team's state changes only at a
        # lot where it has a row (it bought there), so its row at the
        # NEXT lot it appears on is exactly its state at a gap: back-fill,
        # then forward-fill the tail.
        def state_grid(values):
            g = pd.DataFrame(grid(values))
            return g.bfill().ffill().to_numpy()

        self.purse = state_grid(f["remaining_purse"])
        self.slots = state_grid(f["remaining_slots"])
        self.bought = state_grid(f["players_bought"])
        self.overseas_bought = state_grid(f["overseas_bought"])
        defs = _deficits(f, targets)
        self.deficit = np.stack(
            [state_grid(defs[:, m]) for m in range(NUM_ROLES)], axis=-1)

        self.min_squad_size = int(min_squad_size)
        self.overseas_limit = int(overseas_limit)
        self.reserve = float(slot_reserve_price if slot_reserve_price is not None
                             else np.nanmin(self.base))
        self.squad_short = np.maximum(self.min_squad_size - self.bought, 0)
        self.max_bid = self.purse - self.reserve * np.maximum(
            self.min_squad_size - self.bought - 1, 0)
        self.overseas_room = np.maximum(self.overseas_limit - self.overseas_bought, 0)

    def team_state(self, i, k):
        return TeamState(
            purse=float(self.purse[i, k]),
            slots=int(self.slots[i, k]),
            overseas=int(self.overseas_room[i, k]),
            deficit=self.deficit[i, k].copy(),
            squad_short=int(self.squad_short[i, k]),
            max_bid=float(self.max_bid[i, k]),
        )

    def eligible_now(self, i):
        """(L, K): could team k bid on lot j, judged from its state at lot i."""
        slots = self.slots[i] > 0
        os_ok = (~self.overseas[:, None]) | (self.overseas_room[i][None, :] > 0)
        afford = self.max_bid[i][None, :] >= self.base[:, None] - 1e-9
        return slots[None, :] & os_ok & afford


def price_to_beat(arrays, i, future, draws_z, draws_a, rival_shift=0.0):
    """
    (M, K) median price team k would pay for each future lot: the base
    price or the highest eligible rival's simulated value, whichever is
    higher. Rivals' eligibility comes from their state at lot i.
    """
    if len(future) == 0:
        return np.zeros((0, len(arrays.teams)))
    mu = arrays.mu[future] + rival_shift
    lv = (mu[None] + arrays.sigma[future][None] * draws_z[:, future]
          + arrays.tau[future][None, :, None] * draws_a[:, future, None])
    elig = arrays.eligible_now(i)[future]
    lv = np.where(elig[None], lv, -np.inf)

    K = lv.shape[2]
    if K == 1:
        others = np.full(lv.shape, -np.inf)
    else:
        part = np.argsort(-lv, axis=2)
        top1 = np.take_along_axis(lv, part[:, :, :1], axis=2)
        top2 = np.take_along_axis(lv, part[:, :, 1:2], axis=2)
        is_top = part[:, :, :1] == np.arange(K)[None, None, :]
        others = np.where(is_top, top2, top1)

    lb = np.log(arrays.base[future])[None, :, None]
    price = np.exp(np.median(np.maximum(others, lb), axis=0))
    return price


def run_lookahead(frame, tag_table, params=None, targets=None,
                  min_squad_size=18, overseas_limit=8,
                  slot_reserve_price=None, price_draws=256, rival_shift=0.0,
                  seed=0, verbose=False):
    """
    The lookahead ceiling of every eligible team on every lot of one
    edition. Returns one row per (lot, team):

        auction_year, auction_order, playerId, team, eligible,
        value            this team's planning value of the player
        price_to_beat    median price it would pay to beat the field
        reservation      the indifference price
        ceiling          reservation if it reaches base, else 0
        log_markdown     log(ceiling / value): what saving for needs
                         (negative) or a scarce need (positive) does
        need_relief      V(after, full purse) - V(now)
        money_dual       pi, the price of the team's money
        continuation     V(now)
        solves, method
    """
    params = params or LookaheadParams()
    arr = EditionArrays(frame, tag_table, targets=targets,
                        min_squad_size=min_squad_size,
                        overseas_limit=overseas_limit,
                        slot_reserve_price=slot_reserve_price)
    L, K = arr.mu.shape
    rng = np.random.default_rng(seed)
    draws_z = rng.standard_normal((int(price_draws), L, K))
    draws_a = rng.standard_normal((int(price_draws), L))
    value = risk_adjusted_value(arr.mu, arr.sigma_total, params.kappa)

    records = []
    started = time.time()
    for i in range(L):
        future = np.arange(i + 1, L)
        prices = price_to_beat(arr, i, future, draws_z, draws_a, rival_shift)
        here = price_to_beat(arr, i, np.array([i]), draws_z, draws_a,
                             rival_shift)[0]
        elig_i = arr.eligible_now(i)[i]
        for k, team in enumerate(arr.teams):
            row = {
                "auction_year": arr.year,
                "auction_order": arr.order[i],
                "playerId": arr.player_id[i],
                "team": team,
                "has_row": bool(arr.has_row[i, k]),
                "value": float(value[i, k]),
                "price_to_beat": float(here[k]),
            }
            if not elig_i[k]:
                row.update(eligible=False, reservation=0.0, ceiling=0.0,
                           need_relief=np.nan, money_dual=np.nan,
                           continuation=np.nan, solves=0, method="ineligible")
                records.append(row)
                continue
            pool = Pool(value=value[future, k], price=prices[:, k],
                        roles=arr.roles[future], overseas=arr.overseas[future])
            state = arr.team_state(i, k)
            c = reservation_price(value[i, k], arr.roles[i], arr.overseas[i],
                                  arr.base[i], state, pool, params)
            row.update(eligible=c.eligible, reservation=c.reservation,
                       ceiling=c.ceiling, need_relief=c.need_relief,
                       money_dual=c.money_dual, continuation=c.continuation,
                       solves=c.solves, method=c.method)
            records.append(row)
        if verbose and (i + 1) % 25 == 0:
            print(f"lookahead: lot {i + 1}/{L}, {time.time() - started:.0f}s")

    out = pd.DataFrame.from_records(records)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["log_markdown"] = np.where(
            out["ceiling"] > 0, np.log(out["ceiling"] / out["value"]), np.nan)
    # Plain values only: pandas compares attrs on merge/concat, and an
    # array-valued field makes that comparison ambiguous.
    out.attrs["lookahead_params"] = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in vars(params).items()
    }
    return out


########################################################################
# Reading the ceilings as a market
########################################################################


def market_from_ceilings(lots, column="ceiling"):
    """
    Per lot: the predicted buyer is the team with the highest bid at or
    above base; the predicted price is max(base, second-highest bid).
    `lots` has auction_order, team, basePrice and `column`.
    """
    rows = []
    for order, g in lots.groupby("auction_order", sort=True):
        base = float(g["basePrice"].iloc[0])
        bids = g[g[column] >= base - 1e-9].sort_values(column, ascending=False)
        if bids.empty:
            rows.append({"auction_order": order, "pred_sold": False,
                         "pred_buyer": None, "pred_price": np.nan,
                         "ranking": []})
            continue
        second = float(bids[column].iloc[1]) if len(bids) > 1 else base
        rows.append({
            "auction_order": order, "pred_sold": True,
            "pred_buyer": bids["team"].iloc[0],
            "pred_price": max(base, second),
            "ranking": list(g.sort_values(column, ascending=False)["team"]),
        })
    return pd.DataFrame(rows)


def _actuals(frame):
    f = frame.copy()
    f["auctionPrice"] = pd.to_numeric(f.get("auctionPrice"), errors="coerce")
    winners = f[f["winner"].astype(bool)] if "winner" in f else f.iloc[:0]
    lots = f.drop_duplicates("auction_order")[["auction_order", "playerId",
                                               "basePrice", "auctionPrice"]]
    status = (f.drop_duplicates("auction_order")
               .set_index("auction_order").get("auctionStatus"))
    lots = lots.merge(
        winners.drop_duplicates("auction_order")[["auction_order", "team"]]
               .rename(columns={"team": "buyer"}),
        on="auction_order", how="left")
    if status is not None:
        lots["sold"] = lots["auction_order"].map(
            status.astype(str).str.lower().eq("sold"))
    else:
        lots["sold"] = lots["buyer"].notna()
    return lots


def price_buyer_metrics(market, actuals):
    """Price error on sold lots, buyer rank, and sold/unsold accuracy."""
    m = market.merge(actuals, on="auction_order", how="inner")
    sold = m[m["sold"].astype(bool) & m["auctionPrice"].notna()]
    out = {"lots": int(len(m)), "sold_lots": int(len(sold))}
    priced = sold[sold["pred_price"].notna()]
    if len(priced):
        err = np.log(priced["pred_price"] / priced["auctionPrice"])
        out.update({
            "price_median_abs_log_err": float(np.median(np.abs(err))),
            "price_mean_log_bias": float(np.mean(err)),
            "price_medAE_lakh": float(np.median(
                np.abs(priced["pred_price"] - priced["auctionPrice"]))),
            "price_coverage": float(len(priced) / max(len(sold), 1)),
        })
    ranks = []
    for _, r in sold.iterrows():
        if isinstance(r["ranking"], list) and r["buyer"] in r["ranking"]:
            ranks.append(r["ranking"].index(r["buyer"]) + 1)
    if ranks:
        rk = np.asarray(ranks, float)
        out.update({"buyer_top1": float(np.mean(rk == 1)),
                    "buyer_top3": float(np.mean(rk <= 3)),
                    "buyer_mrr": float(np.mean(1.0 / rk))})
    out["sold_accuracy"] = float(np.mean(
        m["pred_sold"].astype(bool) == m["sold"].astype(bool)))
    return out


def compare_with_model(lookahead_out, frame):
    """
    Price and buyer metrics for three ways of reading one edition:

      lookahead   the lookahead ceilings
      effective   exp(predicted_mu_effective), the model's current bids
      intrinsic   exp(predicted_mu), no auction adjustment at all

    All three use the same eligibility (from each team's state at the
    lot) and the same market rule, so the rows differ only in the bids.
    """
    actual = _actuals(frame)
    elig = lookahead_out[["auction_order", "team", "eligible"]]
    base = frame.drop_duplicates("auction_order")[["auction_order", "basePrice"]]
    base = base.assign(basePrice=pd.to_numeric(base["basePrice"], errors="coerce"))

    def read(bids, column):
        b = bids.merge(elig, on=["auction_order", "team"], how="left")
        b = b.merge(base, on="auction_order", how="left")
        b[column] = np.where(b["eligible"].fillna(False), b[column], 0.0)
        return price_buyer_metrics(market_from_ceilings(b, column), actual)

    rows = {"lookahead": read(lookahead_out[["auction_order", "team", "ceiling"]],
                              "ceiling")}
    for name, col in (("effective", "predicted_mu_effective"),
                      ("intrinsic", "predicted_mu")):
        if col in frame.columns:
            bids = frame[["auction_order", "team", col]].copy()
            bids["bid"] = np.exp(bids[col].astype(float))
            rows[name] = read(bids[["auction_order", "team", "bid"]], "bid")
    return pd.DataFrame(rows).T


def calibrate(frame, tag_table, base_params=None, penalty_scales=(0.5, 1, 2, 4),
              money_weights=(0.5, 1.0, 2.0), metric="price_median_abs_log_err",
              **run_kwargs):
    """
    Grid search over a common scale on the role and squad penalties and
    over alpha, on ONE edition (use the edition before the one you
    report, as the budget protocol does). Returns (table, best params).
    """
    from dataclasses import replace

    base_params = base_params or LookaheadParams()
    rows, best, best_score = [], base_params, np.inf
    for s in penalty_scales:
        for a in money_weights:
            p = replace(base_params,
                        role_penalty=np.asarray(base_params.role_penalty) * s,
                        squad_penalty=base_params.squad_penalty * s,
                        money_weight=a)
            out = run_lookahead(frame, tag_table, params=p, **run_kwargs)
            m = compare_with_model(out, frame).loc["lookahead"].to_dict()
            m.update(penalty_scale=s, money_weight=a)
            rows.append(m)
            score = m.get(metric, np.inf)
            if np.isfinite(score) and score < best_score:
                best, best_score = p, score
    return pd.DataFrame(rows), best


def lookahead_for_result(result, config=None, archetype_df=None, params=None,
                         verbose=False, **run_kwargs):
    """
    Run the lookahead on a trained holdout run, edition by edition.

    result : what run_training_pipeline_with_holdout / train_from_prepared
             return (needs val_predictions and val_dataset)
    config : the loaded config; its `lookahead` block gives the params
             and data.min_squad_size the minimum squad
    Returns (lookahead rows for every held-out edition, comparison table
    with one block per edition).
    """
    from input_creation_2.archetypes import build_archetype_tags

    if archetype_df is None:
        from src.training import default_archetype_df
        archetype_df = default_archetype_df()
    tag_table = build_archetype_tags(archetype_df)

    config = config or {}
    params = params or LookaheadParams.from_config(config)
    data_cfg = config.get("data", {}) or {}
    run_kwargs.setdefault("min_squad_size",
                          data_cfg.get("min_squad_size", 18) or 18)
    look_cfg = config.get("lookahead", {}) or {}
    run_kwargs.setdefault("price_draws", look_cfg.get("price_draws", 256))
    run_kwargs.setdefault("rival_shift", look_cfg.get("rival_shift", 0.0))

    preds = attach_team_state(result["val_predictions"],
                              result["val_dataset"].training_df)
    outs, tables = [], []
    years = (sorted(preds["auction_year"].unique())
             if "auction_year" in preds else [None])
    for year in years:
        frame = preds if year is None else preds[preds["auction_year"] == year]
        out = run_lookahead(frame, tag_table, params=params, verbose=verbose,
                            **run_kwargs)
        table = compare_with_model(out, frame)
        table.insert(0, "auction_year", year)
        outs.append(out)
        tables.append(table)
    return pd.concat(outs, ignore_index=True), pd.concat(tables)
