"""
The alternating joint training loop: valuation network, lookahead and
residual FQI, fitted against one another.

The network says what a player is worth to a team (mu, sigma) and how
the auction moves that (log phi). The lookahead says what the team
should bid given what it still needs and the money it must keep
(valuation_model/lookahead.py), and the residual FQI layer corrects the
lookahead's ceiling where simulated auctions show it is too timid or
too keen (valuation_model/residual_fqi.py). The loop feeds the bid the
planner would make back into the network as a correction to the
location, delta_RL, so that log phi only has to explain what planning
does not:

    mu_eff = mu + delta_RL + log phi

Cycle 0
    delta_RL = 0. Train the network as usual (train_from_prepared), with
    whatever the config asks for -- for the joint model, the
    role-coupled adjustment head (model.role_head) and the split winner
    likelihood (data.winner_upper: split).

Calibration (joint.calibrate)
    With the cycle-0 network, choose a common scale on the lookahead's
    role / squad / must penalties and its money_weight on the latest
    training edition of the report edition's kind. Each setting is
    scored by the simulated auction (lookahead_backtest.market_sim, the
    notebook's §11b market test) with the delta_RL targets that setting
    gives added to the network's valuations: the mean |log(estimate /
    price)| over sold lots (joint.calibrate_by: market; "ceilings" reads
    the ceilings alone as the market, the PR 13 score). The network
    with no delta_RL is scored beside them for reference.

Cycles 1..cycles
    1. Freeze the intrinsic tower (forward_intrinsic: mu and sigma), and
       the shared effect's tau head (joint.freeze_tau).
    2. Predict every training row; run the lookahead on each training
       edition in season money (damped price updates, joint.price_updates).
       Its inputs are frozen, so it runs once and is reused
       (joint.recompute_lookahead to run it every cycle).
    3. Simulate joint.fqi.episodes auctions on the training editions and
       fit the residual policy (FQI); apply it to every lookahead row to
       get c_RL.
    4. delta_new = damping * delta_prev + (1 - damping) *
                   clip(log(c_RL / v), -clip, clip)
       where the team would bid, v being the planning value the
       lookahead priced the player at, exp(mu + sigma^2 / 2 - kappa
       sigma): the lookahead's own markup or markdown, the adjustment
       §11b's market test applies (joint.delta_scale: value). Where it
       would not (the policy's skip, or a ceiling below the base price)
       the target is one-sided, min(0, log(base / v)): a value above the
       base price is pulled down to it, one below is left alone
       (joint.no_bid_rule; "base" lifts every such row to the base
       price). delta_scale "mu" measures both against mu instead (the
       PR 12-13 targets): v sits about sigma^2 / 2 - kappa sigma ~ 1.0
       above mu, so every row a team would bid on was lifted by ~1.
    5. Fine-tune from the current weights for joint.fine_tune_epochs
       epochs at joint.lr_scale x the base learning rate, with delta_RL
       in mu_eff (only log phi and tau can move).
    Stop early when mean |delta_new - delta_prev| < joint.tol.

The held-out editions get delta_RL the same way, from the lookahead and
the policy fitted on the training editions, which read no outcome of a
held-out lot. Every cycle records the held-out winner medAE, MAD of
log(v_hat / P), Spearman, the uncontested-win bias (median log ratio on
winners nobody bid against) and mean |log phi|, which should shrink as
delta_RL takes over what the planner explains.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch

from input_creation_2.archetypes import ARCHETYPES
from valuation_model.lookahead import LookaheadParams
from valuation_model.lookahead_replay import attach_team_state, run_lookahead
from valuation_model.residual_fqi import (
    EpisodeEdition,
    FQIConfig,
    fit_fqi,
    policy_frame,
    simulate,
)
from valuation_model.war_model import edition_tags, tag_tables_by_edition


JOINT_DEFAULTS = {
    "cycles": 3,
    "fine_tune_epochs": 12,
    "lr_scale": 0.3,
    "damping": 0.5,
    "clip": 1.5,
    "tol": 0.02,
    # Lookahead inside the loop.
    "lookahead_solver": "highs",
    "price_updates": 2,
    "price_refreshes": 8,
    "price_draws": 128,
    # Where the team would not bid: "one_sided" pulls a valuation above
    # the base price down to it and leaves one below it alone; "base"
    # sets every such row to the base price (the first version's rule,
    # which lifted 69-92% of rows in the 21 Dec run).
    "no_bid_rule": "one_sided",
    # What the target is measured against: "value", the lookahead's own
    # planning value (log(c_RL / v)); "mu", the network's location (the
    # PR 12-13 targets, about +1 log too high on every bid row).
    "delta_scale": "value",
    # Choose a common scale on the role / squad / must penalties and
    # money_weight on the latest training edition of the report
    # edition's kind (mega or mini), by how well the simulated auction
    # with that setting's delta_RL reproduces its prices (market_score).
    "calibrate": True,
    "calibrate_scales": [0.1, 0.25, 0.5, 1.0],
    "calibrate_money_weights": [0.5, 1.0, 2.0],
    "calibrate_solver": "greedy",
    # "market": the simulated auction with each setting's delta_RL
    # targets added (market_sim); "ceilings": the ceilings alone.
    "calibrate_by": "market",
    "calibrate_draws": 1000,
    # mu, sigma (and tau, with freeze_tau) are frozen after cycle 0, so
    # the lookahead, which reads only those and the pre-lot state, is
    # the same every cycle: run it once unless asked.
    "freeze_tau": True,
    "recompute_lookahead": False,
    "fqi": {},
}

KEYS = ["auction_year", "auction_order", "team"]


def joint_settings(cfg):
    """The joint block of the config over JOINT_DEFAULTS."""
    out = copy.deepcopy(JOINT_DEFAULTS)
    for k, v in ((cfg or {}).get("joint", {}) or {}).items():
        if k == "fqi" and isinstance(v, dict):
            out["fqi"] = {**out["fqi"], **v}
        else:
            out[k] = v
    return out


def tag_table_from_frames(*frames):
    """
    {auction_year: archetype tag table (playerId x ARCHETYPES, bool)} from
    the role12_* columns the replay engine writes, or None when the frames
    were built without the archetype table. By edition, because with
    data.archetype_tags as_of a player's tags change between auctions.
    """
    cols = [f"role12_{a}" for a in ARCHETYPES]
    parts = [f[["playerId", "auction_year"] + cols] for f in frames
             if f is not None and all(c in f.columns for c in cols)]
    if not parts:
        return None
    return tag_tables_by_edition(pd.concat(parts, ignore_index=True))


def season_frame(model, dataset, device, normalisation):
    """
    evaluate_predictions on `dataset`, in each row's own season's money,
    with the team-state columns the lookahead needs.
    """
    from src.training import denormalise_predictions, price_scale
    from valuation_model.training import evaluate_predictions

    preds = evaluate_predictions(model=model, dataset=dataset, device=device)
    if normalisation == "purse":
        preds = denormalise_predictions(preds, price_scale(dataset.training_df))
    return attach_team_state(preds, dataset.training_df)


def lookahead_by_edition(frame, tag_table, params, settings, min_squad_size,
                         verbose=False):
    """run_lookahead on every edition in `frame`; {year: rows}."""
    from src.training import MEGA_AUCTION_SEASONS

    out = {}
    for year in sorted(frame["auction_year"].unique()):
        f = frame[frame["auction_year"] == year]
        t0 = time.time()
        out[year] = run_lookahead(
            f, edition_tags(tag_table, year), params=params,
            min_squad_size=min_squad_size,
            price_draws=int(settings["price_draws"]),
            price_updates=int(settings["price_updates"]),
            price_refreshes=int(settings["price_refreshes"]),
            mega=int(year) in MEGA_AUCTION_SEASONS)
        if verbose:
            print(f"    lookahead {year}: {f['auction_order'].nunique()} lots "
                  f"in {time.time() - t0:.0f}s", flush=True)
    return out


def policy_rows(frame, lookahead, tag_table, policy, min_squad_size):
    """The residual policy on every edition's lookahead rows, stacked."""
    rows = []
    for year, look in lookahead.items():
        f = frame[frame["auction_year"] == year]
        rows.append(policy_frame(look, f, edition_tags(tag_table, year), policy,
                                 min_squad_size=min_squad_size))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def delta_targets(frame, rows, clip, no_bid_rule="one_sided", scale="value"):
    """
    The per-row delta_RL target, aligned with `frame` (NaN where the
    frame row has no lookahead row).

    scale "value" (the default): where the team would bid, clip(log(c_RL
    / v), -clip, clip), v being the planning value the lookahead priced
    the row at (`rows["value"]`): the lookahead's markup or markdown on
    the network's own valuation, which is what §11b's market test adds.
    scale "mu": log max(c_RL, 1) - mu, the PR 12-13 target. v is about
    exp(mu + 1) at the run's sigma, so it lifts every bid row by ~1.

    A row where the team would not bid (c_RL below the base price) says
    only that the team values the player below base. "one_sided": the
    target is min(0, log(base) - log v) (scale "mu": min(0, log(base) -
    mu - log phi)) -- a valuation already below base is left alone, one
    above it is pulled down to it. "base": log(base) - log v (or - mu),
    which LIFTS every such row to the base price (the first version;
    kept as an ablation).
    """
    if no_bid_rule not in ("one_sided", "base"):
        raise ValueError(f"no_bid_rule must be 'one_sided' or 'base', got {no_bid_rule!r}")
    if scale not in ("value", "mu"):
        raise ValueError(f"delta scale must be 'value' or 'mu', got {scale!r}")
    keyed = frame[KEYS].copy()
    keyed["_row"] = np.arange(len(frame))
    cols = KEYS + ["c_rl"] + (["value"] if scale == "value" else [])
    if scale == "value" and "value" not in rows:
        raise KeyError("delta scale 'value' needs the lookahead's value column")
    m = keyed.merge(rows[cols], on=KEYS, how="left")
    m = m.drop_duplicates("_row").sort_values("_row")
    c_rl = m["c_rl"].to_numpy(float)
    base = pd.to_numeric(frame["basePrice"], errors="coerce").to_numpy(float)
    log_base = np.log(np.maximum(base, 1.0))
    bids = np.isfinite(c_rl) & (c_rl >= base - 1e-9) & (c_rl > 0)
    if scale == "value":
        with np.errstate(divide="ignore", invalid="ignore"):
            log_v = np.log(np.maximum(m["value"].to_numpy(float), 1e-12))
        bid = np.log(np.maximum(c_rl, 1e-12)) - log_v
        no_bid = log_base - log_v
        if no_bid_rule == "one_sided":
            no_bid = np.minimum(0.0, no_bid)
    else:
        mu = frame["predicted_mu"].to_numpy(float)
        bid = np.log(np.maximum(c_rl, 1.0)) - mu
        if no_bid_rule == "one_sided":
            log_phi = (frame["predicted_log_phi"].to_numpy(float)
                       if "predicted_log_phi" in frame else np.zeros(len(frame)))
            no_bid = np.minimum(0.0, log_base - mu - log_phi)
        else:
            no_bid = log_base - mu
    target = np.where(bids, bid, no_bid)
    target = np.clip(target, -float(clip), float(clip))
    return np.where(np.isfinite(c_rl) & np.isfinite(target), target, np.nan)


def market_score(frame, delta=None, n_draws=1000, seed=0):
    """
    The simulated auction (lookahead_backtest.market_sim, §11b's market
    test) on one edition's sold lots, with `delta` (one per frame row,
    NaN read as 0) added to every team's log valuation: the mean
    |log(estimate / price)| as `score`, and the other market metrics.
    """
    from valuation_model.lookahead_backtest import market_metrics, market_sim

    f = frame.copy()
    if delta is not None:
        f["predicted_mu_effective"] = (f["predicted_mu_effective"].to_numpy(float)
                                       + np.nan_to_num(np.asarray(delta, float)))
    mm = market_metrics(market_sim(f, None, n_draws=int(n_draws), seed=seed))
    out = {"score": float(mm.get("mean_abs_log", np.nan))}
    for k in ("median_log_ratio", "MdAPE", "medAE", "spearman", "contested_auc",
              "buyer_top3", "mean_abs_log_contested"):
        out[k] = float(mm[k]) if k in mm and mm[k] is not None else np.nan
    out["sold_lots"] = int(mm.get("n", 0))
    return out


def lookahead_rows(out):
    """run_lookahead rows with c_RL = the ceiling where the team is
    eligible (0 otherwise): the targets before any FQI correction."""
    elig = out["eligible"].fillna(False).astype(bool).to_numpy()
    return out.assign(c_rl=np.where(elig, out["ceiling"].to_numpy(float), 0.0))


def calibration_score(lookahead_out, frame):
    """
    How well one edition's lookahead ceilings reproduce its prices, read
    as a market (each lot sells at the higher of base and the
    second-highest ceiling): the mean |log(predicted / actual)| over
    sold lots, a lot nobody would bid on counting as sold at base. Also
    the share of sold lots predicted at base against the actual share,
    and the buyer's rank.
    """
    from valuation_model.lookahead_replay import _actuals, market_from_ceilings

    bids = lookahead_out[["auction_order", "team", "ceiling", "eligible"]].copy()
    base = (frame.drop_duplicates("auction_order")[["auction_order", "basePrice"]]
                 .assign(basePrice=lambda d: pd.to_numeric(d["basePrice"],
                                                           errors="coerce")))
    bids = bids.merge(base, on="auction_order", how="left")
    bids["ceiling"] = np.where(bids["eligible"].fillna(False).astype(bool),
                               bids["ceiling"], 0.0)
    market = market_from_ceilings(bids, "ceiling")
    m = market.merge(_actuals(frame), on="auction_order", how="inner")
    sold = m[m["sold"].astype(bool) & m["auctionPrice"].notna()]
    if not len(sold):
        return {"score": np.nan, "sold_lots": 0}
    pred = sold["pred_price"].fillna(sold["basePrice"]).to_numpy(float)
    actual = sold["auctionPrice"].to_numpy(float)
    b = sold["basePrice"].to_numpy(float)
    err = np.log(np.maximum(pred, 1e-6) / np.maximum(actual, 1e-6))
    ranks = [r["ranking"].index(r["buyer"]) + 1 for _, r in sold.iterrows()
             if isinstance(r["ranking"], list) and r["buyer"] in r["ranking"]]
    return {
        # The mean, not the median: most mini-auction lots sell at base,
        # and a median is 0 for any setting that prices nearly every lot
        # at base, however badly it misses the wars.
        "score": float(np.mean(np.abs(err))),
        "median_abs_log_err": float(np.median(np.abs(err))),
        "mean_log_bias": float(np.mean(err)),
        "pred_share_at_base": float(np.mean(np.isclose(pred, b))),
        "actual_share_at_base": float(np.mean(np.isclose(actual, b))),
        "buyer_top3": float(np.mean(np.asarray(ranks) <= 3)) if ranks else np.nan,
        "sold_lots": int(len(sold)),
    }


def scaled_params(params, scale, money_weight):
    """params with every penalty times `scale` and money_weight replaced."""
    from dataclasses import replace
    return replace(params,
                   role_penalty=np.asarray(params.role_penalty, float) * float(scale),
                   squad_penalty=float(params.squad_penalty) * float(scale),
                   must_penalty=float(params.must_penalty) * float(scale),
                   money_weight=float(money_weight))


def calibration_edition(train_years, report_years):
    """The latest training edition of the first report edition's kind."""
    from src.training import MEGA_AUCTION_SEASONS

    train_years = sorted(int(y) for y in train_years)
    if not train_years:
        return None
    kind = int(min(report_years)) in MEGA_AUCTION_SEASONS
    same = [y for y in train_years if (y in MEGA_AUCTION_SEASONS) == kind]
    return (same or train_years)[-1]


def calibrate_penalties(frame, tag_table, params, settings, min_squad_size,
                        verbose=False):
    """
    Grid over calibrate_scales x calibrate_money_weights on one edition
    (run_lookahead with calibrate_solver, no damping). Returns (table,
    best params). calibrate_by "market" (the default) scores a setting
    by market_score with the delta_RL targets it gives (delta_targets,
    undamped, with the loop's no_bid_rule and delta_scale); "ceilings"
    by calibration_score. The table's first row is the network alone
    (no delta_RL), for reference: it is never chosen.
    """
    from dataclasses import replace
    from src.training import MEGA_AUCTION_SEASONS

    year = int(frame["auction_year"].iloc[0])
    by = str(settings.get("calibrate_by", "market"))
    if by not in ("market", "ceilings"):
        raise ValueError(f"calibrate_by must be 'market' or 'ceilings', got {by!r}")
    draws = int(settings.get("calibrate_draws", 1000))
    rule = str(settings.get("no_bid_rule", "one_sided"))
    scale_kind = str(settings.get("delta_scale", "value"))
    rows, best, best_score = [], params, np.inf
    if by == "market":
        sc = market_score(frame, None, n_draws=draws)
        sc.update(edition=year, setting="network", penalty_scale=np.nan,
                  money_weight=np.nan, seconds=0.0)
        rows.append(sc)
        if verbose:
            print(f"    calibrate {year}: network alone: score {sc['score']:.3f}", flush=True)
    for scale in settings["calibrate_scales"]:
        for alpha in settings["calibrate_money_weights"]:
            p = replace(scaled_params(params, scale, alpha),
                        solver=str(settings.get("calibrate_solver") or params.solver))
            t0 = time.time()
            out = run_lookahead(frame, edition_tags(tag_table, year), params=p,
                                min_squad_size=min_squad_size,
                                price_draws=int(settings["price_draws"]),
                                mega=year in MEGA_AUCTION_SEASONS)
            ceil = calibration_score(out, frame)
            if by == "market":
                target = delta_targets(frame, lookahead_rows(out), settings["clip"],
                                       rule, scale_kind)
                sc = market_score(frame, target, n_draws=draws)
                fin = target[np.isfinite(target)]
                sc.update(ceiling_score=ceil.get("score", np.nan),
                          mean_target=float(np.mean(fin)) if len(fin) else np.nan,
                          share_target_at_clip=float(np.mean(
                              np.abs(fin) >= float(settings["clip"]) - 1e-9)) if len(fin) else np.nan)
            else:
                sc = ceil
            sc.update(edition=year, setting="lookahead", penalty_scale=float(scale),
                      money_weight=float(alpha), seconds=round(time.time() - t0, 1))
            rows.append(sc)
            if np.isfinite(sc["score"]) and sc["score"] < best_score:
                best_score = sc["score"]
                best = scaled_params(params, scale, alpha)
            if verbose:
                print(f"    calibrate {year}: scale {scale} alpha {alpha}: "
                      f"score {sc['score']:.3f} in {sc['seconds']}s", flush=True)
    return pd.DataFrame(rows), best


def cycle_metrics(preds, cycle, change=np.nan, extra=None):
    """The held-out numbers the loop tracks, for one cycle."""
    from src.experiments import summarize_predictions

    s = summarize_predictions(preds)
    won = preds[preds["winner"].astype(bool) & preds["auctionPrice"].notna()]
    row = {
        "cycle": int(cycle),
        "winner_medAE": s.get("winner_medAE"),
        "winner_mad_log_ratio": s.get("winner_mad_log_ratio"),
        "winner_median_log_ratio": s.get("winner_median_log_ratio"),
        "winner_spearman": s.get("winner_spearman"),
        "mean_abs_log_phi": float(np.mean(np.abs(preds["predicted_log_phi"]))),
        "mean_abs_delta_rl": float(np.mean(np.abs(
            preds.get("predicted_delta_rl", pd.Series(0.0, index=preds.index))))),
        "delta_change": float(change),
    }
    if "contested_lot" in won.columns and len(won):
        un = won[~won["contested_lot"].astype(bool)]
        if len(un):
            lr = np.log(np.clip(un["predicted_median_value"], 1e-3, None)
                        / np.clip(un["auctionPrice"], 1e-3, None))
            row["uncontested_bias"] = float(np.median(lr))
            row["n_uncontested"] = int(len(un))
    row.update(extra or {})
    return row


def train_joint(prep, seed=None, cfg=None, archetype_df=None, verbose=True):
    """
    Cycle 0 (train_from_prepared), then up to joint.cycles rounds of
    lookahead + FQI + fine-tuning, as in the module docstring.

    Returns train_from_prepared's result with the final model and
    held-out predictions, plus:
        joint_history   one row per cycle (held-out metrics, delta change)
        joint_policy    the last fitted ResidualPolicy
        joint_lookahead held-out lookahead + policy rows (last cycle)
        joint_episodes  the last cycle's episode summaries
        joint_settings  the settings used
        joint_fine_tune_history  train()'s history of each cycle's fine-tune
        joint_cycle0_predictions held-out predictions after cycle 0 (role
                        head and winner likelihood, before any delta_RL)
        joint_calibration the penalty / alpha grid (calibrate_penalties)
        joint_params    the lookahead parameters the loop used
    """
    from src import training as T
    from valuation_model.training import train as train_epochs

    cfg = cfg if cfg is not None else T.config
    settings = joint_settings(cfg)
    fqi_cfg = FQIConfig(**{k: v for k, v in settings["fqi"].items()
                           if k in FQIConfig.__dataclass_fields__})
    t_start = time.time()

    result = T.train_from_prepared(prep, seed=seed)
    model = result["model"]
    train_ds, val_ds = result["train_dataset"], result["val_dataset"]
    device = next(model.parameters()).device
    norm = result.get("price_normalisation", "none")

    tag_table = tag_table_from_frames(train_ds.training_df, val_ds.training_df)
    if tag_table is None:
        from input_creation_2.archetypes import build_archetype_tags
        if archetype_df is None:
            archetype_df = T.default_archetype_df()
        tag_table = build_archetype_tags(archetype_df)

    params = LookaheadParams.from_config(cfg)
    if settings.get("lookahead_solver"):
        from dataclasses import replace
        params = replace(params, solver=str(settings["lookahead_solver"]))
    tiers = ((cfg.get("lookahead", {}) or {}).get("role_tiers") or {})
    from valuation_model.lookahead_replay import team_params
    per_team = {}

    def params_for(team):
        if team not in per_team:
            per_team[team] = team_params(params, tiers.get(team))
        return per_team[team]

    min_squad = int(((cfg.get("data", {}) or {}).get("min_squad_size") or 18))

    cycle0_predictions = result["val_predictions"]
    history = [cycle_metrics(result["val_predictions"], 0,
                             extra={"seconds": round(time.time() - t_start, 1)})]
    if verbose:
        print(f"  joint cycle 0: {history[-1]}", flush=True)

    # Freeze forward_intrinsic for every later cycle (and the shared
    # effect's tau head with freeze_tau, so the lookahead's inputs --
    # mu, sigma, tau and the pre-lot state -- stay exactly fixed).
    for p in model.intrinsic.parameters():
        p.requires_grad_(False)
    if settings.get("freeze_tau", True) and getattr(model, "shared_effect", False):
        for p in model.shared.parameters():
            p.requires_grad_(False)
    exact_reuse = bool(settings.get("freeze_tau", True)) or not getattr(
        model, "shared_effect", False)

    # Penalties and alpha, chosen on the latest training edition of the
    # report edition's kind with the cycle-0 network.
    calibration = None
    if settings.get("calibrate", True):
        t0 = time.time()
        frame0 = season_frame(model, train_ds, device, norm)
        cal_year = calibration_edition(frame0["auction_year"].unique(),
                                       val_ds.training_df["auction_year"].unique())
        if cal_year is not None:
            calibration, params = calibrate_penalties(
                frame0[frame0["auction_year"] == cal_year], tag_table, params,
                settings, min_squad, verbose=verbose)
            per_team.clear()
            cand = calibration[calibration["setting"] != "network"]
            best = cand.loc[cand["score"].idxmin()]
            net = calibration[calibration["setting"] == "network"]
            history[0].update(calibration_edition=int(cal_year),
                              penalty_scale=float(best["penalty_scale"]),
                              money_weight=float(best["money_weight"]),
                              calibration_score=float(best["score"]),
                              calibration_network_score=(float(net["score"].iloc[0])
                                                         if len(net) else np.nan),
                              seconds_calibration=round(time.time() - t0, 1))
            if verbose:
                print(f"  joint: penalties x{best['penalty_scale']}, alpha "
                      f"{best['money_weight']} (chosen on {cal_year}, score "
                      f"{best['score']:.3f}; network alone "
                      f"{history[0]['calibration_network_score']:.3f})", flush=True)

    delta_tr = np.zeros(len(train_ds))
    delta_va = np.zeros(len(val_ds))
    criterion = T.build_criterion(cfg)
    ft_cfg = copy.deepcopy(cfg)
    ft_cfg["training"]["learning_rate"] = (
        float(cfg["training"].get("learning_rate", 3e-4))
        * float(settings["lr_scale"]))
    damping = float(settings["damping"])
    policy, look_va_rows, episodes = None, None, None
    look_tr = look_va = None
    fine_tune = []
    no_bid_rule = str(settings.get("no_bid_rule", "one_sided"))
    delta_scale = str(settings.get("delta_scale", "value"))

    for cycle in range(1, int(settings["cycles"]) + 1):
        t0 = time.time()
        frame_tr = season_frame(model, train_ds, device, norm)
        frame_va = season_frame(model, val_ds, device, norm)
        if (look_tr is None or settings.get("recompute_lookahead", False)
                or not exact_reuse):
            look_tr = lookahead_by_edition(frame_tr, tag_table, params, settings,
                                           min_squad, verbose=verbose)
            look_va = lookahead_by_edition(frame_va, tag_table, params, settings,
                                           min_squad, verbose=verbose)
        t_look = time.time() - t0

        from src.training import MEGA_AUCTION_SEASONS
        editions = [
            EpisodeEdition(frame_tr[frame_tr["auction_year"] == y],
                           edition_tags(tag_table, y),
                           mega=int(y) in MEGA_AUCTION_SEASONS,
                           min_squad_size=min_squad)
            for y in sorted(frame_tr["auction_year"].unique())
        ]
        data, episodes = simulate(editions, params_for, fqi_cfg,
                                  seed=int(seed or 0) * 1000 + cycle,
                                  verbose=verbose)
        policy = fit_fqi(data, fqi_cfg, seed=int(seed or 0))
        t_fqi = time.time() - t0 - t_look

        rows_tr = policy_rows(frame_tr, look_tr, tag_table, policy, min_squad)
        rows_va = policy_rows(frame_va, look_va, tag_table, policy, min_squad)
        look_va_rows = rows_va

        target_tr = delta_targets(frame_tr, rows_tr, settings["clip"], no_bid_rule,
                                  delta_scale)
        target_va = delta_targets(frame_va, rows_va, settings["clip"], no_bid_rule,
                                  delta_scale)
        new_tr = np.where(np.isfinite(target_tr),
                          damping * delta_tr + (1 - damping) * target_tr, delta_tr)
        new_va = np.where(np.isfinite(target_va),
                          damping * delta_va + (1 - damping) * target_va, delta_va)
        change = float(np.mean(np.abs(new_tr - delta_tr))) if len(new_tr) else 0.0
        delta_tr, delta_va = new_tr, new_va
        train_ds.set_delta_rl(delta_tr)
        val_ds.set_delta_rl(delta_va)

        optimizer = T.build_optimizer(model, ft_cfg)
        ft_history = train_epochs(
            model=model, train_loader=result["train_loader"],
            criterion=criterion, optimizer=optimizer, device=device,
            epochs=int(settings["fine_tune_epochs"]),
            valid_loader=result["val_loader"],
            max_grad_norm=cfg["training"].get("max_grad_norm", 5.0),
            patience=None, restore_best=False)
        fine_tune.append(ft_history)

        preds = season_frame(model, val_ds, device, norm)
        acts = rows_tr["fqi_action"] if "fqi_action" in rows_tr else pd.Series([])
        decided = acts[acts >= 0]
        finite_deltas = (rows_tr["delta"].replace(-np.inf, np.nan).to_numpy(float)
                         if "delta" in rows_tr else np.array([np.nan]))
        history.append(cycle_metrics(preds, cycle, change, extra={
            "share_bid_rows": float((rows_tr["c_rl"] > 0).mean()) if len(rows_tr) else np.nan,
            "share_target_at_clip": float(np.mean(
                np.abs(target_tr[np.isfinite(target_tr)]) >= float(settings["clip"]) - 1e-9))
                if np.isfinite(target_tr).any() else np.nan,
            "train_decisions": int(len(decided)),
            "share_skip": float((decided == 0).mean()) if len(decided) else np.nan,
            "mean_delta_action": (float(np.nanmean(finite_deltas))
                                  if np.isfinite(finite_deltas).any() else np.nan),
            "fqi_transitions": int(policy.n_transitions),
            "episode_return": float(episodes["episode_return"].mean()),
            "seconds_lookahead": round(t_look, 1),
            "seconds_fqi": round(t_fqi, 1),
            "seconds": round(time.time() - t0, 1),
        }))
        if verbose:
            print(f"  joint cycle {cycle}: {history[-1]}", flush=True)
        if change < float(settings["tol"]):
            break

    val_predictions = season_frame(model, val_ds, device, norm)
    result.update(
        model=model,
        val_predictions=val_predictions,
        joint_history=pd.DataFrame(history),
        joint_policy=policy,
        joint_lookahead=look_va_rows,
        joint_episodes=episodes,
        joint_settings=settings,
        joint_delta_train=delta_tr,
        joint_delta_val=delta_va,
        joint_fine_tune_history=fine_tune,
        joint_cycle0_predictions=cycle0_predictions,
        joint_calibration=calibration,
        joint_params={k: (v.tolist() if isinstance(v, np.ndarray) else v)
                      for k, v in vars(params).items()},
        epochs_trained=result.get("epochs_trained", 0) + sum(
            len(h.get("train", [])) for h in fine_tune),
    )
    return result
