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

Cycles 1..cycles
    1. Freeze the intrinsic tower (forward_intrinsic: mu and sigma).
    2. Predict every training row; run the lookahead on each training
       edition in season money (damped price updates, joint.price_updates).
    3. Simulate joint.fqi.episodes auctions on the training editions and
       fit the residual policy (FQI); apply it to every lookahead row to
       get c_RL.
    4. delta_new = damping * delta_prev + (1 - damping) *
                   clip(log max(c_RL, 1) - mu, -clip, clip),
       with log(max(base, 1)) - mu in place of log c_RL where the team
       would not bid (the policy's skip, or a ceiling below the base
       price).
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
    The archetype tag table (playerId x ARCHETYPES, bool) from the
    role12_* columns the replay engine writes, or None when the frames
    were built without the archetype table.
    """
    cols = [f"role12_{a}" for a in ARCHETYPES]
    parts = [f[["playerId"] + cols] for f in frames
             if f is not None and all(c in f.columns for c in cols)]
    if not parts:
        return None
    t = (pd.concat(parts, ignore_index=True)
           .drop_duplicates("playerId", keep="last")
           .set_index("playerId"))
    t.columns = list(ARCHETYPES)
    return t.astype(float) > 0.5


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
            f, tag_table, params=params, min_squad_size=min_squad_size,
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
        rows.append(policy_frame(look, f, tag_table, policy,
                                 min_squad_size=min_squad_size))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def delta_targets(frame, rows, clip):
    """
    The per-row target clip(log max(c_RL, 1) - mu, -clip, clip), aligned
    with `frame` (NaN where the frame row has no lookahead row). A row
    where the team would not bid (c_RL below the base price) targets
    log(max(base, 1)) - mu instead.
    """
    keyed = frame[KEYS].copy()
    keyed["_row"] = np.arange(len(frame))
    m = keyed.merge(rows[KEYS + ["c_rl"]], on=KEYS, how="left")
    m = m.drop_duplicates("_row").sort_values("_row")
    c_rl = m["c_rl"].to_numpy(float)
    mu = frame["predicted_mu"].to_numpy(float)
    base = pd.to_numeric(frame["basePrice"], errors="coerce").to_numpy(float)
    bids = np.isfinite(c_rl) & (c_rl >= base - 1e-9) & (c_rl > 0)
    target = np.where(bids, np.log(np.maximum(c_rl, 1.0)),
                      np.log(np.maximum(base, 1.0))) - mu
    target = np.clip(target, -float(clip), float(clip))
    return np.where(np.isfinite(c_rl), target, np.nan)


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

    # Freeze forward_intrinsic for every later cycle.
    for p in model.intrinsic.parameters():
        p.requires_grad_(False)

    delta_tr = np.zeros(len(train_ds))
    delta_va = np.zeros(len(val_ds))
    criterion = T.build_criterion(cfg)
    ft_cfg = copy.deepcopy(cfg)
    ft_cfg["training"]["learning_rate"] = (
        float(cfg["training"].get("learning_rate", 3e-4))
        * float(settings["lr_scale"]))
    damping = float(settings["damping"])
    policy, look_va_rows, episodes = None, None, None
    fine_tune = []

    for cycle in range(1, int(settings["cycles"]) + 1):
        t0 = time.time()
        frame_tr = season_frame(model, train_ds, device, norm)
        frame_va = season_frame(model, val_ds, device, norm)
        look_tr = lookahead_by_edition(frame_tr, tag_table, params, settings,
                                       min_squad, verbose=verbose)
        look_va = lookahead_by_edition(frame_va, tag_table, params, settings,
                                       min_squad, verbose=verbose)
        t_look = time.time() - t0

        from src.training import MEGA_AUCTION_SEASONS
        editions = [
            EpisodeEdition(frame_tr[frame_tr["auction_year"] == y], tag_table,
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

        target_tr = delta_targets(frame_tr, rows_tr, settings["clip"])
        target_va = delta_targets(frame_va, rows_va, settings["clip"])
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
        history.append(cycle_metrics(preds, cycle, change, extra={
            "train_decisions": int(len(decided)),
            "share_skip": float((decided == 0).mean()) if len(decided) else np.nan,
            "mean_delta_action": float(np.nanmean(rows_tr["delta"].replace(
                -np.inf, np.nan))) if len(decided) else np.nan,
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
        epochs_trained=result.get("epochs_trained", 0) + sum(
            len(h.get("train", [])) for h in fine_tune),
    )
    return result
