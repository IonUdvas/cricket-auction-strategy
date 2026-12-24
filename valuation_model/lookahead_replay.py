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
import warnings

import numpy as np
import pandas as pd

from dataclasses import replace

from input_creation_2.archetypes import ARCHETYPE_TARGETS, tags_for
from input_creation_2.auction_order import AUCTION_PAID_STATUSES
from valuation_model.lookahead import (
    NUM_ROLES,
    ROLES,
    LookaheadParams,
    Pool,
    TeamState,
    continuation_value,
    need_adjusted_value,
    reservation_price,
    risk_adjusted_value,
)


def is_sold(status):
    """Whether each auctionStatus is a sale. A right-to-match purchase is one."""
    return status.astype(str).str.strip().str.upper().isin(AUCTION_PAID_STATUSES)


REQUIRED_COLUMNS = (
    "auction_order", "playerId", "team", "basePrice", "isPlayerOverseas",
    "remaining_purse", "remaining_slots", "players_bought",
    "overseas_bought",
)
# Needed by run_lookahead unless planning values are passed in directly.
PREDICTION_COLUMNS = ("predicted_mu", "predicted_sigma")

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


def attach_replay_state(preds, replay, columns=None):
    """
    Add the team-state columns a saved prediction frame lacks (overseas
    bought, archetype needs) from a replay of the same edition's trail,
    matched on (playerId, team). For prediction files written by a
    finished run, where the dataset's training frame is gone. Money
    columns stay as they are in `preds`.
    """
    columns = columns or STATE_COLUMNS
    keep = [c for c in columns if c in replay.columns and c not in preds.columns]
    key = ["playerId", "team"]
    if "auction_year" in preds.columns and "auction_year" in replay.columns:
        key = ["auction_year"] + key
    right = replay[key + keep].drop_duplicates(key)
    out = preds.merge(right, on=key, how="left", validate="many_to_one")
    missing = out[keep].isna().any(axis=1).mean() if keep else 0.0
    if missing > 0:
        warnings.warn(f"{missing:.1%} of prediction rows found no replay row")
    out.attrs = dict(preds.attrs)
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
        # is missing only where it could not bid; the lot's mean over
        # teams stands in (the intrinsic tower differs by team only
        # through the embedding). A frame without predictions
        # (a replay of the trail alone, for the war model) gets NaN.
        self.has_predictions = all(c in f.columns for c in PREDICTION_COLUMNS)
        nan_grid = np.full((L, K), np.nan)
        mu = grid(f["predicted_mu"]) if self.has_predictions else nan_grid.copy()
        sig = grid(f["predicted_sigma"]) if self.has_predictions else nan_grid.copy()
        tau = grid(f["predicted_tau"]) if "predicted_tau" in f else np.zeros((L, K))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for g in (mu, sig, tau):
                lot_mean = np.nanmean(g, axis=1)
                g[:] = np.where(np.isnan(g), lot_mean[:, None], g)
        self.mu = mu
        self.sigma = sig
        self.tau = np.nan_to_num(np.nanmean(tau, axis=1))  # one tau per lot
        self.sigma_total = np.sqrt(sig ** 2 + self.tau[:, None] ** 2)

        # Team state before each lot. A team's state changes only at a
        # lot where it has a row (it bought there), so its row at the
        # NEXT lot it appears on is exactly its state at a gap: back-fill,
        # then forward-fill the tail. A team often has no row after the
        # purchase that filled its squad, and its last row is its state
        # BEFORE that purchase, so the purchase is added to the tail.
        # Otherwise a full squad would look able to bid to the end.
        # `after`: (lot, team) cells past a purchase made at a last row.
        last = np.where(self.has_row.any(axis=0),
                        L - 1 - np.argmax(self.has_row[::-1], axis=0), L)
        after = np.zeros((L, K), dtype=bool)
        paid = np.zeros(K)
        if "winner" in f.columns and "auctionPrice" in f.columns:
            won = f["winner"].fillna(False).astype(bool).to_numpy()
            cost = pd.to_numeric(f["auctionPrice"], errors="coerce").to_numpy(float)
            for i, k, c in zip(li[won], ki[won], cost[won]):
                if i == last[k] and np.isfinite(c):
                    after[i + 1:, k] = True
                    paid[k] = c
        final = np.minimum(last, L - 1)

        def state_grid(values, change=0.0):
            g = pd.DataFrame(grid(values)).bfill().ffill().to_numpy()
            return g + after * change

        self.purse = state_grid(f["remaining_purse"], -paid)
        self.slots = state_grid(f["remaining_slots"], -1.0)
        self.bought = state_grid(f["players_bought"], 1.0)
        self.overseas_bought = state_grid(
            f["overseas_bought"], self.overseas[final].astype(float))
        defs = _deficits(f, targets)
        self.deficit = np.stack(
            [np.maximum(state_grid(defs[:, m], -self.roles[final, m]), 0.0)
             for m in range(NUM_ROLES)], axis=-1)

        self.min_squad_size = int(min_squad_size)
        self.overseas_limit = int(overseas_limit)
        self.reserve = float(slot_reserve_price if slot_reserve_price is not None
                             else np.nanmin(self.base))
        self.squad_short = np.maximum(self.min_squad_size - self.bought, 0)
        self.max_bid = self.purse - self.reserve * np.maximum(
            self.min_squad_size - self.bought - 1, 0)
        self.overseas_room = np.maximum(self.overseas_limit - self.overseas_bought, 0)
        self.min_base = float(np.nanmin(self.base))

        # Players carrying each role from lot j to the end of the list,
        # lot j included. The order is known before the auction.
        self.supply_from = np.cumsum(self.roles[::-1], axis=0)[::-1]

        # OUTCOMES. Only the war model's training table reads these; the
        # lookahead never does (tests/test_lookahead.py perturbs them).
        lot_rows = f.sort_values("auction_order").drop_duplicates("auction_order")
        self.price = (pd.to_numeric(lot_rows["auctionPrice"], errors="coerce")
                      .to_numpy(float) if "auctionPrice" in f else np.full(L, np.nan))
        if "auctionStatus" in f:
            self.sold = is_sold(lot_rows["auctionStatus"]).to_numpy()
        else:
            self.sold = np.isfinite(self.price)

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


def team_params(params, tiers=None):
    """
    Per-team penalties from tiers {"must": [roles], "ignore": [roles]}:
    a must-fill role costs params.must_penalty per player short, an
    ignored role nothing, every other role keeps params.role_penalty.
    """
    if not tiers:
        return params
    lam = np.asarray(params.role_penalty, float).copy()
    for tier, value in (("must", params.must_penalty), ("ignore", 0.0)):
        for role in tiers.get(tier, ()):
            if role not in ROLES:
                raise ValueError(f"unknown archetype {role!r} in {tier} tier")
            lam[ROLES.index(role)] = value
    return replace(params, role_penalty=lam)


class WarPricer:
    """
    Planning prices from a fitted WarModel, for one team at one lot:
    rivals-only demand and purse features from the state at that lot,
    the war quantile for players who fill one of the team's open roles
    (the war chest) and the median for everyone else.
    """

    def __init__(self, arrays, model, quantile=0.8, mega=False):
        from valuation_model.war_model import lot_features, mixture_quantile
        self._features = lot_features
        self._quantile = mixture_quantile
        self.arrays = arrays
        self.model = model
        self.quantile = float(quantile)
        self.mega = bool(mega)
        self.use_quality = any(f in model.features for f in ("q1", "q2"))

    def mixture(self, i, lots, k):
        feats = self._features(self.arrays, i, lots, exclude_team=k,
                               mega=self.mega, use_quality=self.use_quality)
        return self.model.predict(feats)

    def prices(self, i, lots, k, deficit=None):
        """
        (planning price, median, war quantile, P(contested)) for `lots`.
        deficit: team k's role deficits, if not the recorded ones (a
        counterfactual replay where k bought differently).
        """
        lots = np.asarray(lots, int)
        if len(lots) == 0:
            z = np.zeros(0)
            return z, z, z, z
        mix = self.mixture(i, lots, k)
        base = self.arrays.base[lots]
        args = (base, mix["p_contested"].to_numpy(), mix["mult_mean"].to_numpy(),
                mix["mult_sd"].to_numpy())
        median = self._quantile(0.5, *args)
        war = self._quantile(self.quantile, *args)
        own = self.arrays.deficit[i, k] if deficit is None else np.asarray(deficit)
        needed = (self.arrays.roles[lots] @ (own > 0)) > 0
        return np.where(needed, war, median), median, war, args[1]


def _second_largest(x):
    """Row-wise second-largest of a 2-D array (-inf with < 2 columns)."""
    if x.shape[1] < 2:
        return np.full(x.shape[0], -np.inf)
    return -np.partition(-x, 1, axis=1)[:, 1]


def opening_prices(arr, i, lots, rival_shift=0.0):
    """
    p_hat^(0) for `lots`, judged at lot i: the base price or the
    second-highest intrinsic median exp(mu) among the teams eligible
    then, whichever is higher -- the price a lot clears at when every
    team bids its value. Intrinsic, not mu_effective: the adjustment
    moves with purchases made after lot i.
    """
    lots = np.asarray(lots, int)
    if len(lots) == 0:
        return np.zeros(0)
    log_v = np.where(arr.eligible_now(i)[lots], arr.mu[lots] + rival_shift,
                     -np.inf)
    second = np.exp(_second_largest(log_v))
    return np.maximum(arr.base[lots], np.nan_to_num(second, nan=0.0))


def damped_prices(arr, i, value, per_team, prices, iterations=2, damping=0.5):
    """
    Clearing prices for the lots after i, by damped fixed-point updates
    on the teams' own lookahead ceilings.

    Starting from `prices` (one per lot after i), each update asks every
    team eligible at lot i what it would pay for lot j if j came up next
    -- its reservation price with the rest of the list priced at the
    current p_hat, from its state at lot i -- and takes the
    second-highest of those ceilings (the base price if fewer than two
    teams would bid) as the price lot j clears at:

        p_hat <- damping * p_hat + (1 - damping) * p_hat_new

    `iterations` updates (2 in the spec). Ceilings use the greedy solver:
    there are (lots x teams) of them per update.
    """
    future = np.arange(i + 1, len(arr.base))
    p_hat = np.asarray(prices, float).copy()
    if len(future) == 0 or iterations <= 0:
        return p_hat
    elig = arr.eligible_now(i)[future]
    roles = arr.roles[future]
    overseas = arr.overseas[future]
    base = arr.base[future]
    M, K = elig.shape
    keep = ~np.eye(M, dtype=bool)
    for _ in range(int(iterations)):
        ceilings = np.zeros((M, K))
        for k, team in enumerate(arr.teams):
            if not elig[:, k].any():
                continue
            state = arr.team_state(i, k)
            tp = replace(per_team[team], solver="greedy")
            v_k = need_adjusted_value(value[future, k], roles, state.deficit,
                                      tp.bench_factor)
            for m in np.flatnonzero(elig[:, k]):
                rest = keep[m]
                pool = Pool(value=v_k[rest], price=p_hat[rest],
                            roles=roles[rest], overseas=overseas[rest])
                c = reservation_price(v_k[m], roles[m], overseas[m], base[m],
                                      state, pool, tp)
                ceilings[m, k] = c.ceiling
        second = np.where(np.isfinite(_second_largest(ceilings)),
                          _second_largest(ceilings), 0.0)
        p_new = np.maximum(base, second)
        p_hat = damping * p_hat + (1.0 - damping) * p_new
    return p_hat


def run_lookahead(frame, tag_table, params=None, targets=None,
                  min_squad_size=18, overseas_limit=8,
                  slot_reserve_price=None, price_draws=256, rival_shift=0.0,
                  seed=0, verbose=False, war_model=None, war_quantile=0.8,
                  mega=False, role_tiers=None, values=None, teams=None,
                  price_updates=0, price_damping=0.5, price_refreshes=8):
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

    war_model    a fitted war_model.WarModel. When given, the price a team
                 plans with for a later lot comes from it: the
                 `war_quantile` of the war-price mixture for players who
                 fill one of the team's open roles (money kept back for a
                 possible bidding war), the median for the rest. Without
                 it, prices are simulated from the network's intrinsic
                 values (price_draws, rival_shift). With it the output
                 also has p_contested and price_war for the lot itself.
    mega         the edition is a mega auction (a war-model feature)
    role_tiers   {team: {"must": [roles], "ignore": [roles]}}
    values       (L, K) planning values in place of the network's
                 (lots in auction order, teams sorted); for backtests on
                 a replay without predictions
    teams        only compute these teams' ceilings (others are skipped,
                 but still count as rivals)
    price_updates  damped fixed-point updates of the planning prices (the
                 spec's 2; 0 = off). Every team plans with one clearing
                 price per later lot, p_hat: it starts at opening_prices
                 (base or second-highest intrinsic value) and is moved
                 halfway (price_damping) toward the second-highest of
                 the teams' own lookahead ceilings, price_updates times
                 (damped_prices). Recomputed at price_refreshes evenly
                 spaced lots from each team's state there, and used
                 until the next. Not with war_model.
    """
    params = params or LookaheadParams()
    arr = EditionArrays(frame, tag_table, targets=targets,
                        min_squad_size=min_squad_size,
                        overseas_limit=overseas_limit,
                        slot_reserve_price=slot_reserve_price)
    L, K = arr.mu.shape
    if values is not None:
        value = np.asarray(values, float)
        if value.shape != (L, K):
            raise ValueError(f"values must be {(L, K)}, got {value.shape}")
    elif arr.has_predictions:
        value = risk_adjusted_value(arr.mu, arr.sigma_total, params.kappa)
    else:
        raise KeyError(f"the frame needs {PREDICTION_COLUMNS} or pass values=")

    damped = int(price_updates) > 0
    if damped and war_model is not None:
        raise ValueError("price_updates replaces the war model's planning "
                         "prices; pass one or the other")
    refresh_at = (set(np.unique(np.linspace(0, max(L - 1, 0),
                                            max(int(price_refreshes), 1))
                                .astype(int)))
                  if damped else set())
    p_hat = None
    p_hat_from = 0

    pricer = (WarPricer(arr, war_model, war_quantile, mega)
              if war_model is not None else None)
    if pricer is None:
        rng = np.random.default_rng(seed)
        draws_z = rng.standard_normal((int(price_draws), L, K))
        draws_a = rng.standard_normal((int(price_draws), L))

    per_team = {t: team_params(params, (role_tiers or {}).get(t))
                for t in arr.teams}
    wanted = set(arr.teams if teams is None else teams)

    records = []
    started = time.time()
    for i in range(L):
        future = np.arange(i + 1, L)
        if damped and i in refresh_at:
            p_hat = damped_prices(
                arr, i, value, per_team,
                opening_prices(arr, i, future, rival_shift),
                iterations=int(price_updates), damping=float(price_damping))
            p_hat_from = i + 1
        if pricer is None:
            prices = (np.repeat(p_hat[i + 1 - p_hat_from:, None], K, axis=1)
                      if damped else
                      price_to_beat(arr, i, future, draws_z, draws_a, rival_shift))
            here = price_to_beat(arr, i, np.array([i]), draws_z, draws_a,
                                 rival_shift)[0]
        elig_i = arr.eligible_now(i)[i]
        for k, team in enumerate(arr.teams):
            if team not in wanted:
                continue
            row = {
                "auction_year": arr.year,
                "auction_order": arr.order[i],
                "playerId": arr.player_id[i],
                "team": team,
                "has_row": bool(arr.has_row[i, k]),
                "value": float(value[i, k]),
            }
            if pricer is None:
                row["price_to_beat"] = float(here[k])
            else:
                _, med_i, war_i, p_i = pricer.prices(i, [i], k)
                row.update(price_to_beat=float(med_i[0]),
                           price_war=float(war_i[0]),
                           p_contested=float(p_i[0]))
            if not elig_i[k]:
                row.update(eligible=False, reservation=0.0, ceiling=0.0,
                           need_relief=np.nan, money_dual=np.nan,
                           continuation=np.nan, solves=0, method="ineligible")
                records.append(row)
                continue
            plan_price = (prices[:, k] if pricer is None
                          else pricer.prices(i, future, k)[0])
            state = arr.team_state(i, k)
            tp = per_team[team]
            pool = Pool(value=need_adjusted_value(value[future, k],
                                                  arr.roles[future],
                                                  state.deficit, tp.bench_factor),
                        price=plan_price, roles=arr.roles[future],
                        overseas=arr.overseas[future])
            v_i = need_adjusted_value(value[i, k], arr.roles[i], state.deficit,
                                      tp.bench_factor)
            row["value_for_team"] = float(v_i)
            c = reservation_price(v_i, arr.roles[i], arr.overseas[i],
                                  arr.base[i], state, pool, tp)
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
    out.attrs["price_updates"] = int(price_updates)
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
        lots["sold"] = lots["auction_order"].map(is_sold(status))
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
                         verbose=False, war_model=None, **run_kwargs):
    """
    Run the lookahead on a trained holdout run, edition by edition.

    result    : what run_training_pipeline_with_holdout / train_from_prepared
                return (needs val_predictions and val_dataset; train_df
                too when the war model is fitted here)
    config    : the loaded config; its `lookahead` block gives the params,
                war_model, war_quantile and role_tiers, and
                data.min_squad_size the minimum squad
    war_model : None to simulate prices from the network's values, a
                fitted war_model.WarModel, or "fit" to fit one on the
                run's training editions (result["train_df"]), which come
                before the held-out ones. Default: lookahead.war_model
                from the config ("fit" or "none").
    Returns (lookahead rows for every held-out edition, comparison table
    with one block per edition). With a war model, the rows' attrs carry
    its coefficients under "war_model".
    """
    from input_creation_2.archetypes import build_archetype_tags
    from valuation_model.war_model import MEGA_AUCTION_SEASONS, fit_war_model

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
    run_kwargs.setdefault("war_quantile", look_cfg.get("war_quantile", 0.8))
    run_kwargs.setdefault("role_tiers", look_cfg.get("role_tiers") or None)
    run_kwargs.setdefault("price_updates", int(look_cfg.get("price_updates", 0) or 0))
    run_kwargs.setdefault("price_damping", float(look_cfg.get("price_damping", 0.5)))
    run_kwargs.setdefault("price_refreshes", int(look_cfg.get("price_refreshes", 8)))

    if war_model is None:
        war_model = look_cfg.get("war_model", "none")
        # Damped price updates replace the war model's planning prices.
        if run_kwargs["price_updates"] > 0:
            war_model = "none"
    if isinstance(war_model, str):
        if war_model == "none":
            war_model = None
        elif war_model == "fit":
            war_model = fit_war_model(
                _season_money(result["train_df"], result), tag_table,
                min_squad_size=run_kwargs["min_squad_size"])
        else:
            raise ValueError(f"lookahead.war_model must be 'fit' or 'none', "
                             f"got {war_model!r}")

    preds = attach_team_state(result["val_predictions"],
                              result["val_dataset"].training_df)
    outs, tables = [], []
    years = (sorted(preds["auction_year"].unique())
             if "auction_year" in preds else [None])
    for year in years:
        frame = preds if year is None else preds[preds["auction_year"] == year]
        out = run_lookahead(frame, tag_table, params=params, verbose=verbose,
                            war_model=war_model,
                            mega=year in MEGA_AUCTION_SEASONS, **run_kwargs)
        table = compare_with_model(out, frame)
        table.insert(0, "auction_year", year)
        outs.append(out)
        tables.append(table)
    rows = pd.concat(outs, ignore_index=True)
    if war_model is not None:
        rows.attrs["war_model"] = war_model.coefficients().to_dict()
    return rows, pd.concat(tables)


def _season_money(frame, result):
    """remaining_purse back in each season's own money if the run
    normalised prices (basePrice and auctionPrice are never scaled)."""
    if result.get("price_normalisation", "none") != "purse":
        return frame
    from src.training import price_scale

    out = frame.copy()
    out["remaining_purse"] = (pd.to_numeric(out["remaining_purse"], errors="coerce")
                              / price_scale(out))
    return out
