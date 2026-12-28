"""
Double training with a bidding agent: the value of a player and the best
price to bid for him, learned in turns from the same bids.

  value network  what a player is worth to a team in this situation
                 (player quality, needs, auction state; not the purse).
  bidding agent  valuation_model/bidding_agent.py: given those values, the
                 policy with the highest value of players bought plus money
                 left, less a high penalty for every role left empty. Its
                 action is the highest price worth paying.

  round 0  fit the value network to the recorded bids as they stand. It
           also says how the other teams bid in the agent's auctions, and
           is not changed for that purpose again.
           In the simulated auctions the part of a value that depends on
           needs and on the state of the auction, phi, is worked out at every
           lot from the squads held there, for the agent and its rivals.
  agent    learn the best policy for the current values.
  value    a bid interval [l, u) is the best response of values in
           [v(l), v(u)): refit the value network to those.

The last two repeat until the training loss, the likelihood of the
recorded bids under both parts, stops falling; the best round is kept.

Only the values are fitted to bids. The agent is trained on its own
reward, so a bid is explained by a high value or by a policy that has a
reason to pay up, never by a policy bent to fit. The penalty is not tuned
either: an empty place costs what an average player costs (average_price),
and a place counts only if most teams fill it (role_targets).

Needs enter twice, for two things. phi is what a player adds to the squad as
it stands when he is bought, read from bids. The penalty is what a place
costs that is still empty when the auction ends, and is charged only then.
The values the forecast uses are refitted after the agent's part has been
taken out of the bids, so what the agent explains is not in phi as well.
"""

from __future__ import annotations

import copy
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import CubicSpline

from input_creation_2.archetypes import ARCHETYPE_TARGETS
from input_creation_2.silent_teams import relabel_silent_teams
from src import training as T
from src.joint_training import season_frame, tag_table_from_frames
from valuation_model.bidding_agent import Agent, Game, simulate_rivals
from valuation_model.ceilings import CURVE_POINTS, simulate_market
from valuation_model.lookahead import ROLES, role_penalty_vector
from valuation_model.lookahead_backtest import eligible_rows, market_metrics
from valuation_model.lookahead_replay import EditionArrays
from valuation_model.losses import SharedEffectIntervalLoss
from valuation_model.needs import HELD, KINDS, NeedsEffect
from valuation_model.war_model import edition_tags


AGENT_DEFAULTS = {
    "rounds": 1,            # value refits; the reported results use one
    "tol": 0.0005,          # least fall in the training loss (nats per row)
    "role_penalty": None,   # % of the purse, per place left empty in a role;
                            # None = what a player costs on average, see
                            # average_price
    "squad_penalty": None,  # the same, per player short of the minimum squad
    "role_targets": None,   # {role: places}; None = what most teams ended
                            # earlier auctions with, see role_targets
    "money_weight": 1.0,    # worth of a unit left at the end; null = set so
                            # that values equal bids on average
    "taste": 1.0,           # share of the network's spread the agent takes as
                            # real differences in value it can wait for; the
                            # rest is the network not knowing
    # How closely real teams follow the best policy: log(value / bid) is
    # this share of the agent's. One number, or one per kind of auction.
    "follow": {"mega": 0.0, "mini": 0.47},
    "clip": 1.5,            # bound on |log(value / bid)|
    "paths": 200,           # simulated auctions per edition
    "iterations": 12,       # policy iterations from scratch
    "warm_iterations": 5,   # ... from the previous round's policy
    "episodes": 1500,       # auctions played per edition and iteration
}


def agent_settings(cfg):
    given = (cfg or {}).get("rl_double", {}) or {}
    unknown = set(given) - set(AGENT_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown rl_double settings: {sorted(unknown)}")
    return {**AGENT_DEFAULTS, **given}


@contextmanager
def _config(**blocks):
    original = copy.deepcopy(T.config)
    try:
        for name, values in blocks.items():
            T.config.setdefault(name, {}).update(values)
        yield
    finally:
        T.config.clear()
        T.config.update(original)


def _labelled(frame, silent):
    """The rows a fit uses, with the silent-team labels already applied."""
    out = relabel_silent_teams(frame, silent)
    out = out[out["observation_type"] != "unknown"].reset_index(drop=True)
    out.attrs = dict(frame.attrs)
    return out


def _with_bounds(frame, lower, upper):
    out = frame.copy()
    out.attrs = dict(frame.attrs)
    out["lower"], out["upper"] = lower, upper
    return out


def lot_nll(preds, lower, upper):
    """
    Held-out negative log-likelihood per row, each lot's shared effect
    integrated out (the fitted likelihood, uniform weights). `lower` and
    `upper` bound the quantity `preds` describes, in the same money.
    """
    lots = pd.factorize(preds["auction_year"].astype(str) + "|"
                        + preds["playerId"].astype(str))[0]
    col = lambda c: torch.tensor(preds[c].to_numpy(float), dtype=torch.float64)
    n = len(preds)
    stats = SharedEffectIntervalLoss(num_nodes=32, quadrature="bracketed")(
        mu=col("predicted_mu_effective"), sigma=col("predicted_sigma"),
        lower_bid=torch.tensor(np.asarray(lower, float)),
        upper_bid=torch.tensor(np.asarray(upper, float)),
        observation_type=preds["observation_type"].tolist(),
        weight=torch.ones(n, dtype=torch.float64),
        tau=col("predicted_tau"), lot_index=torch.tensor(lots))
    return float(stats["nll"])


def without_purse(frame):
    """`frame` with the purse off the list of the value network's inputs."""
    out = frame.copy()
    out.attrs = dict(frame.attrs)
    out.attrs["team_state_columns"] = [
        c for c in frame.attrs["team_state_columns"] if c != "remaining_purse"]
    return out


def average_price(train):
    """
    The penalty for an empty place, in % of the season's purse: the mean of
    the training editions' average price of a sold player.

    A place left empty is filled later by a player at base price, so it
    costs his price plus what the squad loses by having him and not the
    usual player. With worth read from prices that is
    base + (average - base) = average: leaving the place empty saves
    nothing over buying the usual player at the usual price.
    """
    sold = train[train["winner"].astype(bool) & train["auctionPrice"].notna()]
    purse = sold["auction_year"].map(lambda y: T.AUCTION_MAX_PURSES[int(y)])
    share = 100.0 * sold["auctionPrice"].astype(float) / purse
    return float(share.groupby(sold["auction_year"]).mean().mean())


def final_role_counts(train, tags):
    """
    One row per team and training edition: how many players of each role it
    had when the auction ended, kept players included, up to the
    ARCHETYPE_TARGETS that `<role>_needed` counts down from.
    """
    full = np.array([float(ARCHETYPE_TARGETS.get(r, 0)) for r in ROLES])
    rows = []
    for year, g in train.groupby("auction_year"):
        arr = EditionArrays(g.reset_index(drop=True), edition_tags(tags, year))
        won = g[g["winner"].astype(bool) & g["auctionPrice"].notna()]
        lot = {o: i for i, o in enumerate(arr.order)}
        for k, team in enumerate(arr.teams):
            bought = arr.roles[[lot[o] for o in won.loc[won["team"] == team, "auction_order"]]]
            left = np.maximum(arr.deficit[0, k] - bought.sum(axis=0), 0)
            rows.append([year, team, *(full - left)])
    return pd.DataFrame(rows, columns=["auction_year", "team", *ROLES])


def role_targets(train, tags, share=0.75):
    """
    (R,) places a squad has to fill: for each role the number that at least
    `share` of the teams ended the training editions with. A role many
    teams go without asks for nobody.
    """
    counts = final_role_counts(train, tags)[list(ROLES)].to_numpy()
    return np.sort(counts, axis=0)[int(np.floor((1 - share) * (len(counts) - 1)))]


def auction_kind(year):
    return "mega" if int(year) in T.MEGA_AUCTION_SEASONS else "mini"


def follow_of(spec, year):
    """The follow share of one edition: a number, or {"mega": f, "mini": f}."""
    return float(spec[auction_kind(year)] if isinstance(spec, dict) else spec)


def fit_follow(losses):
    """
    {"mega": f, "mini": f} from held-out bid losses: one row per earlier
    edition, one column per follow share tried (alternate_model.
    follow_losses). Each kind takes the share with the least loss summed
    over its own editions plus the mean loss of all of them, which counts
    as one more edition: with one or two mega auctions to learn from, the
    share leans towards the one that suits every auction.
    """
    grid = np.linspace(min(losses.columns), max(losses.columns), 101)
    table = losses.sort_index(axis=1)
    curves = CubicSpline(table.columns.to_numpy(float), table.to_numpy(float), axis=1)(grid)
    kinds = np.array([auction_kind(y) for y in table.index])
    return {k: round(float(grid[np.argmin(curves[kinds == k].sum(axis=0) + curves.mean(axis=0))]), 2)
            for k in ("mega", "mini")}


def value_frame(result, which):
    """
    (season_frame of a fit's "train_dataset" or "val_dataset" with the squads,
    year -> NeedsEffect of that edition). `predicted_mu` is the part of the
    value without phi; the effect gives phi at any squad.
    """
    data, model = result[which], result["model"]
    device = next(model.parameters()).device
    frame = season_frame(model, data, device, result["price_normalisation"])
    rows = data.training_df
    frame = frame.assign(**{c: rows[c].to_numpy(float) for c in KINDS.values()})
    years = rows["auction_year"].to_numpy()
    return frame, lambda y: NeedsEffect(model, data.scalers, rows[years == y])


class Edition:
    """One auction edition: its game, its simulated market, its rows.
    needs: year -> NeedsEffect (value_frame); None leaves phi out."""

    def __init__(self, frame, tags, year, index, min_squad, settings, seed, targets=None,
                 needs=None):
        # `<role>_needed` counts down from ARCHETYPE_TARGETS; a lower target
        # takes the difference off.
        self.surplus = 0.0 if targets is None else np.array(
            [float(ARCHETYPE_TARGETS.get(r, 0)) for r in ROLES]) - targets
        self.taste, self.follow = float(settings["taste"]), follow_of(settings["follow"], year)
        self.unit = T.AUCTION_MAX_PURSES[int(year)] / 100.0
        self.index = index
        self.tags = edition_tags(tags, year)
        self.min_squad, self.year = min_squad, int(year)
        arr = self.arrays(frame)
        start = dict(purse=arr.purse[0] / self.unit, slots=arr.slots[0],
                     overseas=arr.overseas_room[0], short=arr.squad_short[0],
                     deficit=arr.deficit[0])
        f = frame.iloc[index]
        squads = needs is not None
        if squads:
            start["held"] = np.stack([g[list(HELD)].to_numpy(float)[0] for _, g in
                                      f.sort_values("auction_order").groupby("team")])
        effect = needs(self.year) if squads else None
        mu = arr.mu - np.log(self.unit)
        self.game = Game(arr.base / self.unit, arr.roles, arr.overseas, mu, arr.sigma,
                         arr.tau, mu, arr.sigma, arr.tau, start, arr.reserve / self.unit,
                         effect, effect)
        self.market = simulate_rivals(self.game, int(settings["paths"]), seed)
        lot = {o: i for i, o in enumerate(arr.order)}
        team = {t: k for k, t in enumerate(arr.teams)}
        self.lot = f["auction_order"].map(lot).to_numpy()
        self.team = f["team"].map(team).to_numpy()
        i, k = self.lot, self.team
        self.state = dict(purse=arr.purse[i, k] / self.unit, slots=arr.slots[i, k],
                          overseas=arr.overseas_room[i, k], short=arr.squad_short[i, k],
                          deficit=arr.deficit[i, k])
        if squads:
            self.state["held"] = f[list(HELD)].to_numpy(float)
        self.set_values(frame, needs)
        self.most = arr.max_bid[i, k]
        self.base = arr.base[i]

    def arrays(self, frame):
        arr = EditionArrays(frame.iloc[self.index].reset_index(drop=True), self.tags,
                            min_squad_size=self.min_squad)
        arr.deficit = np.maximum(arr.deficit - self.surplus, 0.0)
        return arr

    def set_values(self, frame, needs=None):
        arr = self.arrays(frame)
        # Spread the agent does not act on goes into the mean, shaded as in
        # valuation_model.lookahead.risk_adjusted_value.
        total = np.sqrt(arr.sigma ** 2 + arr.tau[:, None] ** 2)
        mean = arr.mu + (1 - self.taste) * (total ** 2 / 2 - 0.25 * total)
        self.game.set_values(mean - np.log(self.unit), self.taste * arr.sigma,
                             self.taste * arr.tau, needs(self.year) if needs else None)

    def values(self, agent, bids, clip):
        """(N, P) value behind (N, P) bids, in the edition's own money."""
        bids = np.asarray(bids, float)
        best = self.unit * agent.value_of_bids(self.game, self.lot, self.state,
                                               bids / self.unit, clip)
        return bids * (best / bids) ** self.follow


def _editions(frame, tags, min_squad, settings, seed, targets=None, needs=None):
    years = frame["auction_year"].to_numpy()
    return [Edition(frame, tags, y, np.flatnonzero(years == y), min_squad, settings, seed,
                    targets, needs)
            for y in sorted(set(years))]


def value_intervals(editions, agent, lower, upper, clip):
    """The value interval behind each row's bid interval; an end that
    carries no information (below any bid) is left as it is."""
    out_l, out_u = lower.copy(), upper.copy()
    for e in editions:
        lo, up = lower[e.index], upper[e.index]
        v = e.values(agent, np.stack([np.maximum(lo, 1e-3), up], axis=1), clip)
        out_u[e.index] = v[:, 1]
        informative = lo > 1.0
        out_l[e.index[informative]] = np.minimum(v[:, 0], v[:, 1] * (1 - 1e-6))[informative]
    return out_l, out_u


def policy_curves(frame, editions, agent, clip, points=CURVE_POINTS):
    """(N, points) prices from base to the most a team can bid, and the
    value at which the agent would pay each; NaN where it cannot bid."""
    n = len(frame)
    bids, values = np.full((n, points), np.nan), np.full((n, points), np.nan)
    able = eligible_rows(frame)
    for e in editions:
        top = np.maximum(e.most, e.base * 1.001)
        grid = e.base[:, None] * (top / e.base)[:, None] ** np.linspace(0, 1, points)
        v = np.maximum.accumulate(e.values(agent, grid, clip), axis=1)
        bids[e.index], values[e.index] = grid, v * (1 + 1e-9 * np.arange(points))
    bids[~able], values[~able] = np.nan, np.nan
    return bids, values


def spending_curves(frame, tags, min_squad, points=CURVE_POINTS):
    """policy_curves before there is an agent: a team pays what the player is
    worth to it, up to the most its purse allows."""
    bids = np.full((len(frame), points), np.nan)
    years = frame["auction_year"].to_numpy()
    for y in sorted(set(years)):
        index = np.flatnonzero(years == y)
        f = frame.iloc[index].reset_index(drop=True)
        arr = EditionArrays(f, edition_tags(tags, y), min_squad_size=min_squad)
        i = f["auction_order"].map({o: i for i, o in enumerate(arr.order)}).to_numpy()
        k = f["team"].map({t: k for k, t in enumerate(arr.teams)}).to_numpy()
        base = arr.base[i]
        top = np.maximum(arr.max_bid[i, k], base * 1.001)
        bids[index] = base[:, None] * (top / base)[:, None] ** np.linspace(0, 1, points)
    bids[~eligible_rows(frame)] = np.nan
    return bids, bids.copy()


def train_rl_double(prep, seed=None, cfg=None, start=None, n_draws=4000, verbose=True,
                    news=None):
    """
    The loop in the module docstring, on `prep` from prepare_holdout_data.
    start: a round-0 result (this function's `rl_start`) to share between
    settings.
    news: a mock_prices.MockNews. The value networks never see it: it moves
    their answers, so the agent practises in auctions that have heard the
    mocks, and the held-out values, prices and bid loss have heard them too.

    Returns the kept round's train_from_prepared result (`val_predictions`
    are VALUES), plus rl_first (round 0's held-out values), rl_history, rl_agent, rl_curves (price and value per
    held-out row), rl_values (that frame with team state), rl_market.
    """
    cfg = cfg if cfg is not None else T.config
    settings = agent_settings(cfg)
    data_cfg = cfg.get("data", {}) or {}
    silent = data_cfg.get("silent_teams") or "sale_price"
    min_squad = int(data_cfg.get("min_squad_size") or 18)
    clip, seed0 = float(settings["clip"]), 0 if seed is None else int(seed)

    train_df, val_df, encoders, roles = prep
    train_df, val_df = (without_purse(_labelled(f, silent)) for f in (train_df, val_df))
    tags = tag_table_from_frames(train_df, val_df)
    if tags is None:
        raise ValueError("the frames need the replay's archetype (role12_*) columns")
    lower, upper = (train_df[c].to_numpy(float) for c in ("lower", "upper"))
    val_bounds = tuple(val_df[c].to_numpy(float) for c in ("lower", "upper"))

    def value_step(lo, up):
        with _config(data={"silent_teams": "base_price"}):      # already applied
            return T.train_from_prepared(
                (_with_bounds(train_df, lo, up), val_df, encoders, roles), seed=seed)

    def frames(result):
        return tuple(value_frame(result, d) for d in ("train_dataset", "val_dataset"))

    history = []

    def record(round_, train_loss, preds, bounds, curves, change, began, agent=None,
               markup=np.nan, spread=np.nan):
        market = simulate_market(preds, *(curves or (None, None)), n_draws=n_draws)
        row = {"round": round_, "loss_train": train_loss, "nll_lot": lot_nll(preds, *bounds),
               "change": change, "seconds": round(time.time() - began, 1),
               "left_short": agent.log[-1]["left_short"] if agent else np.nan,
               "money_weight": agent.net.money_weight if agent else np.nan,
               "markup": markup, "markup_spread": spread,
               **market_metrics(market)}
        history.append(row)
        if verbose:
            print(f"  round {round_}: training loss {train_loss:.4f} | held out "
                  f"{row['nll_lot']:.4f} | price error {row.get('mean_abs_log', np.nan):.3f}"
                  f" | change {change:.3f}", flush=True)
        return market

    began = time.time()
    start = start or value_step(lower, upper)
    (tr, phi_tr), (va, phi_va) = frames(start)
    train_loss = lot_nll(tr, lower, upper)
    if news is not None:
        tr, va = (news(f, *spending_curves(f, tags, min_squad)) for f in (tr, va))
    market = record(0, train_loss, va, val_bounds, None, np.nan, began)
    first = va
    if settings["role_targets"] is None:
        targets = role_targets(train_df, tags)
    else:
        targets = np.array([float(settings["role_targets"].get(r, 0)) for r in ROLES])
    ed_tr, ed_va = (_editions(f, tags, min_squad, settings, seed0, targets, phi)
                    for f, phi in ((tr, phi_tr), (va, phi_va)))

    usual = average_price(train_df)
    penalty = {k: usual if settings[k] is None else float(settings[k])
               for k in ("role_penalty", "squad_penalty")}
    agent = Agent(ed_tr[0].game.roles.shape[1], role_penalty_vector(penalty["role_penalty"]),
                  penalty["squad_penalty"], seed=seed0)
    weight = settings["money_weight"]
    agent.net.money_weight = 1.0 if weight is None else float(weight)
    informative = lower > 1.0
    best = None
    shift = np.zeros(len(train_df))
    for round_ in range(1, int(settings["rounds"]) + 1):
        began = time.time()
        # Held-out values are predictions, so the agent may practise on that
        # auction list too; it never sees what happened there.
        agent.learn([e.game for e in ed_tr + ed_va], [e.market for e in ed_tr + ed_va],
                    iterations=int(settings["iterations" if round_ == 1 else "warm_iterations"]),
                    episodes=int(settings["episodes"]))
        lo, up = value_intervals(ed_tr, agent, lower, upper, clip)
        if weight is None:
            # Values, penalties and leftover money all times g give the same
            # bids. Hold the average value at the bid and let the worth of
            # leftover money move instead.
            for _ in range(2):
                g = np.exp(np.mean(np.log(lo / lower)[informative]))
                if abs(np.log(g)) < 0.05:
                    break
                agent.net.money_weight = float(np.clip(agent.net.money_weight / g, 0.02, 3.0))
                agent.learn([e.game for e in ed_tr + ed_va], [e.market for e in ed_tr + ed_va],
                            iterations=int(settings["warm_iterations"]),
                            episodes=int(settings["episodes"]))
                lo, up = value_intervals(ed_tr, agent, lower, upper, clip)
        change = float(np.mean(np.abs(np.log(up / upper) - shift)))
        shift = np.log(up / upper)
        result = value_step(lo, up)
        (tr, phi_tr), (va, phi_va) = frames(result)
        train_loss = lot_nll(tr, lo, up)
        curves = policy_curves(va, ed_va, agent, clip)
        if news is not None:
            va = news(va, *curves)
            if round_ < int(settings["rounds"]):
                tr = news(tr, *policy_curves(tr, ed_tr, agent, clip))
        bounds = value_intervals(ed_va, agent, *val_bounds, clip)
        moved = np.log(lo / lower)[informative]
        market = record(round_, train_loss, va, bounds, curves, change, began, agent,
                        float(moved.mean()), float(moved.std()))
        if best is not None and train_loss > best["loss"] - float(settings["tol"]):
            break
        best = dict(loss=train_loss, result=result, curves=curves, values=va, market=market)
        for eds, f, phi in ((ed_tr, tr, phi_tr), (ed_va, va, phi_va)):
            for e in eds:
                e.set_values(f, phi)

    out = best["result"]
    out.update(rl_history=pd.DataFrame(history), rl_agent=agent, rl_curves=best["curves"],
               rl_values=best["values"], rl_market=best["market"], rl_settings={
                   **settings, **penalty, "role_targets": dict(zip(ROLES, targets))},
               rl_start=start, rl_first=first)
    return out
