"""
Values, needs, bidding rule and war push learned from the same bids.

  1  values      fit them with every limit read as the value itself, and the push of
                 war bids at the same time (valuation_model/war_push.py). With these
                 values, learn when a player goes to war (the bar) and how much sooner
                 keener teams speak, from the earlier auctions
  2  plan        the bidding agent learns its best plan by playing auctions with those
                 values, in which rivals fight wars by the same rule
                 (with data.scarcity_index: from here on a player still to come
                 counts in the scarcity index by his value, `own_value`)
  3  plan share  the share f of the plan that real teams follow, learned with the
                 values from the bids as they stand, before any war rule
  4  wars        with that f, fit the values again, now with the bar and the push

    log value = log limit + f * log(value the plan needs / limit)

f has a step of its own because the bar can do its work: a team that stays out
at the base price may be saving its money (the plan) or may only not want a
fight (the bar). Learned together, the bar takes over most of what f does. So the
parts are learned in the order in which they happen: value, limit, war.

One loss throughout: how likely the recorded bids are. What differs from
src/rl_double_training.py: that one leaves the war in the bids it trains on,
and takes f as given.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from input_creation_2.silent_teams import relabel_silent_teams
from src import training as T
from src.joint_training import tag_table_from_frames
from src.rl_double_training import (_config, _editions, agent_settings, auction_kind, average_price, role_targets,
                                    value_frame, without_purse)
from valuation_model.bidding_agent import Agent
from valuation_model.lookahead import role_penalty_vector
from valuation_model.lookahead_backtest import eligible_rows
from valuation_model.lookahead_replay import EditionArrays
from valuation_model.scarcity import AUCTION, LEFT, TEAM, with_scarcity
from valuation_model.war_model import edition_tags
from valuation_model.war_forecast import PRICE, WORTH, learn_bar, match_hands
from valuation_model.war_push import COLUMNS, KINDS, POINTS, START, WarPushLoss, label_rows

RULE = [f"rule_{j}" for j in range(POINTS)]
GROUPS = 3                       # parts of the earlier auctions, for the value a player had without his own auction
NO_PUSH = {"a": 0.0, "b": 1.0, "c": {"mini": 0.0, "mega": 0.0}}
INDICES = (*TEAM, *AUCTION)
VENUE = ["venue_bat_impact_home", "venue_bat_fit_home", "venue_bowl_impact_home", "venue_bowl_fit_home"]


def labelled(frame, silent):
    """The rows a fit uses, with what each bid says about a limit."""
    out = relabel_silent_teams(frame, silent)
    out = out[out["observation_type"] != "unknown"].reset_index(drop=True)
    out.attrs = dict(frame.attrs)
    out["war_mega"] = [float(auction_kind(y) == "mega") for y in out["auction_year"]]
    out = without_purse(label_rows(out))
    out["war_room"] = 1.0
    out[RULE] = 0.0
    return out


def add_room(frame, tags, min_squad):
    """war_room: log of the most the team can pay over the base price."""
    room = np.ones(len(frame))
    years = frame["auction_year"].to_numpy()
    for y in sorted(set(years)):
        index = np.flatnonzero(years == y)
        f = frame.iloc[index].reset_index(drop=True)
        arr = EditionArrays(f, edition_tags(tags, y), min_squad_size=min_squad)
        i = f["auction_order"].map({o: n for n, o in enumerate(arr.order)}).to_numpy()
        k = f["team"].map({t: n for n, t in enumerate(arr.teams)}).to_numpy()
        # A bid the replay says he could not afford shows that he could.
        most = np.maximum(arr.max_bid[i, k], 1.02 * f["lower"].to_numpy(float))
        room[index] = np.log(np.maximum(most / arr.base[i], 1.001))
    return room


def price_grid(frame):
    """(N, POINTS) prices from the base price to the most the team can pay."""
    return frame["war_base"].to_numpy(float)[:, None] * np.exp(
        frame["war_room"].to_numpy(float)[:, None] * np.linspace(0, 1, POINTS))


def best_plan(frame, editions, agent, clip):
    """(N, POINTS) log(value at which the best plan pays this price / the price)."""
    grid, out = price_grid(frame), np.zeros((len(frame), POINTS))
    for e in editions:
        e.follow = 1.0
        v = np.maximum.accumulate(e.values(agent, grid[e.index], clip), axis=1)
        out[e.index] = np.log(v / grid[e.index])
    return out


def as_they_stand(frame):
    """The rows before any war rule: a silent team at the base price is below it, and a bidder is at least at his last bid."""
    out = frame.copy()
    out.attrs = dict(frame.attrs)
    out["lower"], out["upper"] = frame["seen_lower"], frame["seen_upper"]
    return out


def with_rule(frame, preds, numbers):
    """Predictions with the bidding rule of every team that can bid: the prices it can stop at, and the value at which it does."""
    out, grid = preds.reset_index(drop=True), price_grid(frame)
    f = np.array([numbers["f"]["mega" if m else "mini"] for m in frame["war_mega"]])[:, None]
    worth = np.maximum.accumulate(grid * np.exp(f * frame[RULE].to_numpy(float)), axis=1) * (1 + 1e-9 * np.arange(POINTS))
    able = eligible_rows(out)[:, None]
    out[PRICE], out[WORTH] = np.where(able, grid, np.nan), np.where(able, worth, np.nan)
    out["basePrice"], out["hands"], out["done"] = (frame[c].to_numpy() for c in ("war_base", "war_hands", "done"))
    return out


def bid_loss(preds, rows, numbers):
    """Negative log-likelihood per row of the bids of `rows` under `preds`; no weights."""
    lots = pd.factorize(rows["auction_year"].astype(str) + "|" + rows["playerId"].astype(str))[0]
    loss = WarPushLoss(learn_push=False, start=numbers, num_nodes=32, quadrature="bracketed")
    col = lambda c: torch.tensor(preds[c].to_numpy(float), dtype=torch.float64)
    bound = lambda c: torch.tensor(rows[c].to_numpy(float))
    war = torch.tensor(rows[COLUMNS].to_numpy(float))
    with torch.no_grad():
        return float(loss(mu=col("predicted_mu_effective"), sigma=col("predicted_sigma"), tau=col("predicted_tau"),
                          lower_bid=bound("lower"), upper_bid=bound("upper"), lot_index=torch.tensor(lots), war=war,
                          observation_type=rows["observation_type"].tolist())["nll"])


def predict(result, frame):
    """Predictions of a fitted model on `frame`, in each row's own money."""
    from input_creation_2.auction_dataset import IPLAuctionDataset
    from src.joint_training import season_frame
    old = result["val_dataset"]
    scaled = T.normalise_prices(frame, T.price_scale(frame)) if result["price_normalisation"] == "purse" else frame
    data = IPLAuctionDataset(scaled, result["encoder_manager"], scalers=old.scalers, weighting="uniform")
    return season_frame(result["model"], data, next(result["model"].parameters()).device, result["price_normalisation"])


def train(prep, seed=0, cfg=None, verbose=True):
    """
    prep: (training rows, held-out rows, encoders, role columns) of prepare_holdout_data.

    Returns a dict: teams (held-out rows with values, limits' curves and situation), numbers
    (a, b, c, f, bar, keen), history (one row per step), venue (what the home-ground numbers do),
    and the weights of the value network (model, with the scalers of its inputs) and of the bidding
    agent (agent).
    """
    cfg = cfg if cfg is not None else T.config
    settings = agent_settings(cfg)
    data_cfg = cfg.get("data", {}) or {}
    silent, min_squad = data_cfg.get("silent_teams") or "sale_price", int(data_cfg.get("min_squad_size") or 18)
    clip = float(settings["clip"])
    train_df, val_df, encoders, roles = prep
    train_df, val_df = (labelled(f, silent) for f in (train_df, val_df))
    short = bool(data_cfg.get("scarcity_index"))
    if short:
        train_df, val_df = with_scarcity(train_df), with_scarcity(val_df)
    tags = tag_table_from_frames(train_df, val_df)
    for f in (train_df, val_df):
        f["war_room"] = add_room(f, tags, min_squad)
    history = []

    def share_of_plan():
        """Step 3: f, and nothing else of this fit is kept."""
        began = time.time()
        rows = [as_they_stand(f) for f in (train_df, val_df)]
        war = {"learn_push": False, "start": {**NO_PUSH, "f": START["f"]}, "learn_f": True}
        with _config(data={"silent_teams": "base_price"}, model={"war_push": war}):
            f = T.train_from_prepared((*rows, encoders, roles), seed=seed)["war_numbers"]["f"]
        history.append({"step": "plan share", **{f"f {k}": f[k] for k in KINDS}, "seconds": time.time() - began})
        if verbose:
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in history[-1].items()}, flush=True)
        return f

    def fit(name, begin):
        nonlocal train_df, val_df
        began = time.time()
        with _config(data={"silent_teams": "base_price"}, model={"war_push": {"start": begin}}):      # the labels are already there
            result = T.train_from_prepared((train_df, val_df, encoders, roles), seed=seed)
        n = {**result["war_numbers"], "f": dict(begin["f"])}
        (tr, phi_tr), (va, phi_va) = (value_frame(result, d) for d in ("train_dataset", "val_dataset"))
        past = with_rule(train_df, tr, n)
        n["bar"] = learn_bar(past, train_df["auctionPrice"].notna(), train_df["war_hands"] > 0)
        n["keen"] = match_hands(past, train_df["war_hands"], n)
        train_df, val_df = label_rows(train_df, n["bar"]), label_rows(val_df, n["bar"])
        history.append({"step": name, "bid loss, trained on": bid_loss(tr, train_df, n),
                        "bid loss, new auction": bid_loss(va, val_df, n), "a": n["a"], "b": n["b"], **{f"c {k}": n["c"][k] for k in KINDS},
                        **{f"f {k}": n["f"][k] for k in KINDS}, "bar p": n["bar"]["p"], "bar g": n["bar"]["g"], "bar h": n["bar"]["h"], "keen": n["keen"], "seconds": time.time() - began})
        if verbose:
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in history[-1].items()}, flush=True)
        return result, n, (tr, phi_tr), (va, phi_va)

    def own_value():
        """
        Per training row, the log value of its player before needs and auction state, from
        networks that did not see that auction: a third of the auctions is left out at a time.
        """
        years, out, begin = sorted(train_df["auction_year"].unique()), np.zeros(len(train_df)), {"f": {k: 0.0 for k in KINDS}}
        for part in range(GROUPS):
            away = train_df["auction_year"].isin(years[part::GROUPS]).to_numpy()
            rows = [train_df[m].reset_index(drop=True) for m in (~away, away)]
            for r in rows:
                r.attrs = dict(train_df.attrs)
            with _config(data={"silent_teams": "base_price"}, model={"war_push": {"start": begin}}):
                other = T.train_from_prepared((*rows, encoders, roles), seed=seed)
            out[away] = predict(other, rows[1])["predicted_mu"].to_numpy(float)
        return out

    result, numbers, tr, va = fit("values", {"f": {k: 0.0 for k in KINDS}})

    targets = role_targets(train_df, tags) if settings["role_targets"] is None else None
    settings["war"], settings["follow"] = {k: numbers[k] for k in ("a", "b", "c", "bar", "keen")}, 1.0
    editions = [_editions(f, tags, min_squad, settings, int(seed), targets, phi) for f, phi in (tr, va)]
    usual = average_price(train_df)
    penalty = [usual if settings[k] is None else float(settings[k]) for k in ("role_penalty", "squad_penalty")]
    agent = Agent(editions[0][0].game.roles.shape[1], role_penalty_vector(penalty[0]), penalty[1], seed=int(seed))
    agent.net.money_weight = float(settings["money_weight"] or 1.0)
    every = editions[0] + editions[1]
    agent.learn([e.game for e in every], [e.market for e in every], iterations=int(settings["iterations"]), episodes=int(settings["episodes"]))
    for f, eds in zip((train_df, val_df), editions):
        f[RULE] = best_plan(f, eds, agent, clip)

    if short:                                     # from here on a player still to come counts by his value
        train_df, val_df = with_scarcity(train_df, own_value()), with_scarcity(val_df, va[0]["predicted_mu"])

    result, numbers, tr, va = fit("values with limits and wars", {**numbers, "f": share_of_plan()})

    teams = with_rule(val_df, va[0], numbers)          # what valuation_model/war_forecast.py reads
    for c in ("playerName", "lower", "upper", "focus_team_needed_max", *VENUE, *INDICES, *LEFT):
        if c in val_df:
            teams[c] = val_df[c].to_numpy()
    return {"teams": teams, "numbers": numbers, "history": pd.DataFrame(history), "venue": venue_check(result, val_df, va[0], numbers),
            "model": result["model"].state_dict(), "scalers": result["val_dataset"].scalers, "agent": agent.net.state_dict()}


def venue_check(result, rows, preds, numbers):
    """
    Do the home-ground numbers do anything, and the right thing? The model is
    asked again with every team given the SAME home ground for a player (the
    average over the teams in for him), and with each number moved from the
    10th to the 90th percentile of its values.
    """
    have = [c for c in VENUE if c in rows]
    if not have or VENUE[0] not in rows.attrs.get("player_feature_columns", []):
        return None
    lot = [rows["auction_year"], rows["auction_order"]]
    mu = preds["predicted_mu_effective"].to_numpy(float)
    same = rows.copy(); same.attrs = dict(rows.attrs)
    for c in have:
        same[c] = rows.groupby(lot)[c].transform("mean")
    flat = predict(result, same)
    out = {"bid loss": bid_loss(preds, rows, numbers), "bid loss, same home ground for every team": bid_loss(flat, rows, numbers),
           "typical change of a team's value": float(np.abs(mu - flat["predicted_mu_effective"].to_numpy(float)).mean())}
    for role in ("bat", "bowl"):
        c, shown = [f"venue_{role}_impact_home", f"venue_{role}_fit_home"], rows[f"venue_{role}_is_missing"].to_numpy(float) < 0.5
        fit = rows[c[1]].to_numpy(float)
        # what differs between two teams for one player is his fit, and the impact moves with it
        gap = np.diff(np.quantile((rows[c[1]] - rows.groupby(lot)[c[1]].transform("mean"))[shown], [0.1, 0.9]))[0]
        moved = rows.copy(); moved.attrs = dict(rows.attrs)
        moved[c[0]], moved[c[1]] = rows[c[0]] + gap, fit + gap
        change = predict(result, moved)["predicted_mu_effective"].to_numpy(float) - mu
        out[f"{role}: better home ground, change of value"] = float(change[shown].mean())
        out[f"{role}: share of rows where it goes up"] = float((change[shown] > 0).mean())
    return out
