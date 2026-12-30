"""
The model: values, needs, bidding plan and wars, learned from the bids of the earlier auctions.

  1  values      fit the value network with every limit read as the value itself, and the push of
                 war bids at the same time (valuation_model/war_push.py). With these values, learn
                 the threshold above which a team fights, and how much sooner keener teams speak
  2  plan        the bidding agent practises auctions with these values, in which its rivals fight
                 wars by the same rule, and learns its best plan
  3  scarcity    from here on a player still to come counts in the scarcity index by his value. For
                 an earlier auction that value comes from a network that did not see the auction
  4  plan share  the share f_k of the plan that real teams follow, learned with the values from the
                 bids as they stand, before any war rule
  5  wars        with that f_k, fit the values again, now with the threshold and the push

    log value = log limit + f_k * log(value the plan needs / limit)

f_k has a step of its own because the threshold could do its work: a team that stays out at the
base price may be saving its money (the plan) or may only not want a fight (the threshold). So the
parts are learned in the order in which they happen: value, limit, war.

There is one loss throughout: how likely the recorded bids are. The numbers of the bidding rule are
stored under short names (saved models carry them): a, b, c are pi_0, pi_half and pi_max of the
push, bar p, g, h are theta_0, gamma and eta of the threshold, keen is kappa, and f is f_k.
"""

import time

import numpy as np
import pandas as pd
import torch

from input_creation_2.auction_dataset import IPLAuctionDataset
from input_creation_2.seasons import auction_kind
from input_creation_2.silent_teams import relabel_silent_teams
from src import settings, training
from src.practice_auctions import average_price, editions_of, role_targets, season_frame, value_frame, without_purse
from valuation_model.batching import lot_ids
from valuation_model.bidding_agent import Agent
from valuation_model.models import ValuationModel
from valuation_model.scarcity import AUCTION, LEFT, TEAM, with_scarcity
from valuation_model.squads import EditionArrays, eligible_rows, role_penalty_vector, role_tables
from valuation_model.war_forecast import PRICE, WORTH, learn_bar, match_hands
from valuation_model.war_push import COLUMNS, KINDS, POINTS, START, WarPushLoss, label_rows

RULE = [f"rule_{j}" for j in range(POINTS)]
GROUPS = 3                       # parts of the earlier auctions, for the value a player had without his own auction
NO_PUSH = {"a": 0.0, "b": 1.0, "c": {"mini": 0.0, "mega": 0.0}}
NO_PLAN = {k: 0.0 for k in KINDS}
INDICES = (*TEAM, *AUCTION)
VENUE = ["venue_bat_impact_home", "venue_bat_fit_home", "venue_bowl_impact_home", "venue_bowl_fit_home"]
# Columns of the held-out rows that the forecast and the report read besides the predictions.
CARRIED = ("playerName", "lower", "upper", "focus_team_needed_max", *VENUE, *INDICES, *LEFT)


def labelled(frame):
    """The rows a fit uses, with what each bid says about a limit."""
    out = relabel_silent_teams(frame)
    out = out[out["observation_type"] != "unknown"].reset_index(drop=True)
    out.attrs = dict(frame.attrs)
    out["war_mega"] = [float(auction_kind(y) == "mega") for y in out["auction_year"]]
    out = without_purse(label_rows(out))
    out["war_room"] = 1.0
    out[RULE] = 0.0
    return out


def add_room(frame, tables, min_squad, with_bids):
    """war_room: log of the most the team can pay over the base price. with_bids: the bids of these auctions may be used."""
    room = np.ones(len(frame))
    years = frame["auction_year"].to_numpy()
    for y in sorted(set(years)):
        index = np.flatnonzero(years == y)
        f = frame.iloc[index].reset_index(drop=True)
        arr = EditionArrays(f, tables[y], min_squad_size=min_squad)
        i = f["auction_order"].map({o: n for n, o in enumerate(arr.order)}).to_numpy()
        k = f["team"].map({t: n for n, t in enumerate(arr.teams)}).to_numpy()
        most = arr.max_bid[i, k]
        if with_bids:       # a bid above what the replay says a team could pay shows that it could
            most = np.maximum(most, 1.02 * f["lower"].to_numpy(float))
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
    """Negative log-likelihood per row of the bids of `rows` under `preds`."""
    column = lambda d, c: torch.tensor(d[c].to_numpy(float))
    with torch.no_grad():
        return float(WarPushLoss(learn_push=False, start=numbers)(
            mu=column(preds, "predicted_mu_effective"), sigma=column(preds, "predicted_sigma"), tau=column(preds, "predicted_tau"),
            lower_bid=column(rows, "lower"), upper_bid=column(rows, "upper"), lot_index=torch.tensor(lot_ids(rows)),
            war=column(rows, COLUMNS)))


def predict(result, frame):
    """Predictions of a fitted model on `frame`, in each row's own money."""
    data = IPLAuctionDataset(training.normalise_prices(frame, training.price_scale(frame)), result["encoders"], result["scalers"])
    return season_frame(result["model"], data, next(result["model"].parameters()).device)


class Fold:
    """The rows of the earlier auctions and of the held-out one while the model is learned from them."""

    def __init__(self, prepared, seed, cfg):
        earlier, new, self.encoders, _ = prepared
        self.seed, self.cfg = int(seed), cfg
        self.earlier, self.new = (with_scarcity(labelled(f)) for f in (earlier, new))
        self.tables, self.min_squad = role_tables(self.earlier, self.new), cfg["data"]["min_squad_size"]
        self.earlier["war_room"] = add_room(self.earlier, self.tables, self.min_squad, with_bids=True)
        self.new["war_room"] = add_room(self.new, self.tables, self.min_squad, with_bids=False)      # its bids are what is forecast
        self.history = []

    def saved(self, part):
        """A value network of a finished training, on the rows of the held-out auction."""
        new = training.normalise_prices(self.new, training.price_scale(self.new))
        size = {k: len(self.new.attrs[c]) for k, c in (("player_dim", "player_feature_columns"), ("team_state_dim", "team_state_columns"),
                                                       ("auction_state_dim", "auction_state_columns"), ("num_role_features", "role_columns"))}
        model = ValuationModel.from_config(self.cfg, {**size, "num_teams": len(self.encoders.get_encoder("team").classes_)})
        model.load_state_dict(part["model"])
        return {"model": model.eval(), "new_dataset": IPLAuctionDataset(new, self.encoders, part["scalers"])}

    def note(self, step, began, **numbers):
        self.history.append({"step": step, **numbers, "seconds": time.time() - began})
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in self.history[-1].items()}, flush=True)

    def fit(self, earlier, new, **loss):
        """One training of the value network. loss: what WarPushLoss learns and starts from."""
        criterion = WarPushLoss(**loss)
        result = training.fit(earlier, new, self.encoders, criterion, self.seed, self.cfg)
        return result, criterion.numbers()

    def plan_share(self):
        """Step 4: f, and nothing else of this fit is kept."""
        began = time.time()
        _, n = self.fit(as_they_stand(self.earlier), as_they_stand(self.new),
                        learn_push=False, learn_f=True, start={**NO_PUSH, "f": START["f"]})
        self.note("plan share", began, **{f"f {k}": n["f"][k] for k in KINDS})
        return n["f"]

    def values(self, name, start):
        """
        Steps 1 and 5: (result, numbers, (predictions, needs) of the earlier rows and of the new ones).
        The threshold learned here goes into the labels of the next fit.
        """
        began = time.time()
        result, n = self.fit(self.earlier, self.new, start=start)
        n["f"] = dict(start["f"])
        old, new = (value_frame(result, d) for d in ("train_dataset", "new_dataset"))
        past = with_rule(self.earlier, old[0], n)
        n["bar"] = learn_bar(past, self.earlier["auctionPrice"].notna(), self.earlier["war_hands"] > 0)
        n["keen"] = match_hands(past, self.earlier["war_hands"], n)
        self.earlier, self.new = label_rows(self.earlier, n["bar"]), label_rows(self.new, n["bar"])
        self.note(name, began, **{
            "bid loss, trained on": bid_loss(old[0], self.earlier, n), "bid loss, new auction": bid_loss(new[0], self.new, n),
            "a": n["a"], "b": n["b"], **{f"c {k}": n["c"][k] for k in KINDS}, **{f"f {k}": n["f"][k] for k in KINDS},
            **{f"bar {k}": v for k, v in n["bar"].items()}, "keen": n["keen"]})
        return result, n, old, new

    def editions(self, numbers, *values):
        """The auctions as the agent plays them, one list for each value_frame in `values`."""
        targets = role_targets(self.earlier, self.tables)
        war = {k: numbers[k] for k in ("a", "b", "c", "bar", "keen")}
        return [editions_of(preds, self.tables, self.min_squad, war, self.cfg["agent"]["paths"], self.seed, targets, needs) for preds, needs in values]

    def new_agent(self, editions):
        penalty = average_price(self.earlier)
        return Agent(editions[0].game.roles.shape[1], role_penalty_vector(penalty), penalty, self.cfg["agent"]["money_weight"], seed=self.seed)

    def practise(self, numbers, old, new):
        """Step 2: the bidding agent, and its plan as the RULE columns of the rows."""
        s, editions = self.cfg["agent"], self.editions(numbers, old, new)
        agent, every = self.new_agent(editions[0]), editions[0] + editions[1]
        agent.learn([e.game for e in every], [e.market for e in every], iterations=s["iterations"], episodes=s["episodes"])
        for f, eds in zip((self.earlier, self.new), editions):
            f[RULE] = best_plan(f, eds, agent, s["clip"])
        return agent

    def own_value(self):
        """
        Step 3. Per earlier row, the log value of its player before needs and auction state, from
        networks that did not see that auction: a third of the auctions is left out at a time.
        """
        years, out = sorted(self.earlier["auction_year"].unique()), np.zeros(len(self.earlier))
        for part in range(GROUPS):
            away = self.earlier["auction_year"].isin(years[part::GROUPS]).to_numpy()
            rows = [self.earlier[m].reset_index(drop=True) for m in (~away, away)]
            for r in rows:
                r.attrs = dict(self.earlier.attrs)
            other, _ = self.fit(*rows, start={"f": NO_PLAN})
            out[away] = predict(other, rows[1])["predicted_mu"].to_numpy(float)
        return out


def held_out(rows, preds, numbers):
    """What the forecast and the report read: the held-out rows with values, limits and situation."""
    teams = with_rule(rows, preds, numbers)
    for c in CARRIED:
        teams[c] = rows[c].to_numpy()
    return teams


def forecast(fit, prepared, seed, cfg=None):
    """
    `teams` of `train` again, from the weights of a finished training and the table alone: nothing
    is learned here. The earlier auctions in `prepared` only give the agent's squad targets and its
    penalty for an empty place.
    """
    fold, first = Fold(prepared, seed, cfg or settings.load()), fit["first"]
    values = value_frame(fold.saved(first), "new_dataset")
    editions, = fold.editions(first["numbers"], values)
    agent = fold.new_agent(editions)
    agent.net.load_state_dict(fit["agent"])
    fold.new[RULE] = best_plan(fold.new, editions, agent, fold.cfg["agent"]["clip"])
    fold.new = label_rows(with_scarcity(fold.new, values[0]["predicted_mu"]), fit["numbers"]["bar"])
    preds, _ = value_frame(fold.saved(fit), "new_dataset")
    return held_out(fold.new, preds, fit["numbers"])


def train(prepared, seed=0, cfg=None):
    """
    prepared: (rows of the earlier auctions, rows of the held-out one, encoders, role columns) of
    src/table.py. cfg: src.settings.load().

    Returns a dict: teams (held-out rows with values, curves of the limits and situation, what
    valuation_model/war_forecast.py reads), numbers (a, b, c, f, bar, keen), history (one row per
    step), venue (what the home-ground numbers do), and all that `forecast` needs to work out teams
    again: the weights of the value network (model, with the scalers of its inputs), of the bidding
    agent (agent), and of the network of step 1 with its numbers (first), whose values the agent plays with.
    """
    fold = Fold(prepared, seed, cfg or settings.load())
    start, numbers, old, new = fold.values("values", {"f": NO_PLAN})
    first = {"model": start["model"].state_dict(), "scalers": start["scalers"], "numbers": numbers}
    agent = fold.practise(numbers, old, new)
    fold.earlier, fold.new = with_scarcity(fold.earlier, fold.own_value()), with_scarcity(fold.new, new[0]["predicted_mu"])
    result, numbers, _, (preds, _) = fold.values("values with limits and wars", {**numbers, "f": fold.plan_share()})

    return {"teams": held_out(fold.new, preds, numbers), "numbers": numbers, "first": first, "history": pd.DataFrame(fold.history), "venue": venue_check(result, fold.new, preds, numbers),
            "model": result["model"].state_dict(), "scalers": result["scalers"], "agent": agent.net.state_dict()}


def venue_check(result, rows, preds, numbers):
    """
    Do the home-ground numbers do anything, and the right thing? The model is
    asked again with every team given the SAME home ground for a player (the
    average over the teams in for him), and with each number moved from the
    10th to the 90th percentile of its values.
    """
    lot = [rows["auction_year"], rows["auction_order"]]
    mu = preds["predicted_mu_effective"].to_numpy(float)
    same = rows.copy(); same.attrs = dict(rows.attrs)
    for c in VENUE:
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
