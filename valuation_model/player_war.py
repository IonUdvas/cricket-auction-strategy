"""
Player war model: will this lot turn into a bidding war, and how far will
the price go, from four groups of inputs:

    market    the war model's features known before the lot (the base
              price, who can still bid, who needs him, how rich they are),
              war_model.BASE_FEATURES
    so far    the share of lots already sold in this auction that went
              above base, pulled towards one half while few have sold
    player    his career record, age, last price, roles and venue fit
    network   what the valuation network says about the lot: its top two
              team values over base, its spread, and the chance and size
              of a war in its own simulated auction

One specification for every edition. Nothing in it says which year or
which kind of auction (mega or mini) a lot belongs to: the auction shows
only through what the teams have and need at that moment, and how its
earlier lots went. Before an auction's first lot "so far" is neutral.

The form is war_model's: price = base with probability 1 - p, else
base * exp(m + s z).

* The chance p comes from a ridge logistic regression with two questions
  in it: did the lot sell (every lot), and did it go above base (sold
  lots). Each question has its own market coefficients; the player and
  network coefficients are shared, so what makes a player wanted is learned
  from the unsold lots as well. learn_from_unsold=False asks only the
  second question.
* The size m comes from a ridge regression on the contested lots, without
  the "so far" input.

The player and network groups carry a second, stronger penalty, because
there are about 30 of them on a few hundred sold lots. It is chosen by
leaving out one TRAINING edition at a time, once for the chance (log loss)
and once for the size (squared log error).

The network's inputs must be OUT OF SAMPLE for every row, training rows
included: a network that trained on an edition has seen its prices, so its
values there look better than they will on the next auction.
src/held_out.py makes them, one fit per earlier edition with that edition
held out.

NetworkFirstModel turns the order round: the network sets the price, and the
market moves it. It starts from the network's own chance and size of a war
and fits only corrections to them; the forecast for a sold lot
(network_first_forecast) is the network's price, raised where the corrected
model expects more, and held at base where a PlayerWarModel expects no war.
PlayerWarModel uses the network as one input of many.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from valuation_model.war_model import (
    BASE_FEATURES,
    _ridge_logistic,
    _ridge_ols,
    add_prices,
    tag_tables_by_edition,
    two_part_forecast,
    war_training_table,
)

MARKET_FEATURES = BASE_FEATURES
SO_FAR_FEATURES = ("share_contested_so_far",)

PLAYER_ROLES = ("pace", "finger_spin", "wrist_spin", "wicketkeeper", "opener",
                "finisher", "batting_allrounder", "bowling_allrounder")
PLAYER_FEATURES = (
    "pl_history", "pl_matches", "pl_bat_runs", "pl_wickets", "pl_strike_rate",
    "pl_boundary_rate", "pl_economy", "pl_wicket_rate", "pl_age", "pl_age_sq",
    "pl_no_salary", "pl_log_salary", "pl_capped",
    *(f"pl_{r}" for r in PLAYER_ROLES), "pl_venue_bat", "pl_venue_bowl",
)
NETWORK_FEATURES = ("nn_top1", "nn_top2", "nn_sigma", "nn_tau",
                    "nn_war_logit", "nn_war_size")
# The network's own price for the lot, log(price / base): the median of its
# simulated auction. NetworkFirstModel starts from it; it is not an input of
# PlayerWarModel.
NETWORK_PRICE = "nn_price"

LOT = ["auction_year", "auction_order"]
PENALTIES = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
# "So far" starts at one half with the weight of this many sold lots.
_PRIOR_LOTS = 10.0

# Career rates are pulled towards a typical T20 rate with this many balls'
# weight, so ten balls faced do not read as a strike rate of 240.
_PRIOR_BALLS = 120.0
_TYPICAL = {"runs_per_ball": 1.3, "boundaries_per_ball": 0.15,
            "conceded_per_ball": 1.4, "wickets_per_ball": 0.05}
_TYPICAL_AGE = 27.0
# In a build only when their switches are on; anything else must be there.
_OPTIONAL = ("venue_bat_fit_home", "venue_bowl_fit_home")


########################################################################
# Inputs
########################################################################


def player_features(frame, prior_balls=_PRIOR_BALLS):
    """
    PLAYER_FEATURES for every lot of a training/validation frame (one row
    per lot and team; the player columns repeat over a lot's teams), with
    auction_year and auction_order. The venue columns read as 0 when the
    build does not have them (venue_impact off); any other missing column
    raises. prior_balls: the weight of a typical rate in a career rate.
    """
    f = frame.drop_duplicates(LOT)

    def col(name):
        if name in _OPTIONAL and name not in f.columns:
            return np.zeros(len(f))
        return pd.to_numeric(f[name], errors="coerce").fillna(0.0).to_numpy(float)

    def rate(count, balls, typical):
        return (count + prior_balls * _TYPICAL[typical]) / (balls + prior_balls)

    faced, bowled = col("bat_balls"), col("bowl_balls")
    age = np.where((col("age_is_missing") > 0.5) | (col("age") <= 0),
                   _TYPICAL_AGE, col("age"))
    salary = col("last_salary")
    no_salary = (col("last_salary_is_missing") > 0.5) | (salary <= 0)
    base = np.maximum(col("basePrice"), 1e-9)
    out = {
        "pl_history": col("has_history"),
        "pl_matches": np.log1p(col("exp_matches")),
        "pl_bat_runs": np.log1p(col("bat_runs")),
        "pl_wickets": np.log1p(col("bowl_wickets")),
        "pl_strike_rate": 100 * rate(col("bat_runs"), faced, "runs_per_ball"),
        "pl_boundary_rate": rate(col("bat_fours") + col("bat_sixes"), faced,
                                 "boundaries_per_ball"),
        "pl_economy": 6 * rate(col("bowl_runs"), bowled, "conceded_per_ball"),
        "pl_wicket_rate": rate(col("bowl_wickets"), bowled, "wickets_per_ball"),
        "pl_age": age,
        "pl_age_sq": (age - _TYPICAL_AGE) ** 2,
        "pl_no_salary": no_salary.astype(float),
        "pl_log_salary": np.where(no_salary, 0.0,
                                  np.log(np.where(no_salary, 1.0, salary) / base)),
        "pl_capped": col("capped"),
        **{f"pl_{r}": col(r) for r in PLAYER_ROLES},
        "pl_venue_bat": col("venue_bat_fit_home"),
        "pl_venue_bowl": col("venue_bowl_fit_home"),
    }
    return pd.concat([f[LOT].reset_index(drop=True),
                      pd.DataFrame(out)[list(PLAYER_FEATURES)]], axis=1)


def network_features(predictions, n_draws=2000):
    """
    NETWORK_FEATURES per lot from the network's predictions (one row per
    lot and team: predicted_mu_effective, predicted_sigma, predicted_tau if
    any, basePrice and the team state), over the teams that could bid. The
    last two come from simulating the lot with the network's own values:
    among the draws in which it sells, the log odds that two teams pass
    base, and the median log(price / base) when they do. NETWORK_PRICE is
    the median log(price / base) over all of those draws. Draws are seeded
    per lot. Outcomes are not read.
    """
    from valuation_model.lookahead_backtest import eligible_rows

    p = predictions[eligible_rows(predictions)]
    rows = []
    for (year, order), g in p.groupby(LOT, sort=True):
        g = g.sort_values("team")
        mu = (g["predicted_mu_effective"].to_numpy(float)
              - np.log(float(g["basePrice"].iloc[0])))
        sigma = g["predicted_sigma"].to_numpy(float)
        tau = float(g["predicted_tau"].mean()) if "predicted_tau" in g else 0.0
        rng = np.random.default_rng([int(year), int(order)])
        draws = (mu + sigma * rng.standard_normal((n_draws, len(g)))
                 + tau * rng.standard_normal((n_draws, 1)))
        top = -np.sort(-draws, axis=1)
        sells = top[:, 0] >= 0
        second = top[sells, 1] if len(g) > 1 else np.full(sells.sum(), -np.inf)
        war = second[second > 0]
        chance = np.clip(len(war) / max(sells.sum(), 1), 0.005, 0.995)
        best = -np.sort(-mu)
        rows.append({"auction_year": year, "auction_order": order,
                     "nn_top1": best[0], "nn_top2": best[min(1, len(best) - 1)],
                     "nn_sigma": sigma.mean(), "nn_tau": tau,
                     "nn_war_logit": np.log(chance / (1 - chance)),
                     "nn_war_size": float(np.median(war)) if len(war) >= 10 else 0.0,
                     NETWORK_PRICE: (float(np.median(np.maximum(second, 0.0)))
                                     if sells.any() else 0.0)})
    return pd.DataFrame(rows, columns=LOT + list(NETWORK_FEATURES) + [NETWORK_PRICE])


def mean_network_features(predictions, n_draws=2000):
    """network_features averaged over a list of prediction frames, one per
    seed. Every frame must cover the same lots."""
    return mean_features([network_features(p, n_draws) for p in predictions])


def mean_features(parts):
    """The mean of several network_features tables, one per seed."""
    parts = [p.set_index(LOT).sort_index() for p in parts]
    if any(not p.index.equals(parts[0].index) for p in parts):
        raise ValueError("the seeds' predictions cover different lots")
    return (sum(parts) / len(parts)).reset_index()


def share_contested_so_far(table, prior_lots=_PRIOR_LOTS):
    """
    For every lot of a war_training_table, the share of the lots sold
    BEFORE it in the same auction that went above base, minus one half,
    shrunk to 0 while few have sold. A lot's own outcome is not read.
    """
    out = pd.Series(0.0, index=table.index)
    for _, g in table.sort_values("auction_order").groupby("auction_year"):
        sold = g["sold"].cumsum() - g["sold"]
        contested = g["contested"].cumsum() - g["contested"]
        out[g.index] = (contested - 0.5 * sold) / (sold + prior_lots)
    return out


def player_war_table(frame, tag_table=None, network=None, prior_lots=_PRIOR_LOTS,
                     prior_balls=_PRIOR_BALLS, **array_kwargs):
    """
    One row per lot of `frame` (the training frame, the report edition's,
    or both): war_training_table's market features and outcomes, how the
    auction has gone so far, the player features and, given `network` (network_features of OUT-OF-SAMPLE
    predictions), the network's. A lot no team could bid on has no network
    row; it gets the edition's means. tag_table: default, each edition's own
    tags from the frame (tag_tables_by_edition). prior_lots, prior_balls: see
    share_contested_so_far and player_features.
    """
    if tag_table is None:
        tag_table = tag_tables_by_edition(frame)
    t = war_training_table(frame, tag_table, **array_kwargs)
    t = t.drop(columns="mega").merge(player_features(frame, prior_balls), on=LOT, how="left",
                                     validate="one_to_one")
    t[SO_FAR_FEATURES[0]] = share_contested_so_far(t, prior_lots)
    if network is not None:
        t = t.merge(network, on=LOT, how="left", validate="one_to_one")
        nn = [c for c in (*NETWORK_FEATURES, NETWORK_PRICE) if c in t.columns]
        missing = t.loc[t["sold"] > 0, nn].isna().any(axis=1)
        if missing.any():
            raise ValueError(f"no network predictions for {int(missing.sum())} sold "
                             "lots: every edition in `frame` needs its own "
                             "held-out predictions")
        t[nn] = t[nn].fillna(t.groupby("auction_year")[nn].transform("mean"))
    return t


########################################################################
# The model
########################################################################


def _design(table, columns, mean, scale):
    return (table[list(columns)].to_numpy(float) - mean) / scale


def _moments(table, columns):
    x = table[list(columns)].to_numpy(float)
    sd = x.std(axis=0)
    return x.mean(axis=0), np.where(sd > 1e-9, sd, 1.0)


@dataclass
class PlayerWarModel:
    """
    The two regressions, with penalty l2 on the market and "so far"
    features and l2_chance / l2_size on the others. Same predict() columns
    as WarModel, so two_part_forecast takes either. fit() takes every lot,
    sold or not, and uses the penalties given; fit_player_war_model chooses
    them.
    """
    features: tuple = (MARKET_FEATURES + SO_FAR_FEATURES + PLAYER_FEATURES
                       + NETWORK_FEATURES)
    learn_from_unsold: bool = True
    l2: float = 1.0
    l2_chance: float = 30.0
    l2_size: float = 30.0
    chance_moments_: tuple = field(default=None, repr=False)
    size_moments_: tuple = field(default=None, repr=False)
    w_contest_: np.ndarray = field(default=None, repr=False)
    w_sold_: np.ndarray = field(default=None, repr=False)
    w_mult_: np.ndarray = field(default=None, repr=False)
    sd_mult_: float = None

    @property
    def size_features(self):
        return tuple(f for f in self.features if f not in SO_FAR_FEATURES)

    @staticmethod
    def _is_market(features):
        return np.array([f in MARKET_FEATURES + SO_FAR_FEATURES for f in features])

    def _fit_chance(self, t):
        sold = t[t["sold"] > 0]
        rows = t if self.learn_from_unsold else sold
        self.chance_moments_ = _moments(rows, self.features)
        market = self._is_market(self.features)
        # Scaling a column by sqrt(l2 / penalty) under the common penalty l2
        # is a penalty of `penalty` on it.
        k = np.where(market, 1.0, np.sqrt(self.l2 / self.l2_chance))
        X = _design(sold, self.features, *self.chance_moments_) * k
        y = sold["contested"].to_numpy(float)
        if not self.learn_from_unsold:
            w = _ridge_logistic(np.hstack([np.ones((len(X), 1)), X]), y, self.l2)
            self.w_contest_, self.w_sold_ = np.r_[w[0], w[1:] * k], None
            return
        # Columns: a free common intercept; per question its own intercept
        # (scaled so its penalty is light) and market block; the shared rest.
        A = _design(t, self.features, *self.chance_moments_) * k
        m, light = int(market.sum()), 3.0

        def stack(Z, question):
            own = np.hstack([np.full((len(Z), 1), light), Z[:, market]])
            blocks = [np.zeros_like(own), np.zeros_like(own)]
            blocks[question] = own
            return np.hstack([np.ones((len(Z), 1)), *blocks, Z[:, ~market]])

        w = _ridge_logistic(np.vstack([stack(A, 0), stack(X, 1)]),
                            np.r_[t["sold"].to_numpy(float), y], self.l2)
        out = []
        for question in (0, 1):
            own = w[1 + question * (m + 1):][:m + 1]
            coef = np.empty(len(self.features))
            coef[market], coef[~market] = own[1:], w[1 + 2 * (m + 1):]
            out.append(np.r_[w[0] + light * own[0], coef * k])
        self.w_sold_, self.w_contest_ = out

    def _fit_size(self, t):
        c = t[t["contested"] > 0]
        if len(c) < 20:
            raise ValueError("too few contested lots to fit the size of a war")
        self.size_moments_ = _moments(c, self.size_features)
        k = np.where(self._is_market(self.size_features), 1.0,
                     np.sqrt(self.l2 / self.l2_size))
        X = np.hstack([np.ones((len(c), 1)),
                       _design(c, self.size_features, *self.size_moments_) * k])
        size = c["log_multiple"].to_numpy(float)
        w = _ridge_ols(X, size, self.l2)
        self.w_mult_ = np.r_[w[0], w[1:] * k]
        self.sd_mult_ = float(np.sqrt(np.mean((size - X @ w) ** 2)))

    def fit(self, table):
        t = table.dropna(subset=list(self.features))
        self._fit_chance(t)
        self._fit_size(t)
        return self

    def predict(self, table):
        z = _design(table, self.features, *self.chance_moments_) @ self.w_contest_[1:]
        p = 1.0 / (1.0 + np.exp(-np.clip(z + self.w_contest_[0], -30, 30)))
        m = (_design(table, self.size_features, *self.size_moments_)
             @ self.w_mult_[1:] + self.w_mult_[0])
        return pd.DataFrame({"p_contested": p, "mult_mean": m,
                             "mult_sd": np.full(len(table), self.sd_mult_)},
                            index=table.index)

    def coefficients(self):
        """Per standardised input: on the log odds of a contested sale, of a
        sale (when unsold lots were used) and on the log multiple."""
        names = ["intercept", *self.features]
        out = pd.DataFrame({"contested_logit": self.w_contest_}, index=names)
        if self.w_sold_ is not None:
            out["sold_logit"] = self.w_sold_
        out["log_multiple"] = pd.Series(self.w_mult_,
                                        index=["intercept", *self.size_features])
        return out


def _log_loss(p, y):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return -np.log(np.where(np.asarray(y) > 0.5, p, 1 - p))


def fit_player_war_model(table, features=None, learn_from_unsold=True,
                         penalties=PENALTIES, l2=1.0):
    """
    PlayerWarModel on player_war_table rows (every lot, sold or not), its
    two penalties chosen by leaving out one edition of `table` at a time and
    scoring its sold lots. p_contested is the chance of a war given a sale.
    features: default every feature the table has (without `network`, no
    network features).
    """
    if features is None:
        features = [f for f in PlayerWarModel().features if f in table.columns]
    features = tuple(features)
    years = sorted(table["auction_year"].unique())
    if len(years) < 2:
        raise ValueError("choosing the penalties needs two training editions")

    def model(chance, size):
        return PlayerWarModel(features, learn_from_unsold, l2, chance, size)

    if set(features) <= set(MARKET_FEATURES + SO_FAR_FEATURES):
        return model(l2, l2).fit(table)      # nothing the penalties act on
    chance, size = np.zeros(len(penalties)), np.zeros(len(penalties))
    for j, penalty in enumerate(penalties):
        for year in years:
            held = table[(table["auction_year"] == year) & (table["sold"] > 0)]
            m = model(penalty, penalty).fit(
                table[table["auction_year"] != year]).predict(held)
            chance[j] += _log_loss(m["p_contested"], held["contested"]).sum()
            size[j] += ((m["mult_mean"] - held["log_multiple"]) ** 2).sum()
    return model(penalties[int(chance.argmin())],
                 penalties[int(size.argmin())]).fit(table)


########################################################################
# The network first
########################################################################


def _offset_logistic(x, y, offset, penalty, iters=60):
    w = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(offset + x @ w, -30, 30)))
        h = (x * (p * (1 - p))[:, None]).T @ x + np.diag(penalty)
        step = np.linalg.solve(h + 1e-9 * np.eye(len(w)),
                               x.T @ (p - y) + penalty * w)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


@dataclass
class NetworkFirstModel:
    """
    The network's chance and size of a war, plus corrections:

        logit(p) = nn_war_logit + a0 + a1 z(nn_war_logit) + a . z(market)
        m        = nn_war_size  + b0 + b1 z(nn_war_size)  + b . z(market)

    fitted on sold lots (p) and contested lots (m). The corrections are
    penalised towards zero, so where past auctions say nothing the network's
    own answer stands: l2 on the network's rescaling, l2_chance and l2_size
    on the market inputs, none on the intercepts. Same predict() columns as
    WarModel.
    """
    corrections: tuple = MARKET_FEATURES + SO_FAR_FEATURES
    l2: float = 1.0
    l2_chance: float = 10.0
    l2_size: float = 30.0
    chance_moments_: tuple = field(default=None, repr=False)
    size_moments_: tuple = field(default=None, repr=False)
    w_chance_: np.ndarray = field(default=None, repr=False)
    w_size_: np.ndarray = field(default=None, repr=False)
    sd_mult_: float = None

    def _x(self, table, anchor, moments):
        z = _design(table, (anchor, *self.corrections), *moments)
        return np.hstack([np.ones((len(z), 1)), z])

    def fit(self, table):
        def penalty(value):
            return np.r_[1e-6, self.l2, np.full(len(self.corrections), value)]

        sold = table[table["sold"] > 0]
        war = sold[sold["contested"] > 0]
        if len(war) < 20:
            raise ValueError("too few contested lots to fit the size of a war")
        self.chance_moments_ = _moments(sold, ("nn_war_logit", *self.corrections))
        self.w_chance_ = _offset_logistic(
            self._x(sold, "nn_war_logit", self.chance_moments_),
            sold["contested"].to_numpy(float), sold["nn_war_logit"].to_numpy(float),
            penalty(self.l2_chance))
        self.size_moments_ = _moments(war, ("nn_war_size", *self.corrections))
        x = self._x(war, "nn_war_size", self.size_moments_)
        gap = (war["log_multiple"] - war["nn_war_size"]).to_numpy(float)
        self.w_size_ = np.linalg.solve(x.T @ x + np.diag(penalty(self.l2_size)),
                                       x.T @ gap)
        self.sd_mult_ = float(np.sqrt(np.mean((gap - x @ self.w_size_) ** 2)))
        return self

    def predict(self, table):
        z = (table["nn_war_logit"].to_numpy(float)
             + self._x(table, "nn_war_logit", self.chance_moments_) @ self.w_chance_)
        m = (table["nn_war_size"].to_numpy(float)
             + self._x(table, "nn_war_size", self.size_moments_) @ self.w_size_)
        return pd.DataFrame({"p_contested": 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))),
                             "mult_mean": m,
                             "mult_sd": np.full(len(table), self.sd_mult_)},
                            index=table.index)


def fit_network_first_model(table, corrections=MARKET_FEATURES + SO_FAR_FEATURES,
                            penalties=(1.0, *PENALTIES)):
    """
    NetworkFirstModel on player_war_table rows, the penalties on its
    corrections chosen by leaving out one edition of `table` at a time.
    """
    years = sorted(table["auction_year"].unique())
    if len(years) < 2:
        raise ValueError("choosing the penalties needs two training editions")
    chance, size = np.zeros(len(penalties)), np.zeros(len(penalties))
    for j, penalty in enumerate(penalties):
        for year in years:
            held = table[(table["auction_year"] == year) & (table["sold"] > 0)]
            m = NetworkFirstModel(tuple(corrections), l2_chance=penalty,
                                  l2_size=penalty).fit(
                table[table["auction_year"] != year]).predict(held)
            chance[j] += _log_loss(m["p_contested"], held["contested"]).sum()
            size[j] += ((m["mult_mean"] - held["log_multiple"]) ** 2).sum()
    return NetworkFirstModel(tuple(corrections),
                             l2_chance=penalties[int(chance.argmin())],
                             l2_size=penalties[int(size.argmin())]).fit(table)


def network_first_forecast(model, table, quantile=0.8, chance=None,
                           hold_below=0.5):
    """
    two_part_forecast of a NetworkFirstModel, with the network's own price
    (network_price) as the floor of the point forecast: price_median is the
    larger of the two, and `raised` says where the model raised it.

    chance: a fitted war model (fit_player_war_model) that decides who sells
    at base. A lot whose chance of a war it puts below `hold_below` is priced
    at base (`held`), whatever the network says; the others keep the price
    above. Its chance replaces the model's own in every price, so
    price_median, price_mean, price_high, price_cvar, price_q and p_war all
    describe the forecast that p_contested reports. The network says what a player is
    worth, but since silent teams are bounded by the sale price instead of
    the base price it prices most uncontested sales above base; the war
    model's chance does not depend on that bound. One half is where the
    median of "base, or a war" leaves the base price, not a tuned number.

    price_median is the typical price and price_mean the average one, which
    is higher for most lots because prices have a long right tail. Use the
    first for one player's likely price, the second for expected spending.
    price_high is what he should pass about 1 time in 10, and price_cvar the
    average over that dearest tenth. Both are for reporting only.
    The network's floor and the hold at base apply to price_median only.
    """
    out = two_part_forecast(model, table, quantile)
    if chance is not None:
        out["p_contested"] = chance.predict(table)["p_contested"].to_numpy(float)
        out = add_prices(out, quantile)
    out["network_price"] = out["base"] * np.exp(table[NETWORK_PRICE].to_numpy(float))
    out["raised"] = out["price_median"] > out["network_price"] * (1 + 1e-9)
    out["price_median"] = np.maximum(out["price_median"], out["network_price"])
    if chance is not None:
        out["held"] = out["p_contested"] < hold_below
        out["raised"] &= ~out["held"]
        out["price_median"] = np.where(out["held"], out["base"], out["price_median"])
    return out
