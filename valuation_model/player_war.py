"""
Player war model: will this lot turn into a bidding war, and how far will
the price go, from three groups of inputs:

    market    the war model's features known before the lot (the base
              price, who can still bid, who needs him, how rich they are),
              war_model.BASE_FEATURES
    player    his career record, age, last price, roles and venue fit
    network   what the valuation network says about the lot: its top two
              team values over base, its spread, and the chance and size
              of a war in its own simulated auction

One specification for every edition. Nothing in it says which year or
which kind of auction (mega or mini) a lot belongs to: the auction shows
only through what the teams have and need at that moment.

The form is war_model's: price = base with probability 1 - p, else
base * exp(m + s z), p from a ridge logistic regression and m from a ridge
regression on contested lots. The player and network groups carry a second,
stronger penalty, because there are about 40 of them on a few hundred sold
lots. It is chosen by leaving out one TRAINING edition at a time, once for
the chance (log loss) and once for the size (squared log error).

The network's inputs must be OUT OF SAMPLE for every row, training rows
included: a network that trained on an edition has seen its prices, so its
values there look better than they will on the next auction.
src/held_out.py makes them, one fit per earlier edition with that edition
held out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from valuation_model.war_model import (
    BASE_FEATURES,
    _ridge_logistic,
    _ridge_ols,
    war_training_table,
)

MARKET_FEATURES = BASE_FEATURES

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

LOT = ["auction_year", "auction_order"]
PENALTIES = (3.0, 10.0, 30.0, 100.0, 300.0)

# Career rates are pulled towards a typical T20 rate with this many balls'
# weight, so ten balls faced do not read as a strike rate of 240.
_PRIOR_BALLS = 120.0
_TYPICAL = {"runs_per_ball": 1.3, "boundaries_per_ball": 0.15,
            "conceded_per_ball": 1.4, "wickets_per_ball": 0.05}
_TYPICAL_AGE = 27.0


########################################################################
# Inputs
########################################################################


def player_features(frame):
    """
    PLAYER_FEATURES for every lot of a training/validation frame (one row
    per lot and team; the player columns repeat over a lot's teams), with
    auction_year and auction_order. A column the build does not have (the
    venue columns, when venue_impact is off) reads as 0.
    """
    f = frame.drop_duplicates(LOT)

    def col(name):
        if name not in f.columns:
            return np.zeros(len(f))
        return pd.to_numeric(f[name], errors="coerce").fillna(0.0).to_numpy(float)

    def rate(count, balls, typical):
        return (count + _PRIOR_BALLS * _TYPICAL[typical]) / (balls + _PRIOR_BALLS)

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
    base, and the median log(price / base) when they do. Draws are seeded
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
                     "nn_war_size": float(np.median(war)) if len(war) >= 10 else 0.0})
    return pd.DataFrame(rows, columns=LOT + list(NETWORK_FEATURES))


def mean_network_features(predictions, n_draws=2000):
    """network_features averaged over a list of prediction frames, one per
    seed. Every frame must cover the same lots."""
    parts = [network_features(p, n_draws).set_index(LOT) for p in predictions]
    if any(not p.index.equals(parts[0].index) for p in parts):
        raise ValueError("the seeds' predictions cover different lots")
    return (sum(parts) / len(parts)).reset_index()


def player_war_table(frame, tag_table, network=None, **array_kwargs):
    """
    One row per lot of `frame` (the training frame, the report edition's,
    or both): war_training_table's market features and outcomes, the player
    features and, given `network` (network_features of OUT-OF-SAMPLE
    predictions), the network's. A lot no team could bid on has no network
    row; it gets the edition's means.
    """
    t = war_training_table(frame, tag_table, **array_kwargs)
    t = t.drop(columns="mega").merge(player_features(frame), on=LOT, how="left",
                                     validate="one_to_one")
    if network is not None:
        t = t.merge(network, on=LOT, how="left", validate="one_to_one")
        nn = list(NETWORK_FEATURES)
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


@dataclass
class PlayerWarModel:
    """
    WarModel's two regressions with two penalties: l2 on the market
    features, l2_chance / l2_size on the others. Same predict() columns, so
    two_part_forecast takes either. fit() uses the penalties given;
    fit_player_war_model chooses them.
    """
    features: tuple = MARKET_FEATURES + PLAYER_FEATURES + NETWORK_FEATURES
    l2: float = 1.0
    l2_chance: float = 30.0
    l2_size: float = 30.0
    mean_: np.ndarray = field(default=None, repr=False)
    scale_: np.ndarray = field(default=None, repr=False)
    w_contest_: np.ndarray = field(default=None, repr=False)
    w_mult_: np.ndarray = field(default=None, repr=False)
    sd_mult_: float = None

    def _standardised(self, table):
        x = (table[list(self.features)].to_numpy(float) - self.mean_) / self.scale_
        return np.hstack([np.ones((len(x), 1)), x])

    def _shrink(self, penalty):
        # Scaling a column by sqrt(l2 / penalty) under the common penalty l2
        # is a penalty of `penalty` on it.
        own = [f in MARKET_FEATURES for f in self.features]
        return np.concatenate([[1.0], np.where(own, 1.0, np.sqrt(self.l2 / penalty))])

    def fit(self, table):
        t = table.dropna(subset=list(self.features))
        x = t[list(self.features)].to_numpy(float)
        self.mean_ = x.mean(axis=0)
        self.scale_ = np.where(x.std(axis=0) > 1e-9, x.std(axis=0), 1.0)
        X = self._standardised(t)
        y = t["contested"].to_numpy(float)
        c = y > 0.5
        if c.sum() < 20:
            raise ValueError("too few contested lots to fit the size of a war")
        k = self._shrink(self.l2_chance)
        self.w_contest_ = k * _ridge_logistic(X * k, y, self.l2)
        k = self._shrink(self.l2_size)
        size = t.loc[c, "log_multiple"].to_numpy(float)
        self.w_mult_ = k * _ridge_ols(X[c] * k, size, self.l2)
        self.sd_mult_ = float(np.sqrt(np.mean((size - X[c] @ self.w_mult_) ** 2)))
        return self

    def predict(self, table):
        X = self._standardised(table)
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ self.w_contest_, -30, 30)))
        return pd.DataFrame({"p_contested": p, "mult_mean": X @ self.w_mult_,
                             "mult_sd": np.full(len(table), self.sd_mult_)},
                            index=table.index)

    def coefficients(self):
        return pd.DataFrame({"contested_logit": self.w_contest_,
                             "log_multiple": self.w_mult_},
                            index=["intercept", *self.features])


def fit_player_war_model(table, features=None, sold_only=True,
                         penalties=PENALTIES, l2=1.0):
    """
    PlayerWarModel on player_war_table rows, its two penalties chosen by
    leaving out one edition of `table` at a time. features: default every
    feature the table has (without `network`, no network features).
    sold_only as in fit_war_model: the chance is given a sale.
    """
    if features is None:
        features = [f for f in MARKET_FEATURES + PLAYER_FEATURES + NETWORK_FEATURES
                    if f in table.columns]
    features = tuple(features)
    if sold_only:
        table = table[table["sold"] > 0]
    years = sorted(table["auction_year"].unique())
    if len(years) < 2:
        raise ValueError("choosing the penalties needs two training editions")
    chance, size = np.zeros(len(penalties)), np.zeros(len(penalties))
    for j, penalty in enumerate(penalties):
        for year in years:
            held = table[table["auction_year"] == year]
            m = PlayerWarModel(features, l2, penalty, penalty).fit(
                table[table["auction_year"] != year]).predict(held)
            p = np.clip(m["p_contested"].to_numpy(), 1e-3, 1 - 1e-3)
            c = held["contested"].to_numpy() > 0.5
            chance[j] -= np.log(np.where(c, p, 1 - p)).sum()
            size[j] += ((m["mult_mean"] - held["log_multiple"]).to_numpy()[c] ** 2).sum()
    return PlayerWarModel(features, l2, penalties[int(chance.argmin())],
                          penalties[int(size.argmin())]).fit(table)
