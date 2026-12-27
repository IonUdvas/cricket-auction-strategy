"""
Prices for one auction from the alternate method, trained from the start.

    values and limits      src/rl_double_training.py (double training)
    bidding wars           valuation_model/player_war.py
    mock prices, optional  valuation_model/mock_prices.py

    prep = prepare_holdout_data(train_years=[2018, ..., 2025], val_years=[2026],
                                player_role_df=roles)
    prices = price_auction(prep, 2026)

network="default" runs the same steps with the default network and no agent,
so the two methods can be compared on the same lots and the same war model.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager

import pandas as pd

from src import training as T
from src.held_out import ID_COLUMNS, hold_out, with_lot_ids
from src.rl_double_training import train_rl_double
from valuation_model import player_war as PW
from valuation_model.ceilings import ceiling_network_features
from valuation_model.mock_prices import (
    DEFAULT_WEIGHT, attach_mock_prices, load_mock_prices, move_prices)


# Both networks are fitted with the shared lot effect and this step budget.
# A forecast averages the network features of several training runs.
CONFIG = {"shared_effect": True, "budget_steps": 4500, "seeds": (0, 1, 2)}

# The war model's shrinkage behind the alternate method, chosen on the price
# error of 2022-2026 and meant for the next auction. The default network keeps
# player_war's own values.
WAR_PRIORS = {"prior_lots": 30.0, "prior_balls": 240.0}


@contextmanager
def settings(steps=CONFIG["budget_steps"]):
    """src.training.config with CONFIG in force, put back afterwards."""
    old = copy.deepcopy(T.config)
    T.config["model"]["shared_effect"] = CONFIG["shared_effect"]
    T.config["training"]["budget_steps"] = steps
    try:
        yield
    finally:
        T.config.clear()
        T.config.update(old)


def double_training(prep, seed=0, steps=CONFIG["budget_steps"], n_draws=4000, **agent):
    """
    (train_rl_double's result, network features of each held-out lot read
    from the limits). `agent` overrides the rl_double block of the config.
    """
    with settings(steps):
        cfg = {**T.config, "rl_double": {**(T.config.get("rl_double") or {}), **agent}}
        result = train_rl_double(prep, seed=seed, cfg=cfg, n_draws=n_draws)
    values = result["rl_values"].copy()
    for c in ID_COLUMNS:
        values[c] = result["val_dataset"].training_df[c].to_numpy()
    return result, ceiling_network_features(values, *result["rl_curves"])


def follow_losses(prep, shares=(0.0, 0.15, 0.3, 0.6, 1.0), seed=0, steps=CONFIG["budget_steps"]):
    """
    Held-out bid loss of every training edition of `prep` (rows) at each
    follow share (columns), for rl_double_training.fit_follow. To forecast
    an auction with shares that never saw it:

        price_auction(prep, 2026, follow=fit_follow(follow_losses(prep)))
    """
    out = {}
    for year in sorted(prep[0]["auction_year"].unique()):
        held, start, row = hold_out(prep, year), None, {}
        for f in shares:
            with settings(steps):
                cfg = {**T.config, "rl_double": {**(T.config.get("rl_double") or {}), "follow": f}}
                r = train_rl_double(held, seed=seed, cfg=cfg, start=start, n_draws=100)
            start = r["rl_start"]
            row[f] = r["rl_history"]["nll_lot"].iloc[-1]
        out[int(year)] = row
    return pd.DataFrame.from_dict(out, orient="index")


def default_training(prep, seed=0, steps=CONFIG["budget_steps"]):
    """double_training for the default network: no agent, value is limit."""
    with settings(steps):
        result = T.train_from_prepared(prep, seed=seed)
    return result, PW.network_features(with_lot_ids(result))


def held_out_table(prep, network="alternate", seeds=CONFIG["seeds"],
                   steps=CONFIG["budget_steps"], **agent):
    """
    (the fits on every earlier auction, one per seed; player_war_table over
    all auctions, the network features averaged over the seeds).

    The war model has to learn from what the network says about auctions it
    did not train on, so every earlier auction is held out once and refitted.
    """
    def fit(p, seed, n_draws):
        if network == "default":
            return default_training(p, seed, steps)
        return double_training(p, seed, steps, n_draws, **agent)

    if network not in ("alternate", "default"):
        raise ValueError(f"network must be 'alternate' or 'default', not {network!r}")
    years, results, runs = sorted(prep[0]["auction_year"].unique()), [], []
    for seed in seeds:
        result, features = fit(prep, seed, 4000)
        results.append(result)
        runs.append(pd.concat([features, *(fit(hold_out(prep, y), seed, 200)[1] for y in years)],
                              ignore_index=True))
    frame = pd.concat([prep[0], prep[1]], ignore_index=True)
    frame.attrs = dict(prep[0].attrs)
    priors = WAR_PRIORS if network == "alternate" else {}
    return results, PW.player_war_table(frame, network=PW.mean_features(runs), **priors)


def forecast_prices(table, year):
    """The whole forecast of every sold lot of `year`, war models fitted on
    the auctions before it."""
    past = table[table["auction_year"] < year]
    lots = table[(table["auction_year"] == year) & (table["sold"] > 0)]
    return PW.network_first_forecast(PW.fit_network_first_model(past), lots,
                                     chance=PW.fit_player_war_model(past))


def add_mock_prices(forecast, mocks=None, weight=DEFAULT_WEIGHT):
    """`forecast` (with playerName) plus mock_price and final_price. mocks: a
    table or csv path for load_mock_prices; None leaves price_median as it is."""
    out = attach_mock_prices(forecast, None if mocks is None else load_mock_prices(mocks))
    out["final_price"] = move_prices(out["price_median"], out["mock_price"], weight, out["base"])
    return out


def price_auction(prep, year, mocks=None, weight=DEFAULT_WEIGHT, network="alternate",
                  seeds=CONFIG["seeds"], steps=CONFIG["budget_steps"], **agent):
    """One row per sold lot of `year`: network_price (after the limits),
    price_median (after the war model), final_price (after the mock prices)
    and the other columns of player_war.network_first_forecast. weight: learn
    it from earlier forecasts with mock_prices.fit_weight."""
    _, table = held_out_table(prep, network, seeds, steps, **agent)
    names = prep[1].drop_duplicates("auction_order")[["auction_order", "playerName"]]
    forecast = forecast_prices(table, year).drop(columns=["playerName"], errors="ignore")
    return add_mock_prices(forecast.merge(names, on="auction_order", how="left",
                                          validate="1:1"), mocks, weight)
