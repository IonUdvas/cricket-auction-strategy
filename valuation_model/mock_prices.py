"""
Mock-auction prices as an OPTIONAL input.

A few days before the real auction, former players act as the ten teams and
bid on the real list. Their price for a player carries what the statistics
cannot: his name, captaincy, form this month, the talk about him.

The rule is one number, the weight w:

    log(new price) = log(our price) + w * log(mock price / our price)

w = 0 ignores the mocks, w = 1 copies them, and w = 0.5 is halfway between
the two. A player no mock priced keeps our price exactly, and so does every
player of an auction with no mocks, so the model never needs this input.

The same step, w * log(mock / ours), can be added to all ten teams' values
(shift_values): the mock says how much the room wants him, not which team
wants him most, so the order of the teams does not change.

w is learned from earlier auctions only (fit_weight).
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

DEFAULT_WEIGHT = 0.5
KEY = ["auction_year", "player_key"]


def player_key(name):
    """'Jake Fraser-McGurk ' and 'jake fraser mcgurk' are the same player."""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z]+", " ", text).strip()


def load_mock_prices(source):
    """
    One row per auction and player from a table (or csv path) with one row
    per player and mock: mock_price is the geometric mean of his mock prices
    in lakh, n_mocks how many there were. Players a mock left unsold have no
    price and are dropped.
    """
    rows = source if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    rows = rows.dropna(subset=["mock_price_lakh"])
    if (rows["mock_price_lakh"] <= 0).any():
        raise ValueError("mock prices must be above zero")
    rows = rows.assign(player_key=rows["player"].map(player_key),
                       log_price=np.log(rows["mock_price_lakh"].astype(float)))
    if rows.duplicated([*KEY, "run_by"]).any():
        raise ValueError("a mock lists the same player twice")
    out = rows.groupby(KEY)["log_price"].agg(["mean", "size"]).reset_index()
    return pd.DataFrame({"auction_year": out["auction_year"].astype(int),
                         "player_key": out["player_key"],
                         "mock_price": np.exp(out["mean"]),
                         "n_mocks": out["size"]})


def attach_mock_prices(lots, mocks=None, name="playerName"):
    """`lots` with a mock_price column, nan where no mock priced the player."""
    if mocks is None:
        return lots.assign(mock_price=np.nan)
    keys = pd.DataFrame({"auction_year": lots["auction_year"].astype(int).to_numpy(),
                         "player_key": lots[name].map(player_key).to_numpy()})
    found = keys.merge(mocks, on=KEY, how="left", validate="m:1")
    return lots.assign(mock_price=found["mock_price"].to_numpy())


def log_step(price, mock_price, weight):
    """w * log(mock / ours), and 0 where there is no mock price."""
    price, mock = np.asarray(price, float), np.asarray(mock_price, float)
    step = np.zeros(len(price))
    has = np.isfinite(mock)
    step[has] = weight * np.log(mock[has] / price[has])
    return step


def move_prices(price, mock_price, weight=DEFAULT_WEIGHT, base=None):
    """The new prices, never below base when it is given."""
    new = np.asarray(price, float) * np.exp(log_step(price, mock_price, weight))
    return new if base is None else np.maximum(new, np.asarray(base, float))


def shift_values(predictions, steps, lot=("auction_year", "auction_order")):
    """
    Add each lot's log step to every team's value for him. `steps` has the
    lot columns and `step`; a lot that is not in it is left alone.
    """
    lot = list(lot)
    step = predictions[lot].merge(steps[[*lot, "step"]], on=lot, how="left",
                                  validate="m:1")["step"].fillna(0.0).to_numpy()
    return predictions.assign(
        predicted_mu_effective=predictions["predicted_mu_effective"] + step)


def fit_weight(price, mock_price, real_price, default=DEFAULT_WEIGHT):
    """
    The w in [0, 1] with the smallest total |log(new price / real price)|
    on past sales that had a mock price. With none, `default`.
    """
    ours, mock, real = (np.asarray(v, float) for v in (price, mock_price, real_price))
    has = np.isfinite(mock) & np.isfinite(real)
    gap, needed = np.log(mock[has] / ours[has]), np.log(real[has] / ours[has])
    use = np.abs(gap) > 1e-9
    if not use.any():
        return default
    # Least absolute error on one slope: the median of needed / gap,
    # weighted by |gap|.
    ratio, size = needed[use] / gap[use], np.abs(gap[use])
    order = np.argsort(ratio)
    half = np.searchsorted(np.cumsum(size[order]), size.sum() / 2)
    return float(np.clip(ratio[order][half], 0.0, 1.0))
