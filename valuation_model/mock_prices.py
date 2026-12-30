"""
Mock-auction prices, an OPTIONAL input of the forecast.

A few days before the real auction, former players act as the ten teams and bid on the real list.
Their price for a player carries what the statistics cannot: his name, captaincy, form this month,
the talk about him. The forecast uses them by Bayes' rule on its simulated auctions
(war_forecast.believe); a player no mock priced keeps the model's own forecast.
"""

import re
import unicodedata

import numpy as np
import pandas as pd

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


def attach_mock_prices(lots, mocks, name="playerName"):
    """`lots` with a mock_price column, nan where no mock priced the player. mocks: load_mock_prices."""
    keys = pd.DataFrame({"auction_year": lots["auction_year"].astype(int).to_numpy(),
                         "player_key": lots[name].map(player_key).to_numpy()})
    found = keys.merge(mocks, on=KEY, how="left", validate="m:1")
    return lots.assign(mock_price=found["mock_price"].to_numpy())
