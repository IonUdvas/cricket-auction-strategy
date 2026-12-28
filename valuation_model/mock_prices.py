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

That rule averages two prices. The other way to use a mock is as NEWS, before
the auction is simulated (MockNews). A team's log value for a player is

    network value + u + own taste,      u ~ N(0, tau^2)

where u is what every team sees and the model's inputs do not. A mock price
says something about u and nothing about which team wants him most:

    log mock price = log price(u) + error,   error ~ N(0, miss^2)

price(u) is the model's own simulated price when every value moves by u. Bayes'
rule on a grid of u gives the shift and spread that replace 0 and tau. Where
the price moves one for one with u they are the textbook ones, with trust
rho = tau^2 / (tau^2 + miss^2):

    shift = rho * (log mock - log price(0)),   spread = tau * sqrt(1 - rho)

At base price and where purses bind the price moves less than u; the grid
handles both, the short formula does not. miss is the typical size (root mean
square) of log(mock / real price) in EARLIER auctions (learn_trust). In the
first auction with mocks the trust is one half.

Mocks overshoot on average, but on players who end cheap and hardly on the
expensive ones, so the usual overshoot is not subtracted unless asked for
(overshoot=True): it counts as part of the miss.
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


def learn_trust(lots, years, overshoot=False):
    """
    {year: (overshoot, miss)} for forecasting each of `years`, from the sold
    lots of the auctions before it: auction_year, mock_price (nan without
    one) and price, the real one. overshoot is 0 unless asked for; then it is
    the mean of log(mock / real) and miss the spread around it. miss is None
    when at most one earlier sale had a mock price: MockNews then trusts the
    mocks by one half.
    """
    has = lots[lots["mock_price"].notna() & lots["price"].notna()]
    gap = np.log(has["mock_price"].astype(float) / has["price"].astype(float))
    out = {}
    for year in years:
        past = gap[has["auction_year"] < year]
        usual = float(past.mean()) if overshoot and len(past) > 1 else 0.0
        out[int(year)] = (usual, float(np.sqrt(((past - usual) ** 2).mean()))
                          if len(past) > 1 else None)
    return out


class MockNews:
    """
    Moves the shared part of every team's value to what a mock price says.

    lots: auction_year, auction_order and mock_price of the lots with a mock.
    trust: learn_trust's {year: (overshoot, miss)}.

    Calling it on a prediction frame, with the curves from value to limit of
    its rows, returns the frame with predicted_mu and predicted_mu_effective
    moved by the shift and predicted_tau replaced by the spread. Everything
    after it reads the frame as before. A lot without a mock is untouched.
    Two columns keep what was done: mock_shift and tau_before_mock.
    """

    POINTS = 101        # of the grid of u, from -5 to 5 tau

    def __init__(self, lots, trust):
        has = lots[lots["mock_price"].notna()]
        self.mock = {(int(y), int(o)): float(m) for y, o, m in
                     has[["auction_year", "auction_order", "mock_price"]].to_numpy()}
        self.trust = {int(y): t for y, t in trust.items()}

    @staticmethod
    def posterior(price, tau, mock, overshoot, miss):
        """
        (shift, spread) of u. price: log simulated price at every grid point;
        mock: log mock price; both over the same base price.
        """
        z = np.linspace(-5, 5, MockNews.POINTS)
        miss = tau if miss is None else miss
        log_p = -0.5 * z ** 2 - 0.5 * ((mock - overshoot - price) / miss) ** 2
        p = np.exp(log_p - log_p.max())
        p /= p.sum()
        shift = tau * (p @ z)
        return float(shift), float(np.sqrt(p @ (tau * z - shift) ** 2))

    def __call__(self, frame, bids, values, n_draws=2000):
        from valuation_model.ceilings import LotAuction
        from valuation_model.lookahead_backtest import eligible_rows

        lot = list(zip(frame["auction_year"].astype(int), frame["auction_order"].astype(int)))
        rows = {}
        for i, key in enumerate(lot):
            if key in self.mock:
                rows.setdefault(key, []).append(i)
        able = eligible_rows(frame) & np.isfinite(bids[:, 0])
        mu, inner, tau = (frame[c].to_numpy(float).copy() for c in
                          ("predicted_mu_effective", "predicted_mu", "predicted_tau"))
        before, moved = tau.copy(), np.zeros(len(frame))
        plain = frame.reset_index(drop=True).assign(predicted_tau=0.0)
        for key, ix in rows.items():
            ix = np.array(ix)
            can, t = ix[able[ix]], float(tau[ix].mean())
            if not len(can) or t <= 0:
                continue
            auction = LotAuction(plain.iloc[can], bids, values, n_draws)
            price = np.array([auction.price(t * z) for z in np.linspace(-5, 5, self.POINTS)])
            shift, spread = self.posterior(price, t, np.log(self.mock[key] / auction.base),
                                           *self.trust.get(key[0], (0.0, None)))
            mu[ix] += shift
            inner[ix] += shift
            moved[ix] = shift
            tau[ix] = spread
        out = frame.assign(predicted_mu_effective=mu, predicted_mu=inner, predicted_tau=tau,
                           mock_shift=moved, tau_before_mock=before)
        out.attrs = dict(frame.attrs)
        return out
