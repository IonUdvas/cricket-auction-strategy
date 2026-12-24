"""
Labels for teams that could bid on a lot but never did
(data.silent_teams).

The replay gives such a team (0.01, base price): it valued the player
below base. On a lot sold above base that is not what its silence shows.
Two teams bid at a time, and a third joins when one of them stops: in the
2018-2026 bid trails, 402 teams entered a lot third or later, at a median
3.4 times base and 81% of them at 2 times base or more. A team that never
entered only shows that it would not go past the price the player sold
for. Reading it as "below base" on every star pulled the network's values
down and its spread up to the ceiling.

"sale_price", for a silent team on a lot sold above base:
    its maximum bid reached the sale price   -> (0.01, sale price)
    it did not                               -> the row is left out
        (observation_type "unknown", which the dataset drops): it could
        not have answered the price whatever it thought of the player.
"base_price": the replay's label, unchanged.

Unsold lots and lots sold at base keep (0.01, base price): there the team
passed on the player at that price. Teams that could not bid at all are
data.ineligible_never_bidders' business and are left alone. The maximum bid
is AuctionReplayEngine.max_bid's, from the pre-lot state in the frame.

For training frames only. Held-out frames keep their rows, so the simulated
auction keeps every real bidder.
"""

import numpy as np
import pandas as pd

MODES = ("sale_price", "base_price")
_TOL = 1e-4


def _flag(values):
    return values.astype(str).str.strip().str.lower().isin(("true", "1", "1.0", "yes"))


def could_bid(frame):
    """Whether each row's team could have opened the bidding: the replay's
    could_bid column, or, on frames without one, not a never-bidder whose
    upper bound was raised above base."""
    if "could_bid" in frame.columns:
        return _flag(frame["could_bid"]).to_numpy()
    raised = frame["upper"].to_numpy(float) > frame["basePrice"].to_numpy(float) * (1 + _TOL)
    never = (frame["observation_type"] == "left").to_numpy() & ~_flag(frame["winner"]).to_numpy()
    return ~(never & raised)


def max_bids(frame, min_squad_size=18):
    """Purse less the edition's lowest base for every other unfilled minimum slot."""
    base = pd.to_numeric(frame["basePrice"], errors="coerce")
    year = frame["auction_year"] if "auction_year" in frame else pd.Series(0, index=frame.index)
    reserve = base.where(base > 0).groupby(year).transform("min").fillna(0.0).to_numpy(float)
    purse = pd.to_numeric(frame["remaining_purse"], errors="coerce").to_numpy(float)
    if not min_squad_size:
        return purse
    bought = pd.to_numeric(frame["players_bought"], errors="coerce").fillna(0).to_numpy(float)
    return purse - np.maximum(float(min_squad_size) - bought - 1.0, 0.0) * reserve


def relabel_silent_teams(frame, mode="sale_price", min_squad_size=18):
    """
    `frame` (rupee labels, before price normalisation) with silent teams
    relabelled as in the module docstring, attrs kept, and could_bid added
    from the replay's own labels if it was not there. Row order and count
    do not change.
    """
    if mode not in MODES:
        raise ValueError(f"data.silent_teams must be one of {MODES}, got {mode!r}")
    if mode == "base_price":
        return frame
    able = could_bid(frame)
    price = pd.to_numeric(frame["auctionPrice"], errors="coerce").to_numpy(float)
    base = pd.to_numeric(frame["basePrice"], errors="coerce").to_numpy(float)
    silent = ((frame["observation_type"] == "left").to_numpy() & able
              & ~_flag(frame["winner"]).to_numpy() & (price > base * (1 + _TOL)))
    reached = max_bids(frame, min_squad_size) >= price - 1e-6

    out = frame.copy()
    out.attrs = dict(frame.attrs)
    out["could_bid"] = able
    out["upper"] = np.where(silent & reached, price, frame["upper"].to_numpy(float))
    out["observation_type"] = np.where(silent & ~reached, "unknown",
                                       frame["observation_type"].astype(object))
    return out
