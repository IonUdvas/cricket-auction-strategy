"""
What the silence of a team says that could bid for a player and never did.

The replay reads it as "worth less than the base price". For a player sold above his base price
that is not what it shows. Two teams bid at a time, and a third joins when one of them stops: in
2018 to 2026 402 teams joined that way, at a median of 3.4 times the base price. A team that never
joined only shows that it would not go past the price he was sold for. Its upper end becomes

    the sale price plus one bid step,

the bid it would have had to make, which is also where the interval of a team that was outbid at
the end stops. Players sold at their base price and unsold players keep the base price as the end.
"""

import numpy as np

TOLERANCE = 1e-4


def relabel_silent_teams(frame):
    """`frame` with the upper end of the silent teams moved. Rows, their order and attrs stay."""
    price, base = frame["auctionPrice"].to_numpy(float), frame["basePrice"].to_numpy(float)
    silent = ((frame["observation_type"] == "left") & frame["could_bid"].astype(bool)).to_numpy() & (price > base * (1 + TOLERANCE))
    # The highest end among the teams that were outbid: the price plus one step.
    outbid = frame["upper"].where(frame["observation_type"] == "interval")
    top = outbid.groupby([frame["auction_year"], frame["playerId"]]).transform("max").to_numpy(float)
    out = frame.copy()
    out.attrs = dict(frame.attrs)
    out["upper"] = np.where(silent, np.fmax(price, top), frame["upper"].to_numpy(float))
    return out
