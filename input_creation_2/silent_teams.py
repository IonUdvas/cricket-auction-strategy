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

"sale_price" (default): a silent team on a lot sold above base gets
    (0.01, sale price + one bid step). To enter it had to bid one step more
    than the last bid, which is also where an outbid team's interval ends,
    so the limit is read from the lot's outbid teams (the sale price itself
    when it has none).
"base_price": the replay's label, unchanged.

A silent team whose money ran out below the sale price is bounded by the
sale price too: it could open, never did, and that is the most its silence
can show. Unsold lots and lots sold at base keep (0.01, base price): there
the team passed on the player at that price. Teams that placed a bid keep
their own interval, and teams that could not bid at all are
data.ineligible_never_bidders' business.

Applied to training and held-out frames alike, so the held-out likelihood
scores the same labels the model is fitted on. The simulated auction reads
could_bid, never the bound (lookahead_backtest.eligible_rows).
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


def relabel_silent_teams(frame, mode="sale_price"):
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

    # The highest upper bound among the lot's outbid teams: price + one step.
    outbid = frame["upper"].where(frame["observation_type"] == "interval")
    keys = [c for c in ("auction_year", "playerId") if c in frame]
    top = outbid.groupby([frame[c] for c in keys]).transform("max").to_numpy(float)
    limit = np.fmax(price, top)

    out = frame.copy()
    out.attrs = dict(frame.attrs)
    out["could_bid"] = able
    out["upper"] = np.where(silent, limit, frame["upper"].to_numpy(float))
    return out
