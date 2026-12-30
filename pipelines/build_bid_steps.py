"""
The bid steps of every auction, measured on its bids: bid_increments_2027.csv.

    python -m pipelines.build_bid_steps

A step is the gap between one bid for a player and the next. The bid that stands decides the step,
so the commonest step is taken at every standing bid, and neighbours with the same step make one
band. A band with fewer than MIN_STEPS bids behind it (a jump bid, a slip in the record) goes to
the band below it. input_creation_2/bid_increments.py reads the table.
"""

import os

import numpy as np
import pandas as pd

import data_sources as ds
from input_creation_2.money import parse_money
from input_creation_2.seasons import AUCTION_DATES

MIN_STEPS = 5


def steps(bids):
    """standing, step: one row per bid that follows another, in lakh."""
    b = pd.DataFrame({"playerId": bids["playerId"], "n": bids["BidNumber"], "bid": bids["BidAmount"].map(parse_money).round(2)}).dropna(subset=["bid"])
    b = b.sort_values(["playerId", "n"], kind="stable")
    b["standing"] = b.groupby("playerId")["bid"].shift()
    b["step"] = (b["bid"] - b["standing"]).round(2)
    return b.loc[b["step"] > 0, ["standing", "step"]]


def bands(s):
    """[start, step] of every band, the first one from 0."""
    level = s.groupby("standing")["step"].agg(lambda x: x.value_counts().idxmax()).sort_index()
    out = [[at, step] for at, step in level.items()]
    out[0][0] = 0.0
    while True:
        out = [b for i, b in enumerate(out) if i == 0 or b[1] != out[i - 1][1]]
        ends = [b[0] for b in out[1:]] + [np.inf]
        weak = [i for i, (b, end) in enumerate(zip(out, ends)) if s["standing"].between(b[0], end, inclusive="left").sum() < MIN_STEPS]
        if not weak or len(out) == 1:
            return out
        if weak[0] == 0:
            out[1][0] = out[0][0]
        out.pop(weak[0])


def build(template):
    """template: the path of the bids with {year} in it."""
    rows = []
    for year in AUCTION_DATES:
        b = bands(steps(pd.read_csv(template.format(year=year))))
        rows += [[year, start, end, step] for (start, step), end in zip(b, [x[0] for x in b[1:]] + [np.nan])]
    return pd.DataFrame(rows, columns=["season", "from_lakh", "to_lakh", "increment_lakh"])


def main():
    out = build(ds.auction_template("bids"))
    path = os.path.join(ds.output_dir(), ds.FILES["bid_increments"])
    out.to_csv(path, index=False)
    print(f"bid steps of {out['season'].nunique()} auctions written to {path}")


if __name__ == "__main__":
    main()
