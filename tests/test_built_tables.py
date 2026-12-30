"""The tables that are worked out from the raw data: bid steps, and how players do at each ground."""

import numpy as np
import pandas as pd

from pipelines import build_home_fit as home
from pipelines.build_bid_steps import bands, steps


def bids(*ladders):
    return pd.DataFrame([{"playerId": p, "BidNumber": n, "BidAmount": f"{x / 100} Cr" if x >= 100 else f"{x} Lakh"}
                         for p, ladder in enumerate(ladders) for n, x in enumerate(ladder)])


def test_a_step_belongs_to_the_bid_that_stands():
    s = steps(bids([90, 95, 100, 110, 110]))                # the last one is no step
    assert s.to_numpy().tolist() == [[90, 5], [95, 5], [100, 10]]


def test_a_band_needs_enough_bids():
    usual = [50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 110, 120, 130, 140, 150, 160]
    jump = [60, 85]                                          # one jump bid does not make a band
    assert bands(steps(bids(usual, usual, usual, jump))) == [[0.0, 5.0], [100.0, 10.0]]


def test_impact_is_measured_against_everybody_at_the_ground():
    b = pd.DataFrame({"row": ["flat", "slow"] * 4000, "venue": ["flat", "slow"] * 4000, "bat_imp": [0.5, -0.5] * 4000})
    left = home.against_level(b, np.ones(len(b)), "bat_imp")
    assert np.abs(left).max() < 0.05                        # a flat pitch lifts nobody


def test_every_ground_has_one_name():
    import os
    import yaml
    import data_sources as ds
    with open(os.path.join(ds.REPO_ROOT, "configs", "ground_names.yaml")) as f:
        names = yaml.safe_load(f)
    assert not set(names.values()) & set(names)             # no name leads on to another one
