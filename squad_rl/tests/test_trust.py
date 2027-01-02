"""The correction of Impact: learned numbers come back from made-up seasons, and a player who may not play counts for less."""

import numpy as np
import pandas as pd
import pytest

from squad_rl.trust import correct, learn


def seasons(n=4000, seed=0):
    g = np.random.default_rng(seed)
    x = pd.DataFrame({"bat_rate": g.normal(0, 0.1, n), "bowl_rate": g.normal(0, 0.1, n), "market": g.normal(-5, 1, n), "kept": (g.random(n) < 0.3).astype(float),
                      "listed": g.integers(0, 4, n), "bat_balls": 15.0, "bowl_balls": 10.0, "signed": True})
    x.loc[x["kept"] == 1, "market"] = np.nan
    m = (x["market"] + 5).fillna(0)
    for role in ("bat", "bowl"):
        x[f"{role}_later_balls"] = 200.0
        x[f"{role}_later"] = 0.5 * x[f"{role}_rate"] + 0.03 * m + g.normal(0, 0.1, n)
    x["share"] = np.clip(0.4 + 0.1 * m + 0.2 * x["kept"] + g.normal(0, 0.05, n), 0, 1)
    return x


def test_it_finds_how_far_to_trust_impact():
    numbers = learn(seasons())
    for role in ("bat", "bowl"):
        assert numbers[role][1] == pytest.approx(0.5, abs=0.06)
        assert numbers[role][2] == pytest.approx(0.03, abs=0.006)
    assert numbers["share"] == pytest.approx([0.4, 0.1, 0.2], abs=0.02)


def test_without_data_impact_is_believed():
    numbers = learn(seasons().iloc[:3].assign(bat_later_balls=30.0, bowl_later_balls=30.0))
    assert numbers["bat"][1] == pytest.approx(1.0, abs=0.35)


def test_who_may_not_play_counts_for_less():
    x = seasons(200)
    x = pd.concat([x, x.iloc[[0, 0]].assign(bat_rate=0.3, kept=0.0, market=[-3.0, -7.0])], ignore_index=True)
    flat = {"middle": -5.0, "bat": np.array([0, 1, 0, 0.0]), "bowl": np.array([0, 1, 0, 0.0]), "share": np.array([0.5, 0.2, 0.0])}
    new = correct(x, flat).iloc[-2:]
    assert new["playing_share"].tolist() == pytest.approx([0.9, 0.1])
    assert new["bat_rate"].iloc[0] > new["bat_rate"].iloc[1] + 0.2


def test_the_average_ball_is_worth_nothing():
    x = seasons(200)
    new = correct(x, learn(x))
    assert (new["bat_rate"] * new["playing_share"] * new["bat_balls"]).sum() == pytest.approx(0, abs=1e-9)
