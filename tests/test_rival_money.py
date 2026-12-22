"""
Tests for the rival-money features (input_creation_2/rival_money.py).

Run:  python -m pytest tests/test_rival_money.py
"""

import math

import numpy as np
import pandas as pd
import pytest

from input_creation_2.rival_money import (
    RIVAL_MONEY_COLUMNS,
    add_rival_money_features,
    rival_money_features,
)

TAGS = ("opener", "finisher")


def _lot(order=1, base=20.0, overseas=False, teams=None):
    """One lot, one row per team: (purse, bought, slots, overseas bought, opener needed, finisher needed)."""
    teams = teams or {
        "A": (1000.0, 10, 5, 2, 1, 0),   # needs an opener, rich
        "B": (500.0, 10, 5, 2, 1, 0),    # needs an opener
        "C": (2000.0, 10, 5, 2, 0, 0),   # rich, needs nothing he offers
        "D": (900.0, 10, 0, 2, 1, 0),    # needs one, no slot left
    }
    rows = []
    for team, (purse, bought, slots, ob, op, fi) in teams.items():
        rows.append({"auction_year": 2024, "auction_order": order, "team": team,
                     "basePrice": base, "isPlayerOverseas": overseas,
                     "remaining_purse": purse, "players_bought": bought,
                     "remaining_slots": slots, "overseas_bought": ob,
                     "role12_opener": 1.0, "role12_finisher": 0.0,
                     "opener_needed": op, "finisher_needed": fi})
    return pd.DataFrame(rows)


def test_counts_and_money_leave_out_the_team_itself():
    f = rival_money_features(_lot(), min_squad_size=18)
    reserve = 20.0
    mb = lambda purse, bought: purse - max(0, 18 - bought - 1) * reserve
    a, b, c, d = (f.iloc[i] for i in range(4))
    # Needy and able to bid: A and B (C needs nothing he offers, D has no slot).
    assert a["rival_needy"] == 1 and b["rival_needy"] == 1
    assert c["rival_needy"] == 2 and d["rival_needy"] == 2
    assert a["rival_log_rich1"] == pytest.approx(math.log(mb(500.0, 10) / 20.0))
    assert a["rival_log_rich2"] == 0.0                       # one needy rival only
    assert c["rival_log_rich1"] == pytest.approx(math.log(mb(1000.0, 10) / 20.0))
    assert c["rival_log_rich2"] == pytest.approx(math.log(mb(500.0, 10) / 20.0))
    assert c["own_log_max_bid"] == pytest.approx(math.log(mb(2000.0, 10) / 20.0))


def test_overseas_room_and_the_reserve_decide_who_can_bid():
    teams = {"A": (1000.0, 10, 5, 8, 1, 0),    # overseas cap reached
             "B": (150.0, 10, 5, 2, 1, 0),     # 150 - 7 x 20 = 10 < base 20
             "C": (1000.0, 10, 5, 2, 1, 0)}
    f = rival_money_features(_lot(overseas=True, teams=teams), min_squad_size=18)
    assert list(f["rival_needy"]) == [1, 1, 0]              # only C counts
    # Without the overseas flag A counts too; with no squad rule B does.
    g = rival_money_features(_lot(overseas=False, teams=teams), min_squad_size=None)
    assert list(g["rival_needy"]) == [2, 2, 2]


def test_lots_are_kept_apart_and_attrs_extended():
    frame = pd.concat([_lot(order=1), _lot(order=2, base=40.0)], ignore_index=True)
    frame.attrs = {"team_state_columns": ["remaining_purse", "players_bought"]}
    out = add_rival_money_features(frame)
    assert out.attrs["team_state_columns"] == ["remaining_purse", "players_bought",
                                               *RIVAL_MONEY_COLUMNS]
    first, second = out.iloc[:4], out.iloc[4:]
    np.testing.assert_allclose(second["rival_needy"], first["rival_needy"])
    np.testing.assert_allclose(second["rival_log_rich1"],
                               np.maximum(first["rival_log_rich1"] - math.log(2.0), 0.0))
    assert frame.attrs["team_state_columns"] == ["remaining_purse", "players_bought"]
    assert "rival_needy" not in frame


def test_needs_the_role_tags():
    with pytest.raises(KeyError):
        rival_money_features(_lot().drop(columns=["role12_opener", "role12_finisher"]))


def test_training_switch_adds_the_columns_to_the_team_state_block():
    import copy
    import src.training as T
    from input_creation_2.auction_dataset_utils import build_encoders
    from test_joint_rl import _toy_frame

    tr = _toy_frame(n_lots=16, years=(2021, 2022), seed=1)
    va = _toy_frame(n_lots=10, years=(2023,), seed=2)
    for f, src in ((tr, _toy_frame()), (va, _toy_frame())):
        f.attrs = dict(src.attrs)
    enc = build_encoders(pd.concat([tr, va], ignore_index=True))
    original = copy.deepcopy(T.config)
    dims = {}
    try:
        for on in (False, True):
            cfg = copy.deepcopy(original)
            cfg["data"] = {**cfg.get("data", {}), "price_normalisation": "none",
                           "rival_money_features": on, "min_squad_size": 18}
            cfg["model"] = {**cfg.get("model", {}), "shared_effect": False,
                            "intrinsic_hidden_dims": [4], "auction_hidden_dims": [4]}
            cfg["training"] = {**cfg.get("training", {}), "epochs": 1, "budget_steps": None,
                               "batch_size": 32, "early_stopping_patience": None,
                               "restore_best_weights": False}
            T.config.clear(); T.config.update(cfg)
            res = T.train_from_prepared((tr, va, enc, ["r0"]), seed=0)
            cols = res["train_dataset"].training_df.attrs["team_state_columns"]
            dims[on] = len(cols)
            assert set(RIVAL_MONEY_COLUMNS) <= set(cols) if on else not set(RIVAL_MONEY_COLUMNS) & set(cols)
            assert np.isfinite(res["val_predictions"]["predicted_mu_effective"]).all()
    finally:
        T.config.clear(); T.config.update(original)
    assert dims[True] == dims[False] + len(RIVAL_MONEY_COLUMNS)
    # The prepared frames themselves are untouched (a cache serves both arms).
    assert "rival_needy" not in tr and "rival_needy" not in tr.attrs["team_state_columns"]
