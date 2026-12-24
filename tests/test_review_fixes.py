"""
Regression tests for the December 2026 code review (docs/KNOWN_ISSUES.md).

Each test names its finding and fails on the code before the fix. They
use small hand-made auctions and frames, so they need no dataset. Run:

    python -m pytest tests/test_review_fixes.py
    python -m tests.test_review_fixes
"""

import math
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

import input_creation_2.auction_order as AO
import input_creation_2.auction_replay_engine as eng
from input_creation_2 import bid_increments as BI
from input_creation_2.money import parse_money
from input_creation_2.player_features import demographics as demog


# ---------------------------------------------------------------------
# Helpers: a toy auction run through the real engine
# ---------------------------------------------------------------------

def _players(rows):
    base = {"country": "X", "countryId": 1, "cappedStatus": "Uncapped",
            "role": "BATTER", "isPlayerOverseas": False}
    return pd.DataFrame([{**base, **r} for r in rows])


def _bids(rows, players):
    b = pd.DataFrame(rows, columns=["playerId", "Team", "BidAmount", "BidNumber"])
    return b.merge(players.drop(columns="playerName"), on="playerId")


def _replay(players, bids, purse=1000, **kw):
    engine = eng.AuctionReplayEngine(bids, players, auction_max_purse=purse,
                                     **kw)
    out = engine.replay()
    return engine, out["training"]


def _row(training, player_id, team):
    t = training
    hit = t[(t["playerId"] == player_id) & (t["team"] == team)]
    assert len(hit) == 1, f"expected one row for {player_id}/{team}, got {len(hit)}"
    return hit.iloc[0]


def _toy_auction():
    """
    Lot 1: MI 20 | CSK 25 | MI 30, sold to CSK at 35 (ladder ends below
           the price). RCB never bids.
    Lot 2: MI 50 | RCB 60, sold to RCB at 60.
    """
    players = _players([
        {"playerId": 1, "playerName": "a", "basePrice": "20 Lakh",
         "auctionPrice": "35 Lakh", "auctionStatus": "SOLD", "playsForTeam": "CSK"},
        {"playerId": 2, "playerName": "b", "basePrice": "50 Lakh",
         "auctionPrice": "60 Lakh", "auctionStatus": "SOLD", "playsForTeam": "RCB"},
    ])
    bids = _bids([
        (1, "MI", "20 Lakh", 1), (1, "CSK", "25 Lakh", 2), (1, "MI", "30 Lakh", 3),
        (2, "MI", "50 Lakh", 1), (2, "RCB", "60 Lakh", 2),
    ], players)
    return players, bids


def _fake_engine(teams, state, bid_df, **kw):
    """An engine object with only what _build_bid_summary needs."""
    e = object.__new__(eng.AuctionReplayEngine)
    e.teams = list(teams)
    e.team_state = state
    e.bid_df = bid_df
    e.overseas_limit = 8
    e.squad_size = 25
    e.archetype_tags = None
    e.diagnostics = defaultdict(list)
    e.bid_increment = kw.get("bid_increment")
    e.ineligible_never_bidders = kw.get("ineligible_never_bidders", "drop")
    return e


def _state(**over):
    s = {"remaining_purse": 1000.0, "remaining_slots": 10, "overseas_bought": 0,
         "players_bought": 0, "batters_bought": 0, "bowlers_bought": 0,
         "allrounders_bought": 0, "wicketkeepers_bought": 0}
    s.update(over)
    return s


INCREMENTS = pd.DataFrame({
    "season": [2025] * 4,
    "from_lakh": [0, 100, 200, 500],
    "to_lakh": [100, 200, 500, np.nan],
    "increment_lakh": [5, 10, 20, 25],
})


# ---------------------------------------------------------------------
# L2: money
# ---------------------------------------------------------------------

def test_L2_money_is_rounded_to_two_decimals():
    assert 9.2 * 100 != 920.0                  # the float noise exists
    assert parse_money("9.20 Cr") == 920.0
    assert parse_money("20.75 Cr") == 2075.0
    assert parse_money("30 L") == 30.0
    assert parse_money(919.9999999999999) == 920.0
    assert parse_money("--") is None


# ---------------------------------------------------------------------
# M2: next_bid from the team's last bid only
# ---------------------------------------------------------------------

def test_M2_outbid_row_survives_a_ladder_that_ends_below_the_price():
    players, bids = _toy_auction()
    engine, t = _replay(players, bids)
    mi = _row(t, 1, "MI")
    # Before the fix next_bid stayed 25 (from MI's first bid), the
    # interval [30, 25) was empty and the row was dropped.
    assert mi["observation_type"] == "interval"
    assert (mi["lower"], mi["upper"]) == (30.0, 35.0)
    assert len(engine.diagnostics["dropped_bad_interval"]) == 0


def test_M2_next_bid_ignores_earlier_bids():
    e = _fake_engine(["MI", "CSK"], {}, None)
    ladder = pd.DataFrame({"Team": ["MI", "CSK", "MI"],
                           "BidAmount": [20.0, 25.0, 30.0]})
    h = e._extract_team_bid_history(ladder, 20.0)
    assert math.isnan(h["MI"]["next_bid"])
    assert math.isnan(h["CSK"]["next_bid"]) is False and h["CSK"]["next_bid"] == 30.0


def test_M2_tie_in_still_resolves_to_the_strictly_higher_bid():
    e = _fake_engine(["DC", "LSG"], {}, None)
    ladder = pd.DataFrame({"Team": ["DC", "LSG", "LSG"],
                           "BidAmount": [2075.0, 2075.0, 2700.0]})
    assert e._extract_team_bid_history(ladder, 200.0)["DC"]["next_bid"] == 2700.0


# ---------------------------------------------------------------------
# M10: outbid bound plus one increment
# ---------------------------------------------------------------------

def test_M10_increment_table_lookup_and_edges():
    t = BI.validate_increment_table(INCREMENTS)
    assert BI.increment_for(t, 2025, 30) == 5
    assert BI.increment_for(t, 2025, 100) == 10       # band start is inclusive
    assert BI.increment_for(t, 2025, 499.99) == 20
    assert BI.increment_for(t, 2025, 2700) == 25
    assert math.isnan(BI.increment_for(t, 2019, 30))
    assert BI.increment_fn(t, 2019) is None


def test_M10_table_validation_rejects_gaps_and_overlaps():
    gap = INCREMENTS.copy()
    gap.loc[1, "from_lakh"] = 120
    with pytest.raises(ValueError, match="gap"):
        BI.validate_increment_table(gap)
    overlap = INCREMENTS.copy()
    overlap.loc[1, "from_lakh"] = 90
    with pytest.raises(ValueError, match="overlap"):
        BI.validate_increment_table(overlap)
    with pytest.raises(ValueError, match="missing"):
        BI.validate_increment_table(INCREMENTS.drop(columns="increment_lakh"))


def test_M10_outbid_upper_bound_adds_one_increment():
    players, bids = _toy_auction()
    step = BI.increment_fn(BI.validate_increment_table(INCREMENTS), 2025)
    _, t = _replay(players, bids, bid_increment=step)
    assert (_row(t, 1, "MI")["lower"], _row(t, 1, "MI")["upper"]) == (30.0, 40.0)
    assert (_row(t, 2, "MI")["lower"], _row(t, 2, "MI")["upper"]) == (50.0, 65.0)
    # Winner rows are untouched.
    assert _row(t, 2, "RCB")["observation_type"] == "right"


# ---------------------------------------------------------------------
# H1: never-bidders that could not bid
# ---------------------------------------------------------------------

def _sold_lot(overseas=False):
    player = pd.Series({"playerId": 1, "playerName": "x", "basePrice": 20.0,
                        "auctionPrice": 35.0, "playsForTeam": "B",
                        "auctionStatus": "SOLD", "isPlayerOverseas": overseas,
                        "role": "BATTER"})
    ladder = pd.DataFrame({"playerId": 1, "Team": ["A", "B"],
                           "BidAmount": [20.0, 35.0], "BidNumber": [1, 2]})
    return player, ladder


def test_H1_team_that_could_bid_keeps_base_price_bound():
    player, ladder = _sold_lot()
    e = _fake_engine("ABC", {t: _state() for t in "ABC"}, ladder)
    s = e._build_bid_summary(player)
    assert (s["C"]["lower"], s["C"]["upper"], s["C"]["observation_type"]) == (
        0.01, 20.0, "left")
    assert s["C"]["could_bid"] is True


@pytest.mark.parametrize("state, reason", [
    (dict(remaining_slots=0), "no_squad_slot"),
    (dict(remaining_purse=10.0), "purse_below_base"),
])
def test_H1_team_that_could_not_bid_gets_no_label(state, reason):
    player, ladder = _sold_lot()
    states = {"A": _state(), "B": _state(), "C": _state(**state)}
    e = _fake_engine("ABC", states, ladder)
    s = e._build_bid_summary(player)
    assert s["C"]["observation_type"] == "unknown"
    assert math.isnan(s["C"]["lower"]) and math.isnan(s["C"]["upper"])
    assert s["C"]["could_bid"] is False
    assert e.diagnostics["ineligible_never_bidder"][0][-1] == reason

    # The earlier rule, kept for the ablation.
    e = _fake_engine("ABC", states, ladder, ineligible_never_bidders="raise_bound")
    s = e._build_bid_summary(player)
    assert (s["C"]["upper"], s["C"]["observation_type"]) == (35.0, "left")
    assert s["C"]["could_bid"] is False


def test_H1_could_bid_reaches_the_frame_and_is_not_a_feature():
    players, bids = _reserve_auction()
    _, t = _replay(players, bids, purse=100, min_squad_size=3)
    assert t["could_bid"].dtype == bool
    # Lot 2 opens at 70 and CSK can pay at most 60. It did bid on lot 1.
    assert not _row(t, 2, "CSK")["could_bid"]
    assert _row(t, 1, "CSK")["could_bid"]
    features = [c for key, cols in t.attrs.items() if key.endswith("_columns")
                for c in cols]
    assert "could_bid" not in features


def test_H1_overseas_cap_applies_only_to_overseas_players():
    player, ladder = _sold_lot(overseas=True)
    states = {"A": _state(), "B": _state(), "C": _state(overseas_bought=8)}
    s = _fake_engine("ABC", states, ladder)._build_bid_summary(player)
    assert s["C"]["observation_type"] == "unknown"
    player, ladder = _sold_lot(overseas=False)
    s = _fake_engine("ABC", states, ladder)._build_bid_summary(player)
    assert s["C"]["upper"] == 20.0


def test_H1_ineligible_team_on_unsold_lot_is_dropped():
    player = pd.Series({"playerId": 1, "playerName": "x", "basePrice": 20.0,
                        "auctionPrice": np.nan, "playsForTeam": np.nan,
                        "auctionStatus": "UNSOLD", "isPlayerOverseas": False})
    empty = pd.DataFrame(columns=["playerId", "Team", "BidAmount", "BidNumber"])
    s = _fake_engine("AB", {"A": _state(remaining_slots=0), "B": _state()},
                     empty)._build_bid_summary(player)
    assert s["A"]["observation_type"] == "unknown"
    assert (s["B"]["upper"], s["B"]["observation_type"]) == (20.0, "left")


def test_H1_base_price_mode_keeps_the_old_label():
    player, ladder = _sold_lot()
    e = _fake_engine("ABC", {"A": _state(), "B": _state(),
                             "C": _state(remaining_slots=0)},
                     ladder, ineligible_never_bidders="base_price")
    assert e._build_bid_summary(player)["C"]["upper"] == 20.0
    with pytest.raises(ValueError):
        eng.AuctionReplayEngine(pd.DataFrame(), pd.DataFrame(), 100,
                                ineligible_never_bidders="nope")


# ---------------------------------------------------------------------
# L3: blank overseas flag
# ---------------------------------------------------------------------

def test_L3_blank_overseas_flag_is_not_overseas():
    e = _fake_engine(["A"], {"A": _state()}, None)
    player = pd.Series({"playerId": 1, "playerName": "x", "playsForTeam": "A",
                        "auctionPrice": 30.0, "basePrice": 20.0, "role": "BATTER",
                        "isPlayerOverseas": np.nan})
    e._apply_sale(player)
    assert e.team_state["A"]["overseas_bought"] == 0
    assert len(e.diagnostics["overseas_flag_blank"]) == 1
    e._apply_sale(player.copy().set_axis(player.index).replace(
        {"isPlayerOverseas": np.nan}).fillna({"isPlayerOverseas": True}))
    assert e.team_state["A"]["overseas_bought"] == 1


def test_L3_flag_parsing():
    assert eng._flag_is_true(True) and eng._flag_is_true("True") and eng._flag_is_true(1)
    assert not eng._flag_is_true(np.nan) and not eng._flag_is_true("")
    assert not eng._flag_is_true(False) and not eng._flag_is_true("false")


# ---------------------------------------------------------------------
# L1: retained players
# ---------------------------------------------------------------------

def test_L1_retained_players_are_charged_and_produce_no_rows():
    players = _players([
        {"playerId": 9, "playerName": "r", "basePrice": "2 Cr",
         "auctionPrice": "18 Cr", "auctionStatus": "RETAINED", "playsForTeam": "MI"},
        {"playerId": 1, "playerName": "a", "basePrice": "20 Lakh",
         "auctionPrice": "35 Lakh", "auctionStatus": "SOLD", "playsForTeam": "CSK"},
    ])
    bids = _bids([(1, "MI", "20 Lakh", 1), (1, "CSK", "35 Lakh", 2)], players)
    engine, t = _replay(players, bids, purse=12000)
    assert 9 not in set(t["playerId"])
    assert engine.team_state["MI"]["remaining_purse"] == 12000 - 1800
    assert engine.team_state["CSK"]["remaining_purse"] == 12000 - 35


# ---------------------------------------------------------------------
# M1: lot order
# ---------------------------------------------------------------------

LOTS = pd.DataFrame({"playerId": [1, 2], "playsForTeam": ["A", "B"],
                     "auctionPrice": [90.0, 60.0], "auctionStatus": ["SOLD", "SOLD"],
                     "playerName": ["p1", "p2"]})
LADDER = pd.DataFrame({"playerId": [1, 2, 2], "Team": ["A", "A", "B"],
                       "BidAmount": [90.0, 50.0, 60.0]})


def test_M1_overdraft_cannot_tell_directions_apart_but_bids_can():
    assert AO._overdraft(LOTS, 100) == 0 == AO._overdraft(LOTS.iloc[::-1], 100)
    assert AO._bid_infeasibility(LOTS, LADDER, 100) == 40.0
    assert AO._bid_infeasibility(LOTS.iloc[::-1].reset_index(drop=True), LADDER, 100) == 0.0


def test_M1_direction_without_a_column_follows_bid_feasibility():
    ordered, decision = AO.resolve_auction_order(LOTS, 100, verbose=False,
                                                 bid_df=LADDER)
    assert list(ordered["playerId"]) == [2, 1]
    assert decision["method"] == "reversed_file_order"
    # The reverse file (lot 2 last) must be flipped back.
    ordered, decision = AO.resolve_auction_order(
        LOTS.iloc[::-1].reset_index(drop=True), 100, verbose=False, bid_df=LADDER)
    assert list(ordered["playerId"]) == [2, 1]
    assert decision["method"] == "file_order"


def test_M1_timestamp_column_read_in_the_feasible_direction():
    lots = LOTS.assign(updatedTime=["2024-11-24 10:00", "2024-11-24 11:00"])
    ordered, decision = AO.resolve_auction_order(lots, 100, verbose=False,
                                                 bid_df=LADDER)
    assert decision["column"] == "updatedTime"
    assert decision["method"].startswith("column_descending")
    assert list(ordered["playerId"]) == [2, 1]


def test_M1_listed_players_who_were_never_called_are_not_lots():
    # 3 and 4 carry the list's stamp; 5 opened the auction unsold; 6 is a stale stamp.
    t0 = 1_732_440_000
    lots = pd.DataFrame({
        "playerId": [1, 2, 3, 4, 5, 6], "playsForTeam": ["A", "B", None, None, None, "B"],
        "auctionPrice": [90.0, 60.0, None, None, None, 1.0],
        "auctionStatus": ["SOLD", "SOLD", "UNSOLD", "UNSOLD", "UNSOLD", "SOLD"],
        "updatedTime": [t0 + 7200, t0, t0 - 20000, t0 - 30000, t0 - 600, t0 + 10 ** 7]})
    ladder = pd.concat([LADDER, pd.DataFrame({"playerId": [6], "Team": ["B"], "BidAmount": [1.0]})])
    ordered, decision = AO.resolve_auction_order(lots, 100, verbose=False, bid_df=ladder)
    assert [p for p in ordered["playerId"] if p != 6] == [5, 2, 1]
    assert decision["candidate_columns"][0]["never_called"] == 2
    # a lot number is not a time
    assert not AO.uncalled_players(lots, ladder, [3, 4, 1, 2, 5, 6]).any()


def test_M1_rows_edited_after_the_auction_are_placed_by_their_bids():
    # 40 lots a minute apart; A buys lot 20 for 90 of its 100, and lot 101 is
    # stamped the next morning although A had bid 50 on it.
    t0 = 1_732_440_000
    n = 40
    lots = pd.DataFrame({"playerId": range(n), "playerName": "x", "playsForTeam": "C",
                         "auctionPrice": 1.0, "auctionStatus": "SOLD",
                         "updatedTime": [t0 + 60 * i for i in range(n)]})
    lots.loc[20, ["playsForTeam", "auctionPrice"]] = ["A", 90.0]
    late = pd.DataFrame({"playerId": [101], "playerName": ["star"], "playsForTeam": ["B"],
                         "auctionPrice": [60.0], "auctionStatus": ["SOLD"], "updatedTime": [t0 + 15 * 3600]})
    lots = pd.concat([lots, late], ignore_index=True)
    ladder = pd.DataFrame({"playerId": [5, 20, 101, 101], "Team": ["A", "A", "A", "B"],
                           "BidAmount": [100.0, 90.0, 50.0, 60.0]})
    assert AO._late_edits(lots["updatedTime"]).tolist() == [False] * n + [True]
    ordered, decision = AO.resolve_auction_order(lots, 100, verbose=False, bid_df=ladder)
    ids = list(ordered["playerId"])
    assert ids.index(101) == ids.index(20) - 1          # as late as A could still pay
    assert [i for i in ids if i != 101] == list(range(n))   # nobody else moves
    assert decision["bid_infeasibility"] == 0


def test_M11_an_indian_player_listed_by_birthplace_is_not_overseas():
    from input_creation_2.auction_replay_engine import AuctionReplayEngine
    assert 12636 in AuctionReplayEngine.NOT_OVERSEAS


def test_M1_preauction_spend_is_charged_up_front_including_drafted():
    lots = pd.DataFrame({
        "playerId": [1, 7], "playsForTeam": ["A", "A"],
        "auctionPrice": [50.0, 60.0], "auctionStatus": ["SOLD", "DRAFTED"]})
    ladder = pd.DataFrame({"playerId": [1], "Team": ["A"], "BidAmount": [50.0]})
    # A drafted 60 of 100 before the auction, so its bid of 50 is short by 10,
    # even though the drafted row sits after the lot in the file.
    assert AO._bid_infeasibility(lots, ladder, 100) == 10.0
    assert AO.DEFAULT_MAX_REPAIRS >= 20


# ---------------------------------------------------------------------
# H2: capped_is_missing without the future
# ---------------------------------------------------------------------

def test_H2_missing_flag_does_not_reveal_a_future_debut():
    col = demog.INTERNATIONAL_DEBUT_COLUMNS[0]
    debut_df = pd.DataFrame({"playerId": [1, 2, 3],
                             col: ["2020-01-01", "2024-06-01", None]})
    frame = pd.DataFrame({"playerId": [1, 2, 3, 4],
                          "auction_date": pd.Timestamp("2022-02-12")})
    out = demog.add_capped_feature(frame, demog.build_debut_table(debut_df))
    out = out.set_index("playerId")
    assert list(out["capped"]) == [1.0, 0.0, 0.0, 0.0]
    # p2 (debuts 2024) and p3 (never) look the same; only p4 (never
    # scraped) is missing.
    assert list(out["capped_is_missing"]) == [0.0, 0.0, 0.0, 1.0]


# ---------------------------------------------------------------------
# L8, L4, M4, M8, M3: training-side helpers
# ---------------------------------------------------------------------

def test_L8_weight_cap():
    from input_creation_2.auction_dataset import cap_weight_ratio
    w = np.array([0.5, 0.5, 13.5])
    capped = cap_weight_ratio(w, 10)
    assert capped.max() / capped.min() == pytest.approx(10)
    assert capped.mean() == pytest.approx(1.0)
    assert cap_weight_ratio(w, None) is w


def test_M4_steps_to_epochs():
    from src.training import epochs_for_steps, steps_per_epoch
    assert steps_per_epoch(1000, 256) == 4
    assert steps_per_epoch(1000, 256, drop_last=True) == 3
    # The same step budget is fewer epochs on a bigger training set.
    assert epochs_for_steps(3000, 7680, 256) == 100
    assert epochs_for_steps(3000, 11520, 256) == 67
    assert epochs_for_steps(1, 11520, 256) == 1


def test_M8_price_normalisation_round_trip():
    from src.training import (AUCTION_MAX_PURSES, denormalise_predictions,
                              normalise_prices, price_scale)
    f = pd.DataFrame({"auction_year": [2018, 2026], "lower": [100.0, 100.0],
                      "upper": [200.0, 200.0], "last_salary": [50.0, 50.0],
                      "observation_type": ["interval"] * 2})
    s = price_scale(f)
    assert s[0] == pytest.approx(AUCTION_MAX_PURSES[2026] / AUCTION_MAX_PURSES[2018])
    assert s[1] == 1.0
    n = normalise_prices(f, s)
    assert n["lower"].iloc[0] == pytest.approx(100 * s[0])
    preds = pd.DataFrame({
        "winner": [True, False], "auctionPrice": [150.0, np.nan],
        "lower_bid": n["lower"], "upper_bid": n["upper"],
        "predicted_mu": np.log([150 * s[0], 150.0]),
        "predicted_mu_effective": np.log([150 * s[0], 150.0]),
        "predicted_median_value": [150 * s[0], 150.0],
        "predicted_mean_value": [160 * s[0], 160.0],
        "predicted_band_low": [10 * s[0], 10.0],
        "predicted_band_high": [900 * s[0], 900.0]})
    back = denormalise_predictions(preds, s)
    assert back["predicted_median_value"].tolist() == pytest.approx([150.0, 150.0])
    assert back["lower_bid"].tolist() == pytest.approx([100.0, 100.0])
    assert back["within_interval"].tolist() == [True, True]


def test_M8_edition_context_columns():
    from src.training import add_edition_context
    f = pd.DataFrame({"x": [1.0]})
    f.attrs = {"auction_state_columns": ["x"]}
    out = add_edition_context(f, 2025)
    assert out["edition_purse_lakh"].iloc[0] == 12000.0
    assert out["edition_is_mega"].iloc[0] == 1.0
    assert out.attrs["auction_state_columns"] == ["x", "edition_purse_lakh",
                                                  "edition_is_mega"]
    assert add_edition_context(f, 2024)["edition_is_mega"].iloc[0] == 0.0


def test_M3_unseen_team_embeddings_get_the_mean():
    torch = pytest.importorskip("torch")
    from src.training import fill_unseen_team_embeddings, unseen_teams

    tr = pd.DataFrame({"team": ["CSK", "MI", "GT"],
                       "observation_type": ["left", "right", "unknown"]})
    va = pd.DataFrame({"team": ["CSK", "GT", "LSG"]})
    assert unseen_teams(tr, va) == ["GT", "LSG"]

    class Enc:
        classes_ = np.array(["CSK", "GT", "LSG", "MI"])

    class Mgr:
        def get_encoder(self, name):
            return Enc()

    model = torch.nn.Module()
    model.team_embedding = torch.nn.Embedding(4, 3)
    w = model.team_embedding.weight.detach().clone()
    filled = fill_unseen_team_embeddings(model, Mgr(), ["GT", "LSG"])
    assert filled == ["GT", "LSG"]
    mean = (w[0] + w[3]) / 2
    assert torch.allclose(model.team_embedding.weight[1], mean)
    assert torch.allclose(model.team_embedding.weight[2], mean)
    assert torch.allclose(model.team_embedding.weight[0], w[0])


# ---------------------------------------------------------------------
# H4: clearing price and buyer metrics
# ---------------------------------------------------------------------

def _preds():
    rows = []
    # 4 lots x 3 teams. The buyer has the top valuation on lots 1-3.
    vals = {1: (100, 80, 50), 2: (300, 250, 100), 3: (60, 55, 20), 4: (90, 120, 40)}
    prices = {1: 85.0, 2: 240.0, 3: 50.0, 4: 100.0}
    for pid, v in vals.items():
        for team, value in zip(["A", "B", "C"], v):
            rows.append({"auction_year": 2025, "playerId": pid, "team": team,
                         "winner": team == "A", "auctionPrice": prices[pid],
                         "predicted_median_value": float(value)})
    return pd.DataFrame(rows)


def test_H4_clearing_price_uses_the_second_highest_valuation():
    from src.experiments import clearing_price_metrics
    m = clearing_price_metrics(_preds())
    assert m["clearing_n"] == 4
    # second-highest: 80, 250, 55, 90 against 85, 240, 50, 100
    assert m["clearing_medAE"] == pytest.approx(np.median([5, 10, 5, 10]))
    assert m["buyer_top1"] == 0.75 and m["buyer_top3"] == 1.0
    assert m["buyer_mrr"] == pytest.approx((1 + 1 + 1 + 0.5) / 4)
    assert m["clearing_abs_log_bias"] >= 0


def test_H4_clearing_metrics_absent_without_player_ids():
    from src.experiments import clearing_price_metrics
    assert clearing_price_metrics(_preds().drop(columns="playerId")) == {}


# ---------------------------------------------------------------------
# H3 / M4 / M5: budget selection and seed ensembles
# ---------------------------------------------------------------------

def test_budget_one_se_rule_prefers_the_smaller_budget_inside_the_noise():
    from src.protocol import select_budget
    t = pd.DataFrame({"budget": [1000] * 3 + [2000] * 3 + [4000] * 3,
                      "rank_score": [2.0, 2.2, 1.8, 1.0, 2.6, 1.6, 2.9, 3.0, 2.8]})
    chosen, summary = select_budget(t)
    assert summary["mean"].idxmin() == 2000
    assert chosen == 1000          # within one SE of the best mean


def test_M5_rank_score_includes_price_bias():
    from src.protocol import BUDGET_METRICS, rank_score
    assert "clearing_abs_log_bias" in dict(BUDGET_METRICS)
    t = pd.DataFrame({"budget": [1, 2], "year": 2024, "seed": 0,
                      "final_valid_loss": [1.0, 1.0],
                      "clearing_abs_log_bias": [0.5, 0.1]})
    scored = rank_score(t)
    assert scored.loc[scored["budget"] == 2, "rank_score"].iloc[0] < \
        scored.loc[scored["budget"] == 1, "rank_score"].iloc[0]


def test_run_fold_fixed_steps_sets_budget_steps_and_never_sees_report_year():
    from src.protocol import run_fold
    calls = []

    def fake_run(train_years=None, val_years=None, overrides=None, **kw):
        calls.append((train_years, val_years, overrides))
        return {"history": {}, "val_predictions": None}

    r = run_fold(fake_run, 2025, fixed_steps=3400, years=range(2018, 2027))
    train_years, val_years, ov = calls[0]
    assert val_years == [2025] and max(train_years) == 2024
    assert ov["training"]["budget_steps"] == 3400
    assert ov["training"]["early_stopping_patience"] is None
    assert r["budget_steps"] == 3400


def test_seed_ensemble_averages_log_valuations():
    from src.protocol import seed_ensemble
    base = pd.DataFrame({"team": ["A", "B"], "lower_bid": [1.0, 1.0],
                         "upper_bid": [1e6, 1e6], "predicted_sigma": [0.5, 0.5]})
    r1 = base.assign(predicted_mu_effective=[np.log(100), np.log(10)],
                     predicted_mu=[np.log(100), np.log(10)])
    r2 = base.assign(predicted_mu_effective=[np.log(400), np.log(40)],
                     predicted_mu=[np.log(400), np.log(40)])
    out = seed_ensemble([{"val_predictions": r1}, {"val_predictions": r2}])
    assert out["predicted_median_value"].tolist() == pytest.approx([200.0, 20.0])
    with pytest.raises(ValueError):
        seed_ensemble([{"val_predictions": r1},
                       {"val_predictions": r2.iloc[::-1]}])


# ---------------------------------------------------------------------
# M6: cache keys
# ---------------------------------------------------------------------

def test_M6_cache_key_tracks_table_contents_and_new_data_keys():
    from src.sweep import DATA_KEYS_AFFECTING_BUILD, _build_key, kwargs_fingerprint
    for k in ("bid_increments", "ineligible_never_bidders", "edition_context"):
        assert k in DATA_KEYS_AFFECTING_BUILD
    role = pd.DataFrame({"player_id": [1, 2], "opener": [1, 0]})
    zeroed = role.assign(opener=0)                  # same shape, new content
    cfg = {"data": {}}
    k1 = _build_key({"train_years": [2018], "val_years": [2019],
                     "player_role_df": role}, cfg)
    k2 = _build_key({"train_years": [2018], "val_years": [2019],
                     "player_role_df": zeroed}, cfg)
    assert k1 != k2
    assert kwargs_fingerprint({"player_role_df": role}) != \
        kwargs_fingerprint({"player_role_df": zeroed})
    k3 = _build_key({"train_years": [2018], "val_years": [2019],
                     "player_role_df": role},
                    {"data": {"ineligible_never_bidders": "base_price"}})
    assert k1 != k3


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))


# ---------------------------------------------------------------------------
# L5: money kept back for the minimum squad
# ---------------------------------------------------------------------------

def _reserve_auction():
    """
    One lot, base 20 L. CSK bids 20, MI bids 80, CSK passes, MI buys
    at 80. Purse 100, so CSK's 100 L purse looks like room for 100,
    but with min squad 3 it must keep 2 x 20 L: its max bid is 60.
    """
    players = _players([
        {"playerId": 1, "playerName": "a", "basePrice": "20 Lakh",
         "auctionPrice": "80 Lakh", "auctionStatus": "SOLD",
         "playsForTeam": "MI"},
        {"playerId": 2, "playerName": "b", "basePrice": "70 Lakh",
         "auctionPrice": None, "auctionStatus": "UNSOLD",
         "playsForTeam": None},
    ])
    bids = _bids([(1, "CSK", "20 Lakh", 1), (1, "MI", "80 Lakh", 2)],
                 players)
    return players, bids


def test_L5_max_bid_keeps_money_for_minimum_squad():
    players, bids = _reserve_auction()
    engine = eng.AuctionReplayEngine(bids, players, auction_max_purse=100,
                                     min_squad_size=3)
    engine.replay()
    # MI bought one at 80: 20 left, 3 - 1 - 1 = 1 slot reserved at the
    # roster's lowest base (20) -> it can bid nothing more.
    assert engine._reserve_price() == 20.0
    assert engine.max_bid("MI") == 0.0
    # CSK bought nothing: 100 - (3 - 0 - 1) * 20.
    assert engine.max_bid("CSK") == 60.0


def test_L5_off_by_default_is_the_purse():
    players, bids = _reserve_auction()
    engine = eng.AuctionReplayEngine(bids, players, auction_max_purse=100)
    engine.replay()
    assert engine.max_bid("CSK") == 100.0


def test_L5_outbid_beyond_max_bid_is_right_censored():
    players, bids = _reserve_auction()
    _, off = _replay(players, bids, purse=100)
    row = _row(off, 1, "CSK")
    assert (row["observation_type"], row["lower"], row["upper"]) == (
        "interval", 20.0, 80.0)

    engine, on = _replay(players, bids, purse=100, min_squad_size=3)
    row = _row(on, 1, "CSK")
    # CSK could not bid 80 (max 60), so passing tells only "worth >= 20".
    assert row["observation_type"] == "right"
    assert row["lower"] == 20.0
    assert len(engine.diagnostics["outbid_at_purse_limit"]) == 1


def test_L5_reserve_makes_a_team_ineligible_for_never_bidder_rows():
    players, bids = _reserve_auction()
    engine, t = _replay(players, bids, purse=100, min_squad_size=3)
    # Lot 2 (base 70, unsold): CSK's max bid is 60 < 70, so its silence
    # is not "valued below base" -> unknown, dropped from training.
    csk = t[(t["playerId"] == 2) & (t["team"] == "CSK")]
    assert csk.empty or csk.iloc[0]["observation_type"] == "unknown"
    reasons = {r[3] for r in engine.diagnostics["ineligible_never_bidder"]
               if r[0] == 2 and r[2] == "CSK"}
    assert reasons == {"purse_reserve"}


def test_L5_explicit_reserve_price_and_sale_check():
    players, bids = _reserve_auction()
    engine, _ = _replay(players, bids, purse=100, min_squad_size=3,
                        slot_reserve_price=50)
    # MI paid 80 with a max bid of 100 - 2 * 50 = 0: counted, not fixed.
    assert engine._reserve_price() == 50.0
    assert len(engine.diagnostics["winner_over_max_bid"]) == 1


# ---------------------------------------------------------------------------
# English auction: a winner's value is bounded by what it could pay, not 2P
# ---------------------------------------------------------------------------

def _nll(mu, lower, upper, open_upper=False, open_right=False):
    import torch
    from valuation_model.losses import IntervalCensoredLoss
    loss = IntervalCensoredLoss(open_right=open_right)
    t = lambda v: torch.tensor([float(v)])
    out = loss(mu=t(mu), sigma=t(0.3), lower_bid=t(lower),
               upper_bid=t(upper), open_upper=torch.tensor([open_upper]))
    return float(out["loss"])


def test_winner_upper_is_the_teams_max_bid():
    players, bids = _toy_auction()
    _, t = _replay(players, bids, purse=1000)
    csk = _row(t, 1, "CSK")
    # Bought at 35 with a 1000 purse untouched: [35, 1000), not [35, 70).
    assert (csk["observation_type"], csk["lower"], csk["upper"]) == (
        "right", 35.0, 1000.0)
    # Lot 2: RCB has spent nothing yet either.
    assert _row(t, 2, "RCB")["upper"] == 1000.0


def test_winner_upper_uses_the_min_squad_reserve():
    players, bids = _toy_auction()
    _, t = _replay(players, bids, purse=1000, min_squad_size=3)
    # 1000 less (3 - 0 - 1) slots x 20 L (lowest base in the roster).
    assert _row(t, 1, "CSK")["upper"] == 960.0


def test_winner_upper_cap_and_old_multiple():
    players, bids = _toy_auction()
    _, capped = _replay(players, bids, purse=1000, winner_upper_cap=5)
    assert _row(capped, 1, "CSK")["upper"] == 175.0        # min(1000, 5 x 35)
    _, old = _replay(players, bids, purse=1000, winner_upper="multiple")
    assert _row(old, 1, "CSK")["upper"] == 70.0             # 2 x 35
    with pytest.raises(ValueError):
        _replay(players, bids, winner_upper="open")
    with pytest.raises(ValueError):
        _replay(players, bids, winner_upper_cap=1.0)


def test_winner_upper_falls_back_when_max_bid_is_not_above_price():
    players, bids = _reserve_auction()
    # Reserve 50 a slot: MI's max bid on lot 1 is 100 - 2 x 50 = 0 < 80.
    engine, t = _replay(players, bids, purse=100, min_squad_size=3,
                        slot_reserve_price=50)
    assert _row(t, 1, "MI")["upper"] == 160.0               # 2 x 80
    assert len(engine.diagnostics["winner_upper_fallback"]) >= 1


def test_every_right_row_is_finite():
    players, bids = _toy_auction()
    _, t = _replay(players, bids, purse=1000, min_squad_size=3)
    right = t[t["observation_type"] == "right"]
    assert len(right) and np.isfinite(right["upper"]).all()
    assert (right["upper"] > right["lower"]).all()


def test_winner_who_valued_8cr_and_paid_2cr_is_not_penalised():
    # Bought at 200 L by a team that could have bid 5000 L. The model
    # says it valued him at 800 L.
    mu = math.log(800)
    new = _nll(mu, 200, 5000)
    old = _nll(mu, 200, 400)
    assert new < 1e-3           # inside [200, 5000): no pull down
    assert old > 2.0            # [200, 400) called it ~2.3 sigma wrong
    # ...and the bound is still finite: a runaway prediction is punished.
    assert _nll(math.log(50000), 200, 5000) > 10


def test_open_right_is_an_off_by_default_ablation():
    mu = math.log(50000)
    # Default: the flag is ignored and the finite bound holds.
    assert _nll(mu, 200, 5000, open_upper=True) > 10
    # Ablation on: P(V >= 200) only.
    assert _nll(mu, 200, 5000, open_upper=True, open_right=True) < 1e-3
    # Interval rows are unaffected by the switch.
    assert _nll(math.log(30), 20, 40) == pytest.approx(
        _nll(math.log(30), 20, 40, open_right=True))


def test_runner_up_interval_pins_price_to_second_best():
    # Lot 1 of the toy auction: CSK wins at 35, MI's last bid is 30.
    # The runner-up row is [30, 35 + step), so the price sits at the
    # second-best valuation while the winner's row starts at 35.
    players, bids = _toy_auction()
    _, t = _replay(players, bids, bid_increment=lambda x: 5.0)
    csk, mi = _row(t, 1, "CSK"), _row(t, 1, "MI")
    assert csk["observation_type"] == "right" and csk["lower"] == 35.0
    assert (mi["observation_type"], mi["lower"], mi["upper"]) == (
        "interval", 30.0, 40.0)


def test_training_loop_passes_open_upper_to_the_loss():
    torch = pytest.importorskip("torch")
    from valuation_model import training as vt

    seen = []

    class Spy(torch.nn.Module):
        def forward(self, **kw):
            seen.append(kw.get("open_upper"))
            mu = kw["mu"].squeeze(-1)
            return {"loss": (mu ** 2).mean()}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, *args):
            n = args[0].shape[0]
            return {"mu_effective": self.w.expand(n, 1),
                    "sigma": torch.ones(n, 1)}

    n = 2
    batch = {"player_features": torch.zeros(n, 1),
             "role_features": torch.zeros(n, 1),
             "team": torch.zeros(n, dtype=torch.long),
             "team_state": torch.zeros(n, 1),
             "auction_state": torch.zeros(n, 1),
             "lower_bid": torch.ones(n), "upper_bid": torch.ones(n) * 2,
             "observation_type": torch.zeros(n, dtype=torch.long),
             "weight": torch.ones(n),
             "open_upper": torch.tensor([True, False])}
    model = Model()
    vt.train_one_epoch(model, [batch], Spy(),
                       torch.optim.SGD(model.parameters(), lr=0.1), "cpu")
    assert seen and seen[0].tolist() == [True, False]


def test_type_weighting_uses_only_the_observation_type():
    """weighting="type": one weight per observation type, mean 1, whatever the price."""
    import numpy as np
    import pandas as pd
    from input_creation_2.auction_dataset import IPLAuctionDataset
    from input_creation_2.auction_dataset_utils import build_encoders

    obs = ["left"] * 6 + ["interval", "right"]
    lower = [0.01] * 6 + [30.0, 50.0]
    upper = [20.0, 20, 30, 50, 200, 2000, 45.0, 100.0]   # very different prices within "left"
    df = pd.DataFrame({
        "playerId": range(8), "team": ["CSK", "MI"] * 4, "observation_type": obs,
        "lower": lower, "upper": upper, "winner": [False] * 7 + [True],
        "auction_year": 2024, "f1": np.arange(8.0), "remaining_purse": 1000.0,
        "auction_order": np.arange(8.0), "role_is_missing": 0.0,
    })
    df.attrs = {"player_feature_columns": ["f1"], "team_state_columns": ["remaining_purse"],
                "auction_state_columns": ["auction_order"], "role_columns": ["role_is_missing"]}
    enc = build_encoders(df)
    ds = IPLAuctionDataset(df, enc, weighting="type",
                           type_weights={"left": 1, "interval": 4, "right": 4})
    w = ds.sample_weight.numpy()
    assert np.isclose(w.mean(), 1.0, atol=1e-6)
    assert len(set(np.round(w[:6], 6))) == 1, "left rows must share one weight whatever their price"
    assert np.isclose(w[-1] / w[0], 4.0, atol=1e-5)

    import inspect
    import src.training as T
    src = inspect.getsource(T.train_from_prepared)
    assert "sample_weighting" in src and "type_weights" in src
