"""
CAPE feature tests on synthetic ball-by-ball data (no real data needed).

The one that matters most is test_features_are_leak_free: the features for an
auction must not change when every match on or after its date is deleted.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from input_creation_2.cape_features import players as P  # noqa: E402
from input_creation_2.cape_features import venues as V  # noqa: E402
from input_creation_2.cape_features.features import (  # noqa: E402
    build_cape_features, feature_columns, cape_config, home_weights,
)
from input_creation_2.cape_features.identity_bridge import bridge  # noqa: E402
from input_creation_2.cape_features.snapshots import (  # noqa: E402
    build_snapshot, venue_key_map,
)

TYPES = ["Right-arm Pace", "Left-arm Pace", "Off-spin", "Left-arm Spin", "Leg-spin"]
GROUNDS = ["Eden Gardens, Kolkata", "Wankhede Stadium, Mumbai",
           "Feroz Shah Kotla, Delhi", "Arun Jaitley Stadium, Delhi"]
TEAMS = {"KKR": "Eden Gardens, Kolkata", "MI": "Wankhede Stadium, Mumbai",
         "DC": "Arun Jaitley Stadium, Delhi"}


def _phase(over):
    return "Powerplay" if over <= 6 else ("Middle Overs" if over <= 15 else "Death Overs")


def synthetic_deliveries(n_matches=60, seed=0, start="2016-01-01"):
    """Complete 20-over innings, 3 teams x 11 players, cape schema."""
    rng = np.random.default_rng(seed)
    squads = {t: [f"{t} Player {i}" for i in range(11)] for t in TEAMS}
    btype = {p: TYPES[i % 5] for t in squads for i, p in enumerate(squads[t])}
    rows = []
    dates = pd.date_range(start, periods=n_matches, freq="11D")
    team_names = list(TEAMS)
    for m, date in enumerate(dates):
        a, b = rng.choice(team_names, 2, replace=False)
        ground = GROUNDS[m % 4] if date.year < 2019 else GROUNDS[[0, 1, 3][m % 3]]
        for inn, (bat, bowl) in enumerate(((a, b), (b, a)), start=1):
            order = list(squads[bat])
            bowlers = squads[bowl][5:]
            striker, wk = 0, 0
            for over in range(1, 21):
                bowler = bowlers[over % len(bowlers)]
                for ball in range(1, 7):
                    if wk >= 10:
                        break
                    spin_help = 0.4 if (ground.startswith("Eden") and "spin" in btype[bowler].lower()) else 0.0
                    runs = int(rng.choice([0, 1, 2, 4, 6], p=[0.38, 0.35, 0.08, 0.13, 0.06]))
                    out = rng.random() < (0.045 + 0.03 * spin_help)
                    rows.append({
                        "match_uid": f"m{m}", "innings": inn, "over": over, "ball": ball,
                        "match_date": date, "batsman": order[min(striker, 10)], "bowler": bowler,
                        "dismissed_player": order[min(striker, 10)] if out else np.nan,
                        "runs_off_bat": 0 if out else runs, "is_legal_ball": True,
                        "is_wicket": bool(out), "wickets_fallen": wk, "phase": _phase(over),
                        "bowler_type_grp": btype[bowler], "ground": ground,
                        "competition": "Indian Premier League", "batting_team": bat,
                        "bowling_team": bowl, "batsman_hand": "Right", "bowler_hand": "Right",
                    })
                    if out:
                        wk += 1
                        striker += 1
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def deliveries():
    return synthetic_deliveries()


def auction_frame(year, date, players):
    rows = []
    for i, p in enumerate(players):
        buyer = list(TEAMS)[i % 3] if i % 2 == 0 else None
        for t in TEAMS:
            rows.append({"playerId": 100 + i, "playerName": p, "team": t,
                         "auction_order": i + 1, "winner": t == buyer,
                         "auction_year": year, "auction_date": pd.Timestamp(date)})
    rows.append({"playerId": 999, "playerName": "Unknown Debutant", "team": "MI",
                 "auction_order": len(players) + 1, "winner": False,
                 "auction_year": year, "auction_date": pd.Timestamp(date)})
    return pd.DataFrame(rows)


SMALL = {"enabled": True, "venue_min_balls": 200, "profile_min_balls": 30,
         "n_clusters": 3, "substitute_quantile": 0.3, "cache_dir": None}


def test_venue_key_map_merges_renamed_ground_to_current_name():
    g = pd.Series(["Feroz Shah Kotla, Delhi"] * 5 + ["Arun Jaitley Stadium, Delhi"] * 2 + ["Eden Gardens"])
    d = pd.Series(pd.to_datetime(["2015-01-01"] * 5 + ["2022-01-01"] * 2 + ["2020-01-01"]))
    m = venue_key_map(g, d)
    assert m["Feroz Shah Kotla, Delhi"] == "Arun Jaitley Stadium, Delhi"
    assert m["Eden Gardens"] == "Eden Gardens"
    # without dates the most-used spelling wins
    assert venue_key_map(g)["Arun Jaitley Stadium, Delhi"] == "Feroz Shah Kotla, Delhi"


def test_eb_shrink_pulls_thin_cells_harder():
    mean = pd.DataFrame({"c": [0.5, 0.5, -0.3, 0.1]}, index=list("abcd"))
    n = pd.DataFrame({"c": [10.0, 10000.0, 5000.0, 8000.0]}, index=list("abcd"))
    out = V.eb_shrink(mean, n, pd.Series({"c": 2.5}))
    assert abs(out.loc["a", "c"]) < abs(out.loc["b", "c"])
    assert out.loc["b", "c"] == pytest.approx(0.5, rel=0.2)


def test_venue_fit_math():
    pv = pd.DataFrame({"player": ["x", "x", "y"], "venue": ["A", "B", "A"],
                       "Balls": [100.0, 100.0, 50.0], "Impact": [20.0, 0.0, -5.0]}
                      ).set_index(["player", "venue"])
    ov = pd.DataFrame({"Balls": [200.0, 50.0], "Impact": [20.0, -5.0]}, index=["x", "y"])
    sim = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=["A", "B"], columns=["A", "B"])
    f = V.venue_fit(pv, ov, sim, {"A": 1.0}, kappa=100.0)
    # x: 100 balls at A with 0.2/ball, overall 0.1/ball -> (20 + 100*0.1) / 200
    assert f.loc["x", "fit"] == pytest.approx(0.15)
    assert f.loc["x", "eff_balls"] == pytest.approx(100.0)
    assert f.loc["x", "fit_minus_overall"] == pytest.approx(0.05)
    # a player with no balls at similar venues falls back to overall
    f2 = V.venue_fit(pv, ov, sim, {"B": 1.0}, kappa=100.0)
    assert f2.loc["y", "fit"] == pytest.approx(-0.1)


def test_home_weights_spells_and_alternatives():
    table = {"DC": [{"from": 2018, "to": 2023, "grounds": {"arun jaitley|feroz shah kotla": 1}},
                    {"from": 2024, "grounds": {"arun jaitley|feroz shah kotla": 5, "aca-vdca": 2}}]}
    venues = ["Feroz Shah Kotla, Delhi", "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium"]
    assert home_weights(table, "DC", 2019, venues) == {"Feroz Shah Kotla, Delhi": 1.0}
    w = home_weights(table, "DC", 2025, venues)
    assert w["Feroz Shah Kotla, Delhi"] == pytest.approx(5 / 7)
    assert home_weights(table, "XX", 2025, venues) == {}


def test_gaussian_mixture_separates_obvious_groups():
    rng = np.random.default_rng(0)
    z = np.vstack([rng.normal(-4, 1, (50, 2)), rng.normal(4, 1, (50, 2))])
    r, *_ = P.gaussian_mixture(z, 2, seed=0)
    lab = r.argmax(1)
    assert len(set(lab[:50])) == 1 and len(set(lab[50:])) == 1 and lab[0] != lab[-1]


def test_identity_bridge_matches_by_match_lines(deliveries):
    # Cricsheet-shaped copy with ids and different spellings.
    d = deliveries
    pid = {n: f"id_{i}" for i, n in enumerate(sorted(set(d["batsman"]) | set(d["bowler"])))}
    cs = pd.DataFrame({"match_date": d["match_date"], "striker_id": d["batsman"].map(pid),
                       "bowler_id": d["bowler"].map(pid), "runs_batter": d["runs_off_bat"],
                       "is_wicket": d["is_wicket"], "is_wide": False, "is_super_over": False})
    out = bridge(d, cs, list(pid.values()))
    got = out.set_index("person_id")
    matched = got[got["status"] == "matched"]
    assert len(matched) >= 0.9 * len(pid)
    inv = {v: k for k, v in pid.items()}
    assert all(matched.loc[i, "cape_name"] == inv[i] for i in matched.index)


def test_feature_columns_fixed_and_finite(deliveries):
    players = sorted(set(deliveries["batsman"]))[:12]
    fr = auction_frame(2019, "2018-12-18", players)
    F, cols, rep = build_cape_features(fr, deliveries, SMALL, verbose=False)
    expected = feature_columns(cape_config(SMALL))
    assert cols == expected
    assert list(F.columns) == expected["player"] + expected["auction_state"] + expected["team_state"]
    assert len(F) == len(fr) and np.isfinite(F.to_numpy()).all()
    unknown = F[fr["playerId"] == 999].iloc[0]
    assert unknown["cape_is_missing"] == 1.0 and unknown["cape_bat_subs_is_missing"] == 1.0
    assert rep["unmatched"] == 1


def test_features_are_leak_free(deliveries):
    """Deleting every match on/after the auction date changes nothing."""
    date = "2018-12-18"
    players = sorted(set(deliveries["batsman"]))[:12]
    fr = auction_frame(2019, date, players)
    full, *_ = build_cape_features(fr, deliveries, SMALL, verbose=False)
    past = deliveries[deliveries["match_date"] < pd.Timestamp(date)]
    trimmed, *_ = build_cape_features(fr, past, SMALL, verbose=False)
    pd.testing.assert_frame_equal(full, trimmed)


def test_snapshot_ignores_future_matches(deliveries):
    s = build_snapshot(deliveries, "2018-06-01", keep_balls=True)
    assert s.balls["match_date"].max() < pd.Timestamp("2018-06-01")
    # renamed ground merged in the profile key
    assert "Feroz Shah Kotla, Delhi" in set(s.balls["ground"])


def test_attach_extends_attrs_on_both_splits(deliveries, tmp_path):
    from src.training import attach_cape_features
    players = sorted(set(deliveries["batsman"]))[:10]
    tr = auction_frame(2019, "2018-12-18", players)
    va = auction_frame(2020, "2019-12-19", players)
    for f in (tr, va):
        f.attrs = {"player_feature_columns": ["a"], "auction_state_columns": ["b"],
                   "team_state_columns": ["c"]}
    cfg = dict(SMALL, cache_dir=str(tmp_path))
    tr2, va2 = attach_cape_features(tr, va, cfg, cape_df=deliveries)
    cols = feature_columns(cape_config(cfg))
    for f in (tr2, va2):
        assert f.attrs["player_feature_columns"] == ["a"] + cols["player"]
        assert f.attrs["auction_state_columns"] == ["b"] + cols["auction_state"]
        assert f.attrs["team_state_columns"] == ["c"] + cols["team_state"]
        assert set(cols["player"]) <= set(f.columns)
    assert len(tr2) == len(tr) and len(va2) == len(va)
    # the per-auction cache was written and is reused
    assert len(list(tmp_path.iterdir())) == 2


def test_player_venue_scores_and_leaderboard():
    pv = pd.DataFrame({"player": ["x", "x", "y", "y"], "venue": ["A", "B", "A", "C"],
                       "Balls": [400.0, 400.0, 400.0, 400.0], "Impact": [80.0, 0.0, -40.0, 40.0]}
                      ).set_index(["player", "venue"])
    ov = pv.groupby(level="player")[["Balls", "Impact"]].sum()
    labels = pd.Series([1, 1, 2], index=["A", "B", "C"])
    sim = V.cluster_similarity(labels)
    assert sim.loc["A", "B"] == 1.0 and sim.loc["A", "C"] == 0.0
    sc = V.player_venue_scores(pv, ov, sim, kappa=100.0)
    assert set(sc["venue"]) == {"A", "B", "C"}
    # at A (pooled with B): x has 80 over 800 balls, y has -40 over 400 balls
    a = sc[sc["venue"] == "A"].set_index("player")
    assert a.loc["x", "eff_balls"] == 800.0 and a.loc["y", "eff_balls"] == 400.0
    top = V.venue_leaderboard(sc, "A", top=1, min_eff_balls=0)
    assert top.loc[0, "player"] == "x"


def test_venue_profile_has_hand_and_archetype_blocks(deliveries):
    s = build_snapshot(deliveries, "2019-01-01")
    groups = pd.Series({p: ("pinch" if p.endswith(("1", "2")) else "anchor")
                        for p in set(s.balls["batsman"])})
    prof = V.venue_profiles(s.balls, s.cutoff, s.venue_level, min_balls=200, batter_groups=groups)
    assert {"bat_RHB_pp", "batgrp_pinch", "batgrp_anchor", "imp_pace_death"} <= set(prof.columns)
    assert np.isfinite(prof.to_numpy()).all()


def test_cluster_pooling_runs_end_to_end(deliveries):
    players = sorted(set(deliveries["batsman"]))[:8]
    fr = auction_frame(2019, "2018-12-18", players)
    cfg = dict(SMALL, venue_pooling="cluster", venue_n_clusters=2)
    F, cols, _ = build_cape_features(fr, deliveries, cfg, verbose=False)
    assert np.isfinite(F.to_numpy()).all()
    known = F[fr["playerId"] != 999]
    assert (known["cape_venue_is_missing"] == 0).all()
