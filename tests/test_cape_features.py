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
from input_creation_2.cape_features import venue_model as VM  # noqa: E402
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
                    spin_help = 1.0 if (ground.startswith("Eden") and "spin" in btype[bowler].lower()) else 0.0
                    runs = int(rng.choice([0, 1, 2, 4, 6], p=[0.38, 0.35, 0.08, 0.13, 0.06]))
                    out = rng.random() < (0.045 + 0.08 * spin_help)
                    rows.append({
                        "match_uid": f"m{m}", "innings": inn, "over": over, "ball": ball,
                        "match_date": date, "batsman": order[min(striker, 10)], "bowler": bowler,
                        "dismissed_player": order[min(striker, 10)] if out else np.nan,
                        "runs_off_bat": 0 if out else runs, "is_legal_ball": True,
                        "is_wicket": bool(out), "wickets_fallen": wk, "phase": _phase(over),
                        "bowler_type_grp": btype[bowler], "ground": ground,
                        "competition": "Indian Premier League", "batting_team": bat,
                        "bowling_team": bowl, "batsman_hand": "Left" if order[min(striker, 10)].endswith(("1", "3", "5")) else "Right", "bowler_hand": "Right",
                    })
                    if out:
                        wk += 1
                        striker += 1
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def deliveries():
    return synthetic_deliveries()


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


def test_gaussian_mixture_separates_obvious_groups():
    rng = np.random.default_rng(0)
    z = np.vstack([rng.normal(-4, 1, (50, 2)), rng.normal(4, 1, (50, 2))])
    r, *_ = P.gaussian_mixture(z, 2, seed=0)
    lab = r.argmax(1)
    assert len(set(lab[:50])) == 1 and len(set(lab[50:])) == 1 and lab[0] != lab[-1]


def test_snapshot_ignores_future_matches(deliveries):
    s = build_snapshot(deliveries, "2018-06-01", keep_balls=True)
    assert s.balls["match_date"].max() < pd.Timestamp("2018-06-01")
    # renamed ground merged in the profile key
    assert "Feroz Shah Kotla, Delhi" in set(s.balls["ground"])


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


CFG = {"venue_min_balls": 200, "cluster_min_balls": 200, "n_clusters": 2}


@pytest.fixture(scope="module")
def snap(deliveries):
    return build_snapshot(deliveries, "2019-06-01")


@pytest.fixture(scope="module")
def model(snap):
    return VM.VenueImpactModel.from_balls(snap.balls, snap.cutoff, snap.venue_level, CFG,
                                          fit_weights=False)


def test_character_clusters_on_obvious_groups():
    rng = np.random.default_rng(1)
    idx = [f"v{i}" for i in range(12)]
    char = pd.DataFrame({"spin_adv": np.r_[rng.normal(0.05, 0.002, 6), rng.normal(-0.05, 0.002, 6)],
                         "seam_pp": rng.normal(0, 0.002, 12)}, index=idx)
    nb = pd.Series(10000.0, index=idx)
    nb["v11"] = 100.0  # not core: assigned to the nearest centre
    labels, z, centres = VM.character_clusters(char, nb, k=2, min_balls=5000)
    assert labels.loc["v0":"v5", "cluster"].nunique() == 1
    assert labels.loc["v6":"v11", "cluster"].nunique() == 1
    assert labels.loc["v0", "cluster"] != labels.loc["v6", "cluster"]
    assert not labels.loc["v11", "core"] and labels.loc["v10", "core"]


def test_spin_friendly_ground_is_detected(model):
    # the synthetic data gives spinners extra wickets at Eden Gardens only
    ch = model.character["spin_adv"]
    assert ch.idxmax() == "Eden Gardens, Kolkata"
    assert set(model.labels["cluster"]) <= {1, 2}


def test_score_is_overall_plus_parts(model):
    t = model.table("bowl")
    assert len(t) and np.isfinite(t[["score", "overall", "type_effect", "personal"]].to_numpy()).all()
    pd.testing.assert_series_equal(t["score"], t["overall"] + t["type_effect"] + t["personal"],
                                   check_names=False)
    # same cluster -> same score for a player
    one = t[t["player"] == t["player"].iloc[0]]
    assert (one.groupby("cluster")["score"].nunique() == 1).all()
    lb = model.leaderboard("Eden Gardens, Kolkata", "bowl", top=3, min_balls=1)
    assert len(lb) == 3 and lb["score"].is_monotonic_decreasing
    sim = model.similar_venues("Eden Gardens, Kolkata", min_balls=0)
    assert "Eden Gardens, Kolkata" not in sim.index


def test_venue_model_is_leak_free(deliveries, model):
    """Deleting every match on/after the cutoff changes nothing."""
    past = deliveries[deliveries["match_date"] < pd.Timestamp("2019-06-01")]
    s2 = build_snapshot(past, "2019-06-01")
    m2 = VM.VenueImpactModel.from_balls(s2.balls, s2.cutoff, s2.venue_level, CFG, fit_weights=False)
    for role in ("bat", "bowl"):
        pd.testing.assert_frame_equal(model.table(role), m2.table(role))


def test_calibration_returns_weights_in_range(snap):
    r = VM.calibrate(snap.balls, "2018-01-01", snap.venue_level,
                     CFG)
    for role in ("bat", "bowl"):
        assert 0.0 <= r[role]["lambda"] <= 1.0 and 0.0 <= r[role]["mu"] <= 1.0


def test_save_and_load(model, tmp_path):
    model.save(str(tmp_path))
    m2 = VM.VenueImpactModel.load(str(tmp_path / f"venue_model_{model.cutoff}.pkl"))
    pd.testing.assert_frame_equal(model.table("bat"), m2.table("bat"))
    assert (tmp_path / f"venue_clusters_{model.cutoff}.csv").exists()



def test_period_model_splits_grounds_and_resolves_latest(snap):
    m = VM.VenueImpactModel.from_balls(snap.balls, snap.cutoff, snap.venue_level,
                                       {**CFG, "era_years": 1}, fit_weights=False)
    assert any("[" in k for k in m.labels.index)
    k = m.key("Eden Gardens, Kolkata")
    assert k.startswith("Eden Gardens, Kolkata [") and k.endswith("2018]")
    assert len(m.periods("Eden Gardens, Kolkata")) >= 2
    t = m.table("bat")
    assert set(t["venue"]) <= set(m.current) and np.isfinite(t["score"]).all()


def test_trait_stability_shape(snap):
    st = VM.trait_stability(snap.balls, "2017-01-01", snap.cutoff, min_balls=100, cfg=CFG)
    assert "spin_adv" in st.index and (st["venues"] >= 2).all()
