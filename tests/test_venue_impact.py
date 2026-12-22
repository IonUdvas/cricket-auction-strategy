"""
Tests for input_creation_2/venue_impact.py, on synthetic data.

Torch-free and data-free. Run with:

    python -m tests.test_venue_impact
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd

from input_creation_2 import venue_impact as vi

CHEPAUK = "MA Chidambaram Stadium, Chepauk, Chennai"
WANKHEDE = "Wankhede Stadium, Mumbai"
MOHALI = "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh"
DHARAMSALA = "Himachal Pradesh Cricket Association Stadium, Dharamsala"

HOMES = {
    "CSK": [{"from": 2018, "grounds": {"chidambaram": 1}}],
    "MI": [{"from": 2018, "grounds": {"wankhede": 1}}],
    "PBKS": [{"from": 2018, "to": 2023, "grounds": {"is bindra": 1}},
             {"from": 2024, "grounds": {"yadavindra|is bindra": 5,
                                        "himachal pradesh cricket association": 2}}],
}


def _impact():
    rows = []
    for year, cutoff in ((2024, "2023-12-19"), (2025, "2024-11-24")):
        for venue, spin_gain in ((CHEPAUK, 0.20), (WANKHEDE, -0.05),
                                 (MOHALI, 0.0), (DHARAMSALA, -0.10)):
            # a spinner, who bowls only
            rows.append((year, cutoff, "bowl", "Spinner One", venue, 0.30,
                         0.30 + spin_gain, 0.30 + spin_gain + 0.02, 0.28, spin_gain))
            # a batter, who bats only
            rows.append((year, cutoff, "bat", "Batter Two", venue,
                         0.40, 0.40, 0.45, 0.38, 0.0))
    return pd.DataFrame(rows, columns=["auction_year", "cutoff", "role", "player",
                                       "venue", "overall", "score", "expected",
                                       "rating", "fit"])


def _frame():
    return pd.DataFrame({
        "playerId": [1, 1, 1, 2, 2, 3],
        "playerName": ["S One", "S One", "S One", "Batter Two", "Batter Two", "Nobody"],
        "team": ["CSK", "MI", "PBKS", "CSK", "XYZ", "CSK"],
        "auction_year": [2024, 2024, 2024, 2025, 2025, 2024],
    })


def test_home_weights_alternatives_and_renormalising():
    venues = [CHEPAUK, MOHALI, DHARAMSALA]
    # Mullanpur absent -> Mohali stands in at 5/7, Dharamsala 2/7
    w = vi.home_weights(HOMES, "PBKS", 2024, venues)
    assert np.isclose(w[MOHALI], 5 / 7) and np.isclose(w[DHARAMSALA], 2 / 7)
    # a ground with no stand-in and no data is dropped, the rest renormalised
    w = vi.home_weights(HOMES, "PBKS", 2024, [CHEPAUK, DHARAMSALA])
    assert w == {DHARAMSALA: 1.0}
    # no spell / unknown team -> {}
    assert vi.home_weights(HOMES, "CSK", 2017, venues) == {}
    assert vi.home_weights(HOMES, "XYZ", 2024, venues) == {}


def test_home_weights_rejects_ambiguous_substring():
    try:
        vi.home_weights({"T": [{"from": 2018, "grounds": {"stadium": 1}}]},
                        "T", 2024, [CHEPAUK, WANKHEDE])
    except ValueError:
        return
    raise AssertionError("a substring matching two venues must raise")


def test_shipped_home_grounds_resolve_one_venue_each():
    homes = vi.load_home_grounds()
    venues = [CHEPAUK, WANKHEDE, MOHALI, DHARAMSALA,
              "Arun Jaitley Stadium, Delhi",
              "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam",
              "Narendra Modi Stadium, Ahmedabad", "Eden Gardens, Kolkata",
              "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow",
              "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur",
              "M Chinnaswamy Stadium, Bengaluru", "Sawai Mansingh Stadium, Jaipur",
              "Barsapara Cricket Stadium, Guwahati",
              "Rajiv Gandhi International Stadium, Uppal, Hyderabad",
              "Rajiv Gandhi International Cricket Stadium, Dehradun",
              "Brabourne Stadium, Mumbai", "Dr DY Patil Sports Academy, Mumbai"]
    for team in homes:
        for season in range(2018, 2027):
            w = vi.home_weights(homes, team, season, venues)
            if season >= 2022 or team not in ("GT", "LSG"):
                assert w, (team, season)
                assert np.isclose(sum(w.values()), 1.0)
    assert vi.home_weights(homes, "CSK", 2025, venues) == {CHEPAUK: 1.0}
    assert set(vi.home_weights(homes, "PBKS", 2025, venues)) == {
        "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur", DHARAMSALA}


def test_features_home_fit_fallback_and_flags():
    impact = _impact()
    f = _frame()
    names = pd.Series(["Spinner One"] * 3 + ["Batter Two"] * 2 + [None], index=f.index)
    out = vi.build_features(f, impact, names, HOMES)

    assert list(out.columns) == vi.feature_columns()
    # the spinner is worth more to CSK (Chepauk) than to MI (Wankhede)
    assert np.isclose(out.loc[0, "venue_bowl_impact_home"], 0.48)
    assert np.isclose(out.loc[1, "venue_bowl_impact_home"], 0.23)
    assert out.loc[0, "venue_bowl_fit_home"] > out.loc[1, "venue_bowl_fit_home"]
    # PBKS 2024: Mohali 5/7 standing in for Mullanpur, Dharamsala 2/7
    want = (5 * 0.28 + 2 * 0.18) / 7
    assert np.isclose(out.loc[2, "venue_bowl_impact_home"], want)
    # spinner has no batting rows
    assert (out.loc[0:2, "venue_bat_is_missing"] == 1).all()
    assert (out.loc[0:2, "venue_bat_impact_home"] == 0).all()
    assert (out.loc[0:2, "venue_bowl_is_missing"] == 0).all()
    # batter, CSK 2025
    assert np.isclose(out.loc[3, "venue_bat_impact_home"], 0.38)
    assert np.isclose(out.loc[3, "venue_bat_fit_home"], 0.0)
    # unknown team: present in the feed, no home -> rating, fit 0, not missing
    assert np.isclose(out.loc[4, "venue_bat_impact_home"], 0.38)
    assert out.loc[4, "venue_bat_fit_home"] == 0 and out.loc[4, "venue_bat_is_missing"] == 0
    # unresolved player: zeros, both flags
    assert (out.loc[5, ["venue_bat_is_missing", "venue_bowl_is_missing"]] == 1).all()
    assert (out.loc[5, ["venue_bat_impact_home", "venue_bowl_impact_home"]] == 0).all()


def test_columns_fixed_when_nobody_resolves():
    f = _frame()
    out = vi.build_features(f, _impact(), pd.Series([None] * len(f), index=f.index), HOMES)
    assert list(out.columns) == vi.feature_columns()
    assert (out[["venue_bat_is_missing", "venue_bowl_is_missing"]] == 1).all().all()


def test_cutoff_guard():
    impact = _impact()
    vi.check_cutoffs(impact, {2024: "2023-12-19", 2025: "2024-11-24"}, [2024, 2025])
    vi.check_cutoffs(impact, {2024: "2024-01-05", 2025: "2024-11-24"}, [2024])  # stale: warns
    for dates, years in (({2024: "2023-12-01", 2025: "2024-11-24"}, [2024]),  # feed later
                         ({2026: "2025-12-16"}, [2026])):                     # year absent
        try:
            vi.check_cutoffs(impact, dates, years)
        except ValueError:
            continue
        raise AssertionError(f"must raise for {dates} {years}")


def _deliveries(person, date, balls):
    """balls: list of (striker, bowler, runs, wide, wicket)."""
    return pd.DataFrame({
        "match_date": pd.Timestamp(date), "striker_id": [b[0] for b in balls],
        "bowler_id": [b[1] for b in balls], "runs_batter": [b[2] for b in balls],
        "is_wide": [b[3] for b in balls], "is_wicket": [b[4] for b in balls],
        "is_super_over": False,
    })


def test_bridge_matches_by_lines_and_refuses_ambiguity():
    # two matches; p1 bats, p2 bowls, p3 bowls the same lines as p2 once only
    d = pd.concat([
        _deliveries(None, "2024-04-01", [("p1", "p2", 4, False, False), ("p1", "p2", 1, False, False),
                                         ("p1", "p2", 0, True, False), ("p9", "p2", 0, False, True)]),
        _deliveries(None, "2024-04-05", [("p1", "p2", 6, False, False), ("p1", "p2", 0, False, True)]),
    ], ignore_index=True)
    cs = vi.cricsheet_match_lines(d, {"p1", "p2"})
    # p1 faced 2 balls on 04-01 (the wide does not count) for 5 runs
    r = cs[(cs.player == "p1") & (cs.date == "2024-04-01")].iloc[0]
    assert (r.runs, r.faced) == (5, 2)

    cape = pd.DataFrame([
        ("Batter One", "2024-04-01", 5, 2, 0, 0, 0),
        ("Batter One", "2024-04-05", 6, 2, 0, 0, 0),
        ("Bowler Two", "2024-04-01", 0, 0, 3, 5, 1),
        ("Bowler Two", "2024-04-05", 0, 0, 2, 6, 1),
    ], columns=["player", "date", "runs", "faced", "bowled", "conceded", "wkts"])
    b = vi.bridge(cape, cs).set_index("person_id")
    assert b.loc["p1", "cape_name"] == "Batter One" and b.loc["p1", "status"] == "matched"
    assert b.loc["p2", "cape_name"] == "Bowler Two"

    # one line under a second name -> ambiguous, not guessed
    twin = cape[cape.player == "Bowler Two"].assign(player="Bowler Twin")
    b = vi.bridge(pd.concat([cape, twin]), cs).set_index("person_id")
    assert pd.isna(b.loc["p2", "cape_name"]) and b.loc["p2", "status"] == "ambiguous"


def test_resolve_names_bridge_then_exact_name():
    f = _frame()
    names, rep = vi.resolve_names(f, {1: "p1"}, {"p1": "Spinner One"},
                                  ["Spinner One", "Batter Two"])
    assert list(names[:5]) == ["Spinner One"] * 3 + ["Batter Two"] * 2 and pd.isna(names[5])
    assert (rep["via_bridge"], rep["via_name"], rep["unmatched"]) == (1, 1, 1)


def test_attach_end_to_end_keeps_attrs_and_splits():
    impact = _impact().assign(edge=0.0)
    cape = pd.DataFrame([("Spinner One", "2024-04-01", 0, 0, 3, 5, 1),
                         ("Spinner One", "2024-04-05", 0, 0, 2, 6, 1)],
                        columns=["player", "date", "runs", "faced", "bowled", "conceded", "wkts"])
    d = pd.concat([
        _deliveries(None, "2024-04-01", [("x", "p1", 4, False, False), ("x", "p1", 1, False, False),
                                         ("x", "p1", 0, True, False), ("y", "p1", 0, False, True)]),
        _deliveries(None, "2024-04-05", [("x", "p1", 6, False, False), ("x", "p1", 0, False, True)]),
    ], ignore_index=True)
    with tempfile.TemporaryDirectory() as tmp:
        impact.to_parquet(os.path.join(tmp, "player_venue_impact.parquet"))
        cape.to_parquet(os.path.join(tmp, "cape_match_lines.parquet"))
        with open(os.path.join(tmp, "manifest.json"), "w") as fh:
            json.dump({"built": "test"}, fh)
        f = _frame()
        train, val = f.iloc[:3].copy(), f.iloc[3:].copy()
        for g in (train, val):
            g.attrs["player_feature_columns"] = ["bat_runs"]
        (tr, va), rep = vi.attach_venue_impact(
            [train, val], tmp, d, {1: "p1"},
            {2024: "2023-12-19", 2025: "2024-11-24"}, home_grounds=None, verbose=False)
        hv = vi.HomeVenueFeatures.for_frame(tr, tmp)
    assert rep["names"]["via_bridge"] == 1
    assert len(tr) == 3 and len(va) == 3
    for g in (tr, va):
        assert g.attrs["player_feature_columns"] == ["bat_runs"] + vi.feature_columns()
        assert g.attrs["cape_names"] == {1: "Spinner One", 2: "Batter Two"}
    # shipped yaml: CSK -> Chepauk
    assert np.isclose(tr.loc[0, "venue_bowl_impact_home"], 0.48)

    # changing the home grounds afterwards moves only that team's rows
    pd.testing.assert_frame_equal(hv.features(tr), tr[vi.feature_columns()])
    after = hv.features(tr, {"CSK": {"wankhede": 1}})
    assert np.isclose(after.loc[0, "venue_bowl_impact_home"], 0.23)
    pd.testing.assert_frame_equal(after[1:], tr[vi.feature_columns()][1:])


def test_same_ground_effect_for_everyone_does_not_reach_the_input():
    # Two grounds, one much better for batting; `expected` carries that, the
    # rating does not, so a batter with no special fit is equal at both.
    imp = pd.DataFrame([
        (2024, "bat", "Batter Two", CHEPAUK, 0.40, 0.40, 0.10, 0.38, 0.0),
        (2024, "bat", "Batter Two", WANKHEDE, 0.40, 0.40, 0.90, 0.38, 0.0),
    ], columns=["auction_year", "role", "player", "venue", "overall", "score",
                "expected", "rating", "fit"])
    f = pd.DataFrame({"playerId": [2, 2], "team": ["CSK", "MI"],
                      "auction_year": [2024, 2024]})
    names = pd.Series(["Batter Two"] * 2)
    new = vi.build_features(f, imp, names, HOMES)["venue_bat_impact_home"]
    old = vi.build_features(f, imp, names, HOMES, basis="expected")["venue_bat_impact_home"]
    assert np.isclose(new[0], new[1]) and np.isclose(old[1] - old[0], 0.8)
    try:
        vi.build_features(f, imp, names, HOMES, basis="score")
    except ValueError:
        return
    raise AssertionError("an unknown basis must raise")


def test_change_home_grounds():
    venues = [CHEPAUK, WANKHEDE, MOHALI, DHARAMSALA]
    # every season
    h = vi.change_home_grounds(HOMES, {"CSK": {"wankhede": 1}})
    assert vi.home_weights(h, "CSK", 2024, venues) == {WANKHEDE: 1.0}
    assert vi.home_weights(HOMES, "CSK", 2024, venues) == {CHEPAUK: 1.0}   # untouched
    # one season only
    h = vi.change_home_grounds(HOMES, {"CSK": {2025: {"wankhede": 3, "chidambaram": 1}}})
    assert vi.home_weights(h, "CSK", 2024, venues) == {CHEPAUK: 1.0}
    assert vi.home_weights(h, "CSK", 2025, venues) == {WANKHEDE: 0.75, CHEPAUK: 0.25}
    # a new team
    h = vi.change_home_grounds(HOMES, {"NEW": {"himachal pradesh cricket": 1}})
    assert vi.home_weights(h, "NEW", 2030, venues) == {DHARAMSALA: 1.0}


def test_a_ground_that_is_not_in_the_feed_is_refused_not_ignored():
    hv = vi.HomeVenueFeatures(_impact(), {1: "Spinner One"}, HOMES)
    # a season that is not in the frame is not checked
    hv.features(_frame(), {"CSK": {2030: {"atlantis": 1}}})
    try:
        hv.features(_frame(), {"CSK": {2024: {"wankhede": 1, "atlantis": 1}}})
    except ValueError as err:
        assert "atlantis" in str(err)
        return
    raise AssertionError("must raise")


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"ok  {name}")
    print(f"{n} passed")
