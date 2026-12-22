"""
Tests for what the valuation network is told about a player: who he is
(identity.py), his record (career_block.py), his role at the time (asof_tags.py)
and whether a useless column can leave the network (column_lasso.py).

Synthetic data only.  Run with:  python -m pytest tests/test_player_inputs.py
"""

import numpy as np
import pandas as pd
import pytest

from input_creation_2 import asof_tags as at
from input_creation_2.player_features.career_block import CareerBlock
from input_creation_2.player_features.identity import PlayerIdentityResolver
from input_creation_2.player_features.player_features import PlayerStatsAggregator
from input_creation_2.player_features.squad_index import PlayerActivity


# --- who he is ---------------------------------------------------------------

def _people(*rows):
    return pd.DataFrame(rows, columns=["person_id", "canonical_name"]).assign(
        name_variants=lambda d: d["canonical_name"], key_cricinfo=None)


def _roster(*rows):
    return pd.DataFrame(rows, columns=["playerId", "playerName", "country",
                                       "playsForTeam", "season_year"])


def _seen(person, year, competition="Indian Premier League", team="X"):
    return {"match_date": pd.Timestamp(year, 5, 1), "competition": competition,
            "batting_team": team, "striker_id": person, "bowling_team": "Y",
            "bowler_id": None}


def test_full_name_beats_an_initials_match_to_another_man():
    people = _people(("hiral", "H Patel"), ("harshal", "HV Patel"))
    roster = _roster((8175, "Harshal Patel", "India", None, 2018))
    names = pd.DataFrame({"person_id": ["hiral", "harshal"],
                          "display_name": ["Hiral Patel", "Harshal Patel"],
                          "method": "cricinfo_key"})
    wrong = PlayerIdentityResolver(people).resolve(roster)
    right = PlayerIdentityResolver(people, full_names=names).resolve(roster)
    assert wrong.loc[0, "person_id"] == "hiral"
    assert right.loc[0, "person_id"] == "harshal"


def test_names_that_were_themselves_guessed_are_not_used():
    people = _people(("hiral", "H Patel"))
    names = pd.DataFrame({"person_id": ["hiral"], "display_name": ["Harshal Patel"],
                          "method": ["name"]})
    r = PlayerIdentityResolver(people, full_names=names)
    assert "Harshal Patel" not in r._by_variant


def test_initials_do_not_reach_someone_long_retired():
    people = _people(("old", "A Singh"))
    roster = _roster((1, "Avinash Singh", "India", None, 2023))
    retired = PlayerActivity(pd.DataFrame([_seen("old", 2012)]))
    active = PlayerActivity(pd.DataFrame([_seen("old", 2022)]))
    assert pd.isna(PlayerIdentityResolver(people, activity=retired)
                   .resolve(roster).loc[0, "person_id"])
    assert (PlayerIdentityResolver(people, activity=active)
            .resolve(roster).loc[0, "person_id"] == "old")


def test_same_name_settled_by_country():
    people = _people(("ind", "Arjun Rao"), ("cze", "Arjun Rao"))
    act = PlayerActivity(pd.DataFrame([
        _seen("ind", 2024, "Syed Mushtaq Ali Trophy"),
        _seen("cze", 2024, "T20I", "Czech Republic")]))
    out = PlayerIdentityResolver(people, activity=act).resolve(
        _roster((1, "Arjun Rao", "India", None, 2025)))
    assert out.loc[0, "person_id"] == "ind"
    assert out.loc[0, "match_method"] == "exact+country"


def test_one_person_is_not_given_to_a_second_player_on_initials():
    people = _people(("vinay", "R Vinay Kumar"))
    names = pd.DataFrame({"person_id": ["vinay"], "display_name": ["Vinay Kumar"],
                          "method": ["cricinfo_key"]})
    out = PlayerIdentityResolver(people, full_names=names).resolve(_roster(
        (1, "Vinay Kumar", "India", None, 2018),
        (2, "V Kumar", "India", None, 2018))).set_index("playerId")
    assert out.loc[1, "person_id"] == "vinay"
    assert pd.isna(out.loc[2, "person_id"])


# --- his record --------------------------------------------------------------

def _balls(n, striker, bowler, runs, date, competition="Indian Premier League",
           match="m1", phase="middle", wicket_every=0):
    k = np.arange(n)
    out = (k % wicket_every == wicket_every - 1) if wicket_every else k < 0
    return pd.DataFrame({
        "match_id": match, "match_date": pd.Timestamp(date), "competition": competition,
        "innings": 1, "over": 8, "phase": phase, "striker_id": striker,
        "non_striker_id": "other", "bowler_id": bowler, "runs_batter": runs,
        "runs_conceded_bowler": runs, "ball_faced": True, "legal_ball": True,
        "wides": 0, "noballs": 0, "byes": 0, "legbyes": 0,
        "player_out_id": np.where(out, striker, None),
        "player_out_counts": out, "bowler_credited": out,
        "is_four": runs == 4, "is_six": runs == 6, "is_dot_batter": runs == 0,
    })


@pytest.fixture(scope="module")
def deliveries():
    return pd.concat([
        _balls(600, "bat", "bowl", 1, "2022-04-01", match="a", wicket_every=30),
        _balls(600, "bat", "bowl", 2, "2022-04-03", match="b", wicket_every=30),
        _balls(6, "new", "bowl", 6, "2022-04-05", match="c"),
        _balls(300, "bat", "bowl", 6, "2024-04-05", match="d"),
    ], ignore_index=True)


def _aggregators(d):
    return PlayerStatsAggregator(d), PlayerStatsAggregator(
        d, competitions=["Indian Premier League"])


def test_career_block_is_shrunk_and_never_undefined(deliveries):
    block = CareerBlock(*_aggregators(deliveries))
    bat, new, bowl, nobody = (block.row(p, "2023-01-01")
                              for p in ("bat", "new", "bowl", None))
    assert bat.keys() == new.keys() == bowl.keys() == nobody.keys()
    assert all(np.isfinite(v) for r in (bat, new, bowl, nobody) for v in r.values())
    league = nobody["bat_strike_rate"]
    # no record -> the league average, not 0
    assert league == pytest.approx(100 * (600 + 1200 + 36) / 1206)
    # six sixes: above average, nowhere near 600
    assert league < new["bat_strike_rate"] < 1.25 * league
    # 1,200 balls: close to his own 150
    assert bat["bat_strike_rate"] == pytest.approx(150, abs=1)
    # a batter who never bowled has an average economy, not the best one
    assert bat["bowl_economy"] == pytest.approx(nobody["bowl_economy"])
    assert bat["bowl_balls"] == 0 and bowl["bowl_balls"] == 1206


def test_career_block_only_sees_the_past(deliveries):
    past = deliveries[deliveries["match_date"] < "2023-01-01"]
    a = CareerBlock(*_aggregators(deliveries)).row("bat", "2023-01-01")
    b = CareerBlock(*_aggregators(past)).row("bat", "2023-01-01")
    assert a == pytest.approx(b)


def test_totals_are_carried_but_are_not_inputs(deliveries):
    """The war model reads bat_runs and the rest; a missing column would reach
    it as 0 runs from many balls."""
    from input_creation_2.auction_dataset_utils import PlayerFeatureContext

    ctx = object.__new__(PlayerFeatureContext)
    ctx.career_block = CareerBlock(*_aggregators(deliveries))
    ctx.person_by_player = {1: "bat", 2: "bowl"}
    f = ctx.features_for(pd.DataFrame({"playerId": [1, 2, 3]}), "2023-01-01")
    assert f.set_index("playerId").loc[1, ["bat_runs", "bat_balls"]].tolist() == [1800, 1200]
    assert f.set_index("playerId").loc[2, "bowl_wickets"] == 40
    inputs = ctx.feature_column_names(f)
    assert "bat_runs" not in inputs and "bat_strike_rate" in inputs


def test_career_block_groups(deliveries):
    al, ipl = _aggregators(deliveries)
    career = CareerBlock(al, groups=("career",)).row("bat", "2023-01-01")
    assert not any(c.startswith(("ipl_", "recent_")) for c in career)
    with pytest.raises(ValueError):
        CareerBlock(al, groups=("ipl",))
    with pytest.raises(ValueError):
        CareerBlock(al, ipl, groups=("carer",))


# --- his role at the time ----------------------------------------------------

def _opener_from_2020():
    """`late` opens and faces 40 balls a match, but only from 2020 on."""
    return pd.concat([
        _balls(40, "late", "b1", 2, f"202{y}-04-{m + 1:02d}", match=f"{y}{m}")
        for y in range(0, 3) for m in range(10)], ignore_index=True)


def test_tags_do_not_know_the_future():
    tagger = at.AsOfTags(_opener_from_2020())
    assert not tagger.for_players([7], {7: "late"}, "2020-01-01").loc[7, "opener"]
    assert tagger.for_players([7], {7: "late"}, "2023-01-01").loc[7, "opener"]


def test_tags_for_an_unmatched_player_are_empty():
    t = at.AsOfTags(_opener_from_2020()).for_players([1, 2], {1: "late"}, "2023-01-01")
    assert t.loc[1].any() and not t.loc[2].any()


def test_retag_table_changes_only_performance_tags():
    a = pd.DataFrame({"player_id": [7], "pace": [True], "opener": [True],
                      "finisher": [True]})
    out = at.retag_table(a, at.AsOfTags(_opener_from_2020()), {7: "late"}, "2020-01-01")
    assert bool(out.loc[0, "pace"]) and not out.loc[0, "opener"]
    assert a.loc[0, "opener"], "the caller's table must not be edited"


def test_retag_role_block_uses_each_rows_own_auction():
    rows = pd.DataFrame({"playerId": [7, 7], "auction_year": [2020, 2023]})
    role = pd.DataFrame({"opener": [1.0, 1.0], "pace": [0.0, 0.0], "n_tags": [9.0, 9.0]})
    out, cols = at.retag_role_block(
        role, list(role), rows, at.AsOfTags(_opener_from_2020()), {7: "late"},
        {2020: "2020-01-01", 2023: "2023-01-01"})
    assert cols == ["opener", "pace"]
    assert out["opener"].tolist() == [0.0, 1.0]


# --- dropping a column -------------------------------------------------------

def test_column_lasso_drops_noise_and_keeps_signal():
    torch = pytest.importorskip("torch")
    from valuation_model import column_lasso as cl
    from valuation_model.models import ValuationModel

    torch.manual_seed(0)
    model = ValuationModel(player_dim=5, num_role_features=3, num_teams=2,
                           team_state_dim=2, auction_state_dim=2, shared_effect=True)
    names = {"player": [f"p{i}" for i in range(5)], "role": ["r0", "r1", "r2"],
             "auction": ["t0", "t1", "a0", "a1"], "auction_state": ["a0", "a1"]}
    team = model.intrinsic.team_embedding.weight.detach().clone()
    assert cl.dropped_columns(model, names) == {"player": [], "role": [], "auction": []}

    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    cl.attach_column_lasso(opt, model, 1.0)
    x = torch.randn(256, 5)
    zeros = lambda k: torch.zeros(256, k)
    for _ in range(300):
        opt.zero_grad()
        out = model(x, zeros(3), torch.zeros(256, dtype=torch.long), zeros(2), zeros(2),
                    lot_index=torch.arange(256))
        ((out["mu"].reshape(-1) - 2 * x[:, 0]) ** 2).mean().backward()
        opt.step()
    norms = cl.column_norms(model, names)["player"]
    assert norms["p0"] > 0.1
    assert max(norms[f"p{i}"] for i in range(1, 5)) < 0.1 * norms["p0"]
    assert set(cl.dropped_columns(model, names)["role"]) == {"r0", "r1", "r2"}
    # the team embedding is not an input column
    assert (model.intrinsic.team_embedding.weight - team).abs().max() < 1.0


def test_team_shrink_needs_steady_evidence():
    torch = pytest.importorskip("torch")
    from valuation_model.models import ValuationModel
    from valuation_model.team_shrink import attach_team_shrink, start_teams_equal

    def gap(strength):
        torch.manual_seed(0)
        m = ValuationModel(player_dim=2, num_role_features=1, num_teams=2,
                           team_state_dim=1, auction_state_dim=1)
        start_teams_equal(m)
        w = m.intrinsic.team_embedding.weight
        assert w.abs().max() == 0
        opt = torch.optim.Adam(m.parameters(), lr=0.01)
        attach_team_shrink(opt, m, strength)
        x, team = torch.randn(64, 2), torch.arange(64) % 2
        for _ in range(100):
            opt.zero_grad()
            mu = m(x, torch.zeros(64, 1), team, torch.zeros(64, 1),
                   torch.zeros(64, 1))["mu"].reshape(-1)
            ((mu - 4 - 0.5 * team) ** 2).mean().backward()
            opt.step()
        return (w[1] - w[0]).norm().item()

    free, held = gap(0), gap(20)
    assert free > 0 and held < 0.5 * free


def test_frozen_weights_are_not_shrunk():
    torch = pytest.importorskip("torch")
    from valuation_model.column_lasso import attach_column_lasso
    from valuation_model.models import ValuationModel
    from valuation_model.team_shrink import attach_team_shrink

    m = ValuationModel(player_dim=2, num_role_features=1, num_teams=2,
                       team_state_dim=1, auction_state_dim=1)
    for p in m.intrinsic.parameters():
        p.requires_grad_(False)
    before = {k: v.clone() for k, v in m.intrinsic.state_dict().items()}
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.01)
    attach_team_shrink(opt, m, 10)
    attach_column_lasso(opt, m, 1)
    x = torch.randn(8, 2)
    m(x, torch.zeros(8, 1), torch.arange(8) % 2, torch.ones(8, 1),
      torch.ones(8, 1))["mu_effective"].sum().backward()
    opt.step()
    assert all(torch.equal(v, before[k]) for k, v in m.intrinsic.state_dict().items())


def test_column_lasso_off_changes_nothing():
    torch = pytest.importorskip("torch")
    from valuation_model.column_lasso import attach_column_lasso
    lin = torch.nn.Linear(2, 2)
    assert attach_column_lasso(torch.optim.Adam(lin.parameters()), None, 0) is None
    with pytest.raises(ValueError):
        attach_column_lasso(torch.optim.Adam(lin.parameters()), None, -1)
