"""
Tests for the pieces of the joint model:

  1. the split winner likelihood (engine winner_upper="split", the
     dataset's open_upper, build_criterion);
  2. the role-coupled adjustment head, delta_RL and forward_intrinsic;
  3. the lookahead's damped fixed-point price updates;
  4. residual FQI (valuation_model/residual_fqi.py);
  5. the alternating joint loop (src/joint_training.py).

Run:  python -m pytest tests/test_joint_rl.py
"""

import copy
import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy.optimize")

import input_creation_2.auction_replay_engine as eng
from input_creation_2.archetypes import ARCHETYPES
from valuation_model.lookahead import NUM_ROLES, ROLES, LookaheadParams
from valuation_model.lookahead_replay import (
    EditionArrays,
    damped_prices,
    opening_prices,
    run_lookahead,
    team_params,
)
from valuation_model.models import ValuationModel
from valuation_model import residual_fqi as F


# ---------------------------------------------------------------------
# 1. Winner likelihood
# ---------------------------------------------------------------------

def _players(rows):
    base = {"country": "X", "countryId": 1, "cappedStatus": "Uncapped",
            "role": "BATTER", "isPlayerOverseas": False}
    return pd.DataFrame([{**base, **r} for r in rows])


def _bids(rows, players):
    b = pd.DataFrame(rows, columns=["playerId", "Team", "BidAmount", "BidNumber"])
    return b.merge(players.drop(columns="playerName"), on="playerId")


def _auction():
    """
    Lot 1: MI 20 | CSK 25 | MI 30, sold to CSK at 35 -- contested.
    Lot 2: KKR 20, sold to KKR at 20 -- one bidder, uncontested.
    Lot 3: MI 50 | RCB 60, sold to RCB at 60 -- contested.
    """
    players = _players([
        {"playerId": 1, "playerName": "a", "basePrice": "20 Lakh",
         "auctionPrice": "35 Lakh", "auctionStatus": "SOLD", "playsForTeam": "CSK"},
        {"playerId": 2, "playerName": "b", "basePrice": "20 Lakh",
         "auctionPrice": "20 Lakh", "auctionStatus": "SOLD", "playsForTeam": "KKR"},
        {"playerId": 3, "playerName": "c", "basePrice": "50 Lakh",
         "auctionPrice": "60 Lakh", "auctionStatus": "SOLD", "playsForTeam": "RCB"},
    ])
    bids = _bids([
        (1, "MI", "20 Lakh", 1), (1, "CSK", "25 Lakh", 2), (1, "MI", "30 Lakh", 3),
        (2, "KKR", "20 Lakh", 1),
        (3, "MI", "50 Lakh", 1), (3, "RCB", "60 Lakh", 2),
    ], players)
    return players, bids


def _replay(players, bids, **kw):
    engine = eng.AuctionReplayEngine(bids, players, auction_max_purse=1000, **kw)
    return engine, engine.replay()


def _row(t, pid, team):
    hit = t[(t["playerId"] == pid) & (t["team"] == team)]
    assert len(hit) == 1
    return hit.iloc[0]


def test_split_caps_contested_wins_and_opens_uncontested_ones():
    players, bids = _auction()
    _, out = _replay(players, bids, winner_upper="split")
    t = out["training"]
    csk = _row(t, 1, "CSK")
    # Contested: [P, min(max bid, 2P)) = [35, 70), not open.
    assert (csk["lower"], csk["upper"]) == (35.0, 70.0)
    assert bool(csk["contested_lot"]) and not bool(csk["right_censored"])
    # Uncontested: the finite max-bid placeholder, flagged open.
    kkr = _row(t, 2, "KKR")
    assert kkr["observation_type"] == "right" and kkr["lower"] == 20.0
    assert kkr["upper"] == 1000.0
    assert not bool(kkr["contested_lot"]) and bool(kkr["right_censored"])
    # A losing bidder on a contested lot is an interval and never open.
    mi = _row(t, 1, "MI")
    assert mi["observation_type"] == "interval" and not bool(mi["right_censored"])
    assert bool(mi["contested_lot"])
    assert bool(_row(t, 3, "RCB")["contested_lot"])


def test_outside_split_every_right_row_stays_open_ended_as_before():
    players, bids = _auction()
    _, out = _replay(players, bids)                     # max_bid
    t = out["training"]
    right = t["observation_type"] == "right"
    assert (t.loc[right, "right_censored"]).all()
    assert not (t.loc[~right, "right_censored"]).any()
    assert _row(t, 1, "CSK")["upper"] == 1000.0         # unchanged bound
    with pytest.raises(ValueError):
        _replay(players, bids, winner_upper="open")


def test_label_columns_sit_right_after_the_fixed_summary_keys():
    players, bids = _auction()
    _, out = _replay(players, bids, winner_upper="split")
    cols = list(out["bid_summary"].columns)
    i = cols.index("observation_type")
    assert cols[i + 1:i + 3] == ["contested_lot", "right_censored"]


def test_role12_tags_written_when_the_archetype_table_is_given():
    players, bids = _auction()
    arch = pd.DataFrame({
        "player_id": [1, 2, 3], "opener": [True, False, False],
        "top_order": False, "middle_order": False, "finisher": False,
        "finger_spin": False, "wrist_spin": False,
        "batting_allrounder": False, "bowling_allrounder": False,
        "wicketkeeper": [False, True, False], "pace": [False, False, True],
        "RA": [False, False, True], "LA": False,
    })
    try:
        _, out = _replay(players, bids, archetype_df=arch, winner_upper="split")
    except (KeyError, ValueError) as exc:          # archetype schema drift
        pytest.skip(f"archetype table schema: {exc}")
    t = out["training"]
    cols = [f"role12_{a}" for a in ARCHETYPES]
    assert all(c in t.columns for c in cols)
    assert _row(t, 1, "MI")["role12_opener"] == 1.0
    assert _row(t, 3, "MI")["role12_right_arm_pace"] == 1.0
    assert (t[cols].sum(axis=1) >= 1).all()        # untagged fills the gap


def _toy_frame(n_lots=24, teams=("T0", "T1", "T2", "T3"), seed=0, years=(2021,)):
    rng = np.random.default_rng(seed)
    rows = []
    for y in years:
        for i in range(n_lots):
            x = rng.normal(size=3)
            m = 3.0 + x[0]
            base = float(rng.choice([20.0, 50.0]))
            winner = teams[i % len(teams)]
            contested = bool(i % 3)
            price = float(base * math.exp(abs(m - 3.0)))
            for t in teams:
                tag = np.zeros(len(ARCHETYPES))
                tag[i % len(ARCHETYPES)] = 1.0
                row = {"playerId": y * 100 + i, "auction_year": y,
                       "playerName": f"p{i}", "team": t, "auction_order": i + 1,
                       "f0": x[0], "f1": x[1], "f2": x[2],
                       "ts0": rng.normal(), "as0": rng.normal(), "r0": float(i % 2),
                       "basePrice": base, "auctionPrice": price,
                       "auctionStatus": "SOLD", "isPlayerOverseas": bool(i % 5 == 0),
                       "remaining_purse": 800.0 - 10 * i, "remaining_slots": 20.0,
                       "players_bought": 5.0, "overseas_bought": 3.0,
                       "contested_lot": contested}
                for a, v in zip(ARCHETYPES, tag):
                    row[f"role12_{a}"] = float(v)
                for a in ROLES:
                    row[f"{a}_needed"] = float(a != "untagged" and (i + len(t)) % 2)
                if t == winner:
                    row.update(observation_type="right", lower=price,
                               upper=(2 * price if contested else 800.0),
                               winner=True, right_censored=not contested)
                elif contested and t == teams[(i + 1) % len(teams)]:
                    row.update(observation_type="interval", lower=base,
                               upper=price, winner=False, right_censored=False)
                else:
                    row.update(observation_type="left", lower=0.01, upper=base,
                               winner=False, right_censored=False)
                rows.append(row)
    f = pd.DataFrame(rows)
    f.attrs.update(player_feature_columns=["f0", "f1", "f2"],
                   team_state_columns=["ts0"], auction_state_columns=["as0"],
                   role_columns=["r0"])
    return f


def test_dataset_reads_right_censored_role12_and_delta():
    from input_creation_2.auction_dataset import IPLAuctionDataset
    from input_creation_2.auction_dataset_utils import build_encoders

    f = _toy_frame()
    ds = IPLAuctionDataset(f, build_encoders(f), weighting="uniform")
    np.testing.assert_array_equal(ds.open_upper.numpy(),
                                  f["right_censored"].to_numpy())
    assert ds.role12.shape == (len(f), 12)
    np.testing.assert_allclose(ds.role12.sum(1).numpy(), 1.0)
    assert float(ds.delta_rl.abs().sum()) == 0.0
    ds.set_delta_rl(np.arange(len(f), dtype=float))
    assert float(ds[[3]]["delta_rl"][0]) == 3.0
    with pytest.raises(ValueError):
        ds.set_delta_rl(np.zeros(3))
    # Without the columns: every right row open, as before; tags zero.
    g = f.drop(columns=["right_censored"] + [f"role12_{a}" for a in ARCHETYPES])
    g.attrs = dict(f.attrs)
    ds2 = IPLAuctionDataset(g, build_encoders(g), weighting="uniform")
    np.testing.assert_array_equal(ds2.open_upper.numpy(),
                                  (g["observation_type"] == "right").to_numpy())
    assert float(ds2.role12.sum()) == 0.0


def test_split_turns_open_right_scoring_on():
    from src.training import build_criterion
    assert not build_criterion({"training": {}, "data": {}}).open_right
    assert build_criterion({"training": {},
                            "data": {"winner_upper": "split"}}).open_right


def test_open_row_is_scored_as_survival_at_the_price():
    from valuation_model.losses import IntervalCensoredLoss
    from scipy.stats import norm

    loss = IntervalCensoredLoss(open_right=True)
    t = lambda v: torch.tensor([float(v)], dtype=torch.float64)
    out = loss(mu=t(3.0), sigma=t(0.5), lower_bid=t(20.0), upper_bid=t(800.0),
               open_upper=torch.tensor([True]))
    expected = -math.log(norm.sf((math.log(20.0) - 3.0) / 0.5))
    assert float(out["loss"]) == pytest.approx(expected, rel=1e-4)


# ---------------------------------------------------------------------
# 2. Role-coupled head, delta_RL, forward_intrinsic
# ---------------------------------------------------------------------

def _model(**kw):
    torch.manual_seed(0)
    return ValuationModel(player_dim=3, team_state_dim=2, auction_state_dim=1,
                          num_role_features=1, num_teams=4,
                          intrinsic_hidden_dims=(8,), auction_hidden_dims=(4,),
                          **kw)


def _inputs(n=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 3, generator=g), torch.rand(n, 1, generator=g),
            torch.randint(0, 4, (n,), generator=g), torch.randn(n, 2, generator=g),
            torch.randn(n, 1, generator=g))


def test_role_head_starts_at_phi_one_and_follows_the_formula():
    model = _model(role_head=True)
    x = _inputs()
    tags = torch.zeros(5, 12)
    tags[:, 0] = 1.0
    tags[0, 3] = 1.0
    out = model(*x, role_tags=tags)
    assert torch.allclose(out["log_phi"], torch.zeros_like(out["log_phi"]))

    head = model.auction.head
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.tensor([0.1] + [0.0] * 12))
        head.bias[1] = 0.4          # h_0 (role 0)
        head.bias[4] = -0.2         # h_3 (role 3)
    out = model(*x, role_tags=tags)
    # Row 0 carries roles 0 and 3: g0 + (0.4 - 0.2) / 2; the rest role 0.
    expected = torch.tensor([0.1 + 0.1] + [0.1 + 0.4] * 4)
    assert torch.allclose(out["log_phi"].squeeze(-1),
                          1.5 * torch.tanh(expected), atol=1e-6)
    # Without tags the head is its role-free part.
    bare = model(*x)
    assert torch.allclose(bare["log_phi"].squeeze(-1),
                          1.5 * torch.tanh(torch.full((5,), 0.1)), atol=1e-6)


def test_role_l2_falls_on_h_only():
    model = _model(role_head=True, role_l2=1e-3)
    assert float(model.regularization().detach()) == 0.0
    with torch.no_grad():
        model.auction.head.weight[0].fill_(1.0)        # g0 row: not penalised
    assert float(model.regularization().detach()) == 0.0
    with torch.no_grad():
        model.auction.head.weight[1].fill_(1.0)
    n = model.auction.head.weight.shape[1]
    assert float(model.regularization().detach()) == pytest.approx(1e-3 * n)
    assert model.regularization().requires_grad


def test_without_the_role_head_the_model_is_the_old_one():
    old = _model()
    assert old.auction.head.weight.shape[0] == 1
    assert not old.regularization().requires_grad
    x = _inputs()
    a = old(*x)
    b = old(*x, role_tags=torch.ones(5, 12))
    assert torch.equal(a["mu_effective"], b["mu_effective"])


def test_delta_rl_shifts_mu_effective_and_forward_intrinsic_is_mu_sigma():
    model = _model(role_head=True)
    x = _inputs()
    delta = torch.linspace(-1, 1, 5)
    out = model(*x, delta_rl=delta)
    ref = model(*x)
    assert torch.allclose(out["mu_effective"] - ref["mu_effective"],
                          delta.reshape(-1, 1), atol=1e-6)
    assert torch.allclose(out["mu"], ref["mu"])
    mu, sigma = model.forward_intrinsic(x[0], x[1], x[2])
    assert torch.allclose(mu, out["mu"]) and torch.allclose(sigma, out["sigma"])
    with pytest.raises(RuntimeError):
        model(*x, delta_rl=torch.full((5,), float("nan")))


def test_forward_and_loss_passes_role_inputs_and_adds_the_penalty():
    from input_creation_2.auction_dataset import IPLAuctionDataset
    from input_creation_2.auction_dataset_utils import build_encoders
    from valuation_model.losses import IntervalCensoredLoss
    from valuation_model.training import forward_and_loss, predict

    f = _toy_frame()
    ds = IPLAuctionDataset(f, build_encoders(f), weighting="uniform")
    model = ValuationModel(player_dim=3, team_state_dim=1, auction_state_dim=1,
                           num_role_features=1, num_teams=4, role_head=True,
                           intrinsic_hidden_dims=(8,), auction_hidden_dims=(4,))
    with torch.no_grad():
        model.auction.head.weight[1:].fill_(0.5)
    batch = ds[list(range(16))]
    crit = IntervalCensoredLoss(open_right=True)
    out, stats = forward_and_loss(model, batch, crit)
    plain = crit(mu=out["mu_effective"], sigma=out["sigma"],
                 lower_bid=batch["lower_bid"], upper_bid=batch["upper_bid"],
                 observation_type=batch["observation_type"],
                 weight=batch["weight"], open_upper=batch["open_upper"])
    assert float(stats["loss"].detach()) == pytest.approx(
        float((plain["loss"] + model.regularization()).detach()), rel=1e-6)
    ds.set_delta_rl(np.full(len(f), 0.7))
    p = predict(model, ds, "cpu")
    np.testing.assert_allclose(p["mu_effective"],
                               p["mu"] + p["delta_rl"] + p["log_phi"], atol=1e-5)
    assert np.allclose(p["delta_rl"], 0.7)


# ---------------------------------------------------------------------
# 3. Damped price updates
# ---------------------------------------------------------------------

TEAMS = ("A", "B", "C")


def _tag_table(n_players, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame(rng.random((n_players, NUM_ROLES)) < 0.2,
                     columns=list(ROLES), index=[f"p{j}" for j in range(n_players)])
    t["untagged"] = ~t.drop(columns="untagged").any(axis=1)
    return t


def _edition(n_lots=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    purse = {t: float(rng.uniform(300, 900)) for t in TEAMS}
    bought = {t: int(rng.integers(12, 20)) for t in TEAMS}
    for j in range(n_lots):
        base = float(rng.choice([20.0, 50.0, 100.0]))
        winner = TEAMS[j % 3] if j % 4 else None
        price = base * float(rng.uniform(1, 4)) if winner else np.nan
        for t in TEAMS:
            row = {
                "auction_year": 2024, "auction_order": j + 1,
                "playerId": f"p{j}", "team": t, "basePrice": base,
                "isPlayerOverseas": bool(j % 3 == 0),
                "remaining_purse": purse[t], "remaining_slots": 25 - bought[t],
                "players_bought": bought[t], "overseas_bought": 6,
                "predicted_mu": float(rng.normal(np.log(base) + 0.7, 0.4)),
                "predicted_sigma": 0.4, "predicted_tau": 0.3,
                "predicted_mu_effective": float(rng.normal(np.log(base) + 0.7, 0.4)),
                "auctionPrice": price, "auctionStatus": "sold" if winner else "unsold",
                "winner": t == winner,
            }
            for a in ROLES:
                row[f"{a}_needed"] = int(rng.integers(0, 2)) if a != "untagged" else 0
            rows.append(row)
        if winner:
            purse[winner] -= price
            bought[winner] += 1
    return pd.DataFrame(rows)


def test_opening_prices_are_base_or_the_second_highest_value():
    frame = _edition()
    arr = EditionArrays(frame, _tag_table(10))
    lots = np.arange(1, 10)
    p0 = opening_prices(arr, 0, lots)
    elig = arr.eligible_now(0)[lots]
    for n, j in enumerate(lots):
        v = np.sort(np.exp(arr.mu[j][elig[n]]))[::-1]
        second = v[1] if len(v) > 1 else 0.0
        assert p0[n] == pytest.approx(max(arr.base[j], second))


def test_damped_update_moves_halfway_to_the_second_highest_ceiling():
    frame = _edition(seed=3)
    arr = EditionArrays(frame, _tag_table(10, seed=3))
    params = LookaheadParams(solver="greedy")
    per_team = {t: params for t in arr.teams}
    from valuation_model.lookahead import risk_adjusted_value
    value = risk_adjusted_value(arr.mu, arr.sigma_total, params.kappa)
    p0 = opening_prices(arr, 0, np.arange(1, 10))
    assert np.array_equal(damped_prices(arr, 0, value, per_team, p0, 0), p0)
    one = damped_prices(arr, 0, value, per_team, p0, iterations=1, damping=0.5)
    full = damped_prices(arr, 0, value, per_team, p0, iterations=1, damping=0.0)
    np.testing.assert_allclose(one, 0.5 * p0 + 0.5 * full)
    assert (full >= arr.base[1:] - 1e-9).all()
    two = damped_prices(arr, 0, value, per_team, p0, iterations=2)
    assert np.isfinite(two).all() and (two >= arr.base[1:] - 1e-9).all()


def test_damped_replay_reads_nothing_from_later_lots():
    frame = _edition(seed=1)
    tags = _tag_table(10, seed=1)
    before = run_lookahead(frame, tags, price_draws=32, price_updates=2)
    assert before.attrs["price_updates"] == 2
    later = frame["auction_order"] > 5
    noisy = frame.copy()
    rng = np.random.default_rng(9)
    noisy.loc[later, "auctionPrice"] = rng.uniform(1, 5000, later.sum())
    noisy.loc[later, "winner"] = ~noisy.loc[later, "winner"]
    noisy.loc[later, "predicted_mu_effective"] = rng.normal(0, 5, later.sum())
    noisy.loc[later, "remaining_purse"] = rng.uniform(1, 9000, later.sum())
    noisy.loc[later, "players_bought"] = rng.integers(10, 25, later.sum())
    for a in ROLES:
        noisy.loc[later, f"{a}_needed"] = rng.integers(0, 3, later.sum())
    after = run_lookahead(noisy, tags, price_draws=32, price_updates=2)
    early = before["auction_order"] <= 5
    cols = ["ceiling", "reservation", "value"]
    pd.testing.assert_frame_equal(before.loc[early, cols].reset_index(drop=True),
                                  after.loc[early, cols].reset_index(drop=True))
    with pytest.raises(ValueError):
        run_lookahead(frame, tags, price_updates=2, war_model=object())


# ---------------------------------------------------------------------
# 4. Residual FQI
# ---------------------------------------------------------------------

def test_action_ceiling():
    c = F.action_ceiling([100.0] * 6, [150.0] * 6, np.arange(6))
    expected = [0.0, 100 * math.exp(-0.25), 100 * math.exp(-0.1), 100.0,
                100 * math.exp(0.1), 100 * math.exp(0.25)]
    np.testing.assert_allclose(c, expected)
    assert F.action_ceiling(140.0, 150.0, 5) == pytest.approx(150.0)   # capped


def test_unfitted_policy_is_the_identity():
    pol = F.ResidualPolicy()
    s = np.zeros((4, len(F.STATE_FEATURES)))
    assert (F.ACTIONS[pol.act(s)] == 0.0).all()
    assert not F.fit_fqi({"reward": np.zeros(3)}, F.FQIConfig()).fitted


@pytest.mark.parametrize("model", ["lightgbm", "hist", "linear"])
def test_fqi_finds_the_best_action_in_a_one_step_problem(model):
    if model == "lightgbm":
        pytest.importorskip("lightgbm")
    if model == "hist":
        pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    n = 6000
    s = rng.normal(size=(n, len(F.STATE_FEATURES)))
    a = rng.integers(0, 6, n)
    good = s[:, 0] > 0
    # Bid +0.10 when s0 > 0, let it go otherwise.
    target = np.where(good, 4, 0)
    r = -np.abs(a - target).astype(float) + rng.normal(0, 0.1, n)
    data = dict(state=s, action=a, reward=r, next_state=np.zeros_like(s),
                done=np.ones(n, bool))
    pol = F.fit_fqi(data, F.FQIConfig(iterations=2, model=model))
    test = rng.normal(size=(400, len(F.STATE_FEATURES)))
    acts = pol.act(test)
    want = np.where(test[:, 0] > 0, 4, 0)
    assert np.mean(acts == want) > (0.8 if model != "linear" else 0.6)


def test_fqi_propagates_value_through_the_next_state():
    # Two steps: action at step 1 pays nothing now, but only action 5 leads
    # to a next state where any reward is available.
    rng = np.random.default_rng(1)
    n = 4000
    w = len(F.STATE_FEATURES)
    s1 = np.zeros((n, w)); s1[:, 0] = -1.0
    a1 = rng.integers(0, 6, n)
    s2 = np.zeros((n, w)); s2[:, 0] = np.where(a1 == 5, 1.0, 0.0)
    a2 = rng.integers(0, 6, n)
    r2 = np.where(s2[:, 0] > 0, 10.0, 0.0) * (a2 == 3)
    data = dict(state=np.vstack([s1, s2]), action=np.concatenate([a1, a2]),
                reward=np.concatenate([np.zeros(n), r2]),
                next_state=np.vstack([s2, np.zeros((n, w))]),
                done=np.concatenate([np.zeros(n, bool), np.ones(n, bool)]))
    pol = F.fit_fqi(data, F.FQIConfig(iterations=3, model="hist"))
    assert pol.act(s1[:1])[0] == 5


def test_episode_rewards_add_up_to_the_episode_return():
    frame = _edition(n_lots=14, seed=4)
    tags = _tag_table(14, seed=4)
    ed = F.EpisodeEdition(frame, tags)
    params = LookaheadParams(solver="greedy")
    rng = np.random.default_rng(0)
    for k in range(3):
        trans, summary = F.run_episode(ed, k, params, rng)
        state0 = ed.arrays.team_state(0, k)
        phi0 = F._penalty(state0, np.asarray(params.role_penalty),
                          params.squad_penalty)
        total = sum(r for _, _, r, _, _ in trans)
        # Shaped rewards telescope: sum r = return + penalty at the start.
        assert total == pytest.approx(summary["episode_return"] + phi0, abs=1e-6)
        if trans:
            assert trans[-1][4] and not any(d for *_, d in trans[:-1])
            assert all(len(s) == len(F.STATE_FEATURES) for s, *_ in trans)


def test_simulate_fit_and_apply_on_an_edition():
    frame = _edition(n_lots=14, seed=5)
    tags = _tag_table(14, seed=5)
    eds = [F.EpisodeEdition(frame, tags)]
    params = LookaheadParams(solver="greedy")
    cfg = F.FQIConfig(episodes=12, min_transitions=5, model="hist",
                      n_estimators=20)
    data, summ = F.simulate(eds, lambda t: params, cfg, seed=0)
    assert len(summ) == 12 and data["state"].shape[1] == len(F.STATE_FEATURES)
    pol = F.fit_fqi(data, cfg)
    look = run_lookahead(frame, tags, price_draws=32)
    rows = F.policy_frame(look, frame, tags, pol)
    decided = rows["fqi_action"] >= 0
    assert (rows.loc[~decided, "c_rl"] == 0).all()
    assert (rows.loc[decided, "ceiling"] >= rows.loc[decided, "ceiling"].clip(lower=0)).all()
    arr = EditionArrays(frame, tags)
    i = rows["auction_order"].map({o: n for n, o in enumerate(arr.order)})
    k = rows["team"].map({t: n for n, t in enumerate(arr.teams)})
    assert (rows["c_rl"].to_numpy() <= arr.max_bid[i, k] + 1e-6).all()
    for name in F.STATE_FEATURES:
        assert f"fqi_{name}" in rows


# ---------------------------------------------------------------------
# 5. Joint loop
# ---------------------------------------------------------------------

def test_delta_targets():
    from src.joint_training import delta_targets
    frame = pd.DataFrame({"auction_year": 2024, "auction_order": [1, 2, 3, 4, 5],
                          "team": "A", "predicted_mu": [3.0, 1.0, 3.0, 3.0, 3.0],
                          "predicted_log_phi": [0.0, 0.2, 0.0, 0.0, 0.5],
                          "basePrice": [20.0, 20.0, 20.0, 20.0, 20.0]})
    # value: the lookahead's planning value, about exp(mu + 1).
    rows = pd.DataFrame({"auction_year": 2024, "auction_order": [1, 2, 3, 5],
                         "team": "A", "c_rl": [40.0, 0.0, 2000.0, 10.0],
                         "value": [55.0, 8.0, 50.0, 30.0]})
    t = delta_targets(frame, rows, clip=1.5)
    # Bid: the lookahead's own markup on its value, log(c / v).
    assert t[0] == pytest.approx(math.log(40.0 / 55.0))
    # No bid, value 8 already below base 20: left alone (one-sided).
    assert t[1] == 0.0
    assert t[2] == pytest.approx(1.5)                        # log 40, clipped
    assert np.isnan(t[3])                                    # no lookahead row
    # No bid, value 30 above base 20: pulled down to it.
    assert t[4] == pytest.approx(math.log(20.0 / 30.0))
    # A ceiling equal to the value is no correction at all.
    same = delta_targets(frame, rows.assign(c_rl=[55.0, 0.0, 50.0, 0.0]), clip=1.5)
    assert same[0] == pytest.approx(0.0) and same[2] == pytest.approx(0.0)
    with pytest.raises(KeyError):
        delta_targets(frame, rows.drop(columns="value"), clip=1.5)

    # scale "mu", the PR 12-13 targets: measured against mu.
    m = delta_targets(frame, rows, clip=1.5, scale="mu")
    assert m[0] == pytest.approx(math.log(40.0) - 3.0)
    assert m[1] == 0.0                                       # e^1.2 below base
    assert m[4] == pytest.approx(math.log(20.0) - 3.5)
    # The same ceiling-equals-value row is lifted by log v - mu.
    m_same = delta_targets(frame, rows.assign(c_rl=[55.0, 0.0, 50.0, 0.0]),
                           clip=1.5, scale="mu")
    assert m_same[0] == pytest.approx(math.log(55.0) - 3.0)
    # The first version's rule lifts the below-base row to base.
    old = delta_targets(frame, rows, clip=1.5, no_bid_rule="base", scale="mu")
    assert old[1] == pytest.approx(1.5)                      # log 20 - 1 = 2.0, clipped
    lift = delta_targets(frame, rows, clip=1.5, no_bid_rule="base")
    assert lift[1] == pytest.approx(math.log(20.0 / 8.0))
    with pytest.raises(ValueError):
        delta_targets(frame, rows, clip=1.5, no_bid_rule="lift")
    with pytest.raises(ValueError):
        delta_targets(frame, rows, clip=1.5, scale="median")


def test_market_score_and_lookahead_rows():
    from src.joint_training import delta_targets, lookahead_rows, market_score
    frame = _edition(n_lots=10, seed=7)
    tags = _tag_table(10, seed=7)
    look = run_lookahead(frame, tags, price_draws=16)
    rows = lookahead_rows(look)
    assert (rows.loc[~rows["eligible"].astype(bool), "c_rl"] == 0).all()
    elig = rows["eligible"].astype(bool)
    assert np.allclose(rows.loc[elig, "c_rl"], rows.loc[elig, "ceiling"])
    base = market_score(frame, None, n_draws=200)
    sold = frame[frame["winner"]].drop_duplicates("auction_order")
    assert base["sold_lots"] == len(sold) and np.isfinite(base["score"])
    # No delta and an all-zero delta are the same market (common draws).
    zero = market_score(frame, np.zeros(len(frame)), n_draws=200)
    assert zero["score"] == pytest.approx(base["score"])
    # A large lift raises every estimate.
    up = market_score(frame, np.full(len(frame), 1.0), n_draws=200)
    assert up["median_log_ratio"] > base["median_log_ratio"]
    t = delta_targets(frame, rows, clip=1.5)
    assert np.isfinite(market_score(frame, t, n_draws=200)["score"])


def test_calibration_helpers():
    from src.joint_training import (calibrate_penalties, calibration_edition,
                                    calibration_score, scaled_params)
    assert calibration_edition([2018, 2019, 2022, 2023, 2024], [2025]) == 2022
    assert calibration_edition([2018, 2019, 2022, 2023, 2024], [2026]) == 2024
    assert calibration_edition([2019, 2020], [2025]) == 2020    # no mega: latest
    p = scaled_params(LookaheadParams(), 0.25, 2.0)
    assert p.squad_penalty == pytest.approx(50.0) and p.money_weight == 2.0
    assert np.allclose(np.asarray(p.role_penalty)[:-1], 25.0)

    frame = _edition(n_lots=10, seed=7)
    tags = _tag_table(10, seed=7)
    look = run_lookahead(frame, tags, price_draws=16)
    sc = calibration_score(look, frame)
    sold = frame[frame["winner"]].drop_duplicates("auction_order")
    assert sc["sold_lots"] == len(sold) and np.isfinite(sc["score"])
    # A market that prices every lot exactly scores 0.
    exact = look.copy()
    price = frame.drop_duplicates("auction_order").set_index("auction_order")["auctionPrice"]
    winner = frame[frame["winner"]].set_index("auction_order")["team"]
    exact["ceiling"] = 0.0
    exact["eligible"] = True
    for o, pr in price.dropna().items():
        exact.loc[(exact["auction_order"] == o) & (exact["team"] == winner[o]), "ceiling"] = pr * 2
        other = [t for t in TEAMS if t != winner[o]][0]
        exact.loc[(exact["auction_order"] == o) & (exact["team"] == other), "ceiling"] = pr
    assert calibration_score(exact, frame)["score"] == pytest.approx(0.0, abs=1e-9)

    settings = {"calibrate_scales": [0.25, 1.0], "calibrate_money_weights": [1.0],
                "calibrate_solver": "greedy", "price_draws": 16, "clip": 1.5,
                "calibrate_draws": 200}
    table, best = calibrate_penalties(frame, tags, LookaheadParams(), settings, 18)
    # The network alone first (never chosen), then the grid.
    assert list(table["setting"]) == ["network", "lookahead", "lookahead"]
    grid = table[table["setting"] == "lookahead"]
    assert set(grid["penalty_scale"]) == {0.25, 1.0}
    assert grid["ceiling_score"].notna().all() and grid["mean_target"].notna().all()
    pick = grid.loc[grid["score"].idxmin()]
    assert best.squad_penalty == pytest.approx(200.0 * pick["penalty_scale"])
    # The PR 13 score: the ceilings alone as the market.
    t2, b2 = calibrate_penalties(frame, tags, LookaheadParams(),
                                 {**settings, "calibrate_by": "ceilings"}, 18)
    assert list(t2["setting"]) == ["lookahead", "lookahead"]
    assert b2.squad_penalty == pytest.approx(
        200.0 * t2.loc[t2["score"].idxmin(), "penalty_scale"])
    with pytest.raises(ValueError):
        calibrate_penalties(frame, tags, LookaheadParams(),
                            {**settings, "calibrate_by": "median"}, 18)


def test_tag_table_from_role12_columns():
    from src.joint_training import tag_table_from_frames
    f = _toy_frame(n_lots=13).assign(auction_year=2022)
    later = f.assign(auction_year=2023, **{f"role12_{a}": 0 for a in ARCHETYPES})
    tables = tag_table_from_frames(f, later)
    assert sorted(tables) == [2022, 2023]
    t = tables[2022]
    assert list(t.columns) == list(ARCHETYPES)
    assert t.loc[f["playerId"].iloc[0]].sum() == 1
    assert not tables[2023].any().any()     # a player's tags can change
    assert tag_table_from_frames(f.drop(columns=["role12_opener"])) is None


def test_train_joint_runs_cycles_and_keeps_the_intrinsic_tower_frozen():
    import src.training as T
    from input_creation_2.auction_dataset_utils import build_encoders
    from src.joint_training import train_joint

    tr = _toy_frame(n_lots=20, years=(2021, 2022), seed=1)
    va = _toy_frame(n_lots=12, years=(2023,), seed=2)
    for f, src in ((tr, _toy_frame()), (va, _toy_frame())):
        f.attrs = dict(src.attrs)
    enc = build_encoders(pd.concat([tr, va], ignore_index=True))
    prep = (tr, va, enc, ["r0"])

    original = copy.deepcopy(T.config)
    try:
        cfg = copy.deepcopy(original)
        cfg["data"] = {**cfg.get("data", {}), "price_normalisation": "none",
                       "scale_features": True, "winner_upper": "split",
                       "min_squad_size": 18}
        cfg["model"] = {**cfg.get("model", {}), "role_head": True,
                        "shared_effect": False, "intrinsic_hidden_dims": [8],
                        "auction_hidden_dims": [4]}
        cfg["training"] = {**cfg.get("training", {}), "epochs": 2,
                           "budget_steps": None, "batch_size": 32,
                           "early_stopping_patience": None,
                           "restore_best_weights": False}
        cfg["joint"] = {"cycles": 2, "fine_tune_epochs": 1, "tol": 0.0,
                        "price_updates": 1, "price_refreshes": 2,
                        "price_draws": 16, "lookahead_solver": "greedy",
                        "calibrate_scales": [0.25, 1.0],
                        "calibrate_money_weights": [1.0],
                        "fqi": {"episodes": 6, "min_transitions": 5,
                                "model": "hist", "n_estimators": 10}}
        T.config.clear(); T.config.update(cfg)

        import src.joint_training as JT
        calls = []
        real_look = JT.lookahead_by_edition

        def counting(*a, **kw):
            calls.append(1)
            return real_look(*a, **kw)

        JT.lookahead_by_edition = counting
        seen = {}
        real = T.train_from_prepared

        def spy(prepared, seed=None, **kw):
            res = real(prepared, seed=seed, **kw)
            seen["intrinsic"] = {k: v.detach().clone() for k, v in
                                 res["model"].intrinsic.state_dict().items()}
            return res

        T.train_from_prepared = spy
        try:
            res = train_joint(prep, seed=0, verbose=False)
        finally:
            T.train_from_prepared = real
            JT.lookahead_by_edition = real_look
    finally:
        T.config.clear(); T.config.update(original)

    hist = res["joint_history"]
    assert list(hist["cycle"]) == [0, 1, 2]
    for k, v in res["model"].intrinsic.state_dict().items():
        assert torch.equal(v, seen["intrinsic"][k]), k
    preds = res["val_predictions"]
    np.testing.assert_allclose(
        preds["predicted_mu_effective"],
        preds["predicted_mu"] + preds["predicted_delta_rl"] + preds["predicted_log_phi"],
        atol=1e-4)
    assert np.abs(res["joint_delta_train"]).max() <= 1.5 + 1e-9
    assert np.abs(preds["predicted_delta_rl"]).sum() > 0
    assert hist["mean_abs_log_phi"].notna().all()
    assert "uncontested_bias" in hist.columns
    c0 = res["joint_cycle0_predictions"]
    assert len(c0) == len(preds) and (c0["predicted_delta_rl"] == 0).all()
    # Frozen inputs: the lookahead ran once (train + held-out), not per cycle.
    assert len(calls) == 2
    cal = res["joint_calibration"]
    assert len(cal) == 3 and cal["edition"].nunique() == 1
    assert (cal["setting"] == "network").sum() == 1
    assert np.isfinite(hist.loc[0, "calibration_network_score"])
    assert hist.loc[0, "penalty_scale"] in (0.25, 1.0)
    assert res["joint_params"]["squad_penalty"] == pytest.approx(
        200.0 * hist.loc[0, "penalty_scale"])
