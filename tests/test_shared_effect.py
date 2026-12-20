"""
Tests for the shared + team noise model (one random effect per lot).

    log v_ij = m_ij + a_i + e_ij,  a_i ~ N(0, tau_i^2),  e_ij ~ N(0, sigma_ij^2)

Run:  python -m pytest tests/test_shared_effect.py
"""

import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
stats = pytest.importorskip("scipy.stats")

from valuation_model.batching import LotBatchSampler, lot_ids
from valuation_model.losses import (
    IntervalCensoredLoss,
    SharedEffectIntervalLoss,
)
from valuation_model.models import ValuationModel, lot_average
from valuation_model.simulation import (
    price_from_top_two,
    simulate_top_two,
)

T = lambda x, dt=torch.float64: torch.tensor(np.asarray(x), dtype=dt)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _brute_log_lik(mu, sigma, lo, up, tau, w=None):
    """log of integral prod_j p_j(a)^w_j N(a; 0, tau^2) da on a dense grid."""
    w = np.ones(len(mu)) if w is None else np.asarray(w, float)
    a = np.linspace(-14 * tau, 14 * tau, 400_001)
    lp = stats.norm.logpdf(a, 0.0, tau)
    for j in range(len(mu)):
        p = (stats.norm.cdf((np.log(up[j]) - mu[j] - a) / sigma[j])
             - stats.norm.cdf((np.log(lo[j]) - mu[j] - a) / sigma[j]))
        lp = lp + w[j] * np.log(np.maximum(p, 1e-300))
    m = lp.max()
    return m + math.log(np.trapezoid(np.exp(lp - m), a))


def _random_lot(rng, n=10, sigma=0.8, tau=1.0, width=0.15):
    mu = rng.normal(3.0, 1.0, n)
    true = mu + rng.normal(0, tau) + rng.normal(0, sigma, n)
    lo, up = np.exp(true - width), np.exp(true + width)
    return mu, np.full(n, sigma), lo, up


def _batch(n_lots=6, rows_per_lot=5, seed=0):
    rng = np.random.default_rng(seed)
    n = n_lots * rows_per_lot
    lots = np.repeat(np.arange(n_lots), rows_per_lot)
    mu = rng.normal(3.0, 1.0, n)
    sigma = rng.uniform(0.2, 1.4, n)
    lo = np.exp(rng.normal(3.0, 1.0, n))
    up = lo * np.exp(rng.uniform(0.05, 1.0, n))
    w = rng.uniform(0.5, 2.0, n)
    return mu, sigma, lo, up, w, lots


# ---------------------------------------------------------------------
# 1. tau = 0 is exactly the old loss
# ---------------------------------------------------------------------

@pytest.mark.parametrize("weighted", [False, True])
def test_tau_zero_reproduces_independent_loss_and_gradient(weighted):
    mu, sigma, lo, up, w, lots = _batch()
    w = T(w, torch.float32) if weighted else None

    def run(loss_fn, **extra):
        m = T(mu, torch.float32).requires_grad_(True)
        s = T(sigma, torch.float32).requires_grad_(True)
        out = loss_fn(mu=m, sigma=s, lower_bid=T(lo, torch.float32),
                      upper_bid=T(up, torch.float32), weight=w, **extra)
        out["loss"].backward()
        return out["loss"].item(), m.grad.numpy(), s.grad.numpy()

    old = run(IntervalCensoredLoss())
    new = run(SharedEffectIntervalLoss(),
              tau=torch.zeros(len(mu)), lot_index=torch.tensor(lots))

    assert new[0] == pytest.approx(old[0], rel=1e-6)
    np.testing.assert_allclose(new[1], old[1], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(new[2], old[2], rtol=1e-5, atol=1e-8)


def test_model_with_tau_max_zero_has_no_tau_head_and_old_state_dict():
    kw = dict(player_dim=4, team_state_dim=2, auction_state_dim=3,
              num_role_features=2, num_teams=3)
    old = ValuationModel(**kw)
    off = ValuationModel(**kw, shared_effect=True, tau_max=0.0)
    assert not off.shared_effect
    assert set(old.state_dict()) == set(off.state_dict())
    off.load_state_dict(old.state_dict())  # old checkpoints still load


# ---------------------------------------------------------------------
# 2. The quadrature is right, including where plain Gauss-Hermite fails
# ---------------------------------------------------------------------

@pytest.mark.parametrize("sigma,tau", [(0.8, 1.0), (0.3, 1.5), (0.05, 1.5),
                                       (1.4, 0.2), (0.05, 0.05)])
def test_default_quadrature_matches_brute_force(sigma, tau):
    rng = np.random.default_rng(int(sigma * 100 + tau * 10))
    mu, sg, lo, up = _random_lot(rng, sigma=sigma, tau=tau)
    loss = SharedEffectIntervalLoss()
    ll, *_ = loss.lot_log_likelihood(
        T(mu), T(sg), T(np.full(len(mu), tau)),
        torch.zeros(len(mu), dtype=torch.long), T(lo), T(up))
    assert ll.item() == pytest.approx(_brute_log_lik(mu, sg, lo, up, tau),
                                      abs=1e-5)


def test_adaptive_matches_brute_force_with_weights_and_far_off_mean():
    # Lot priced ~ e^4 above m: the posterior mode is far outside a
    # +-5 tau grid, which is the early-training case.
    rng = np.random.default_rng(3)
    mu, sg, lo, up = _random_lot(rng, sigma=0.3, tau=0.4)
    lo, up = lo * math.e ** 4, up * math.e ** 4
    w = rng.uniform(0.5, 3.0, len(mu))
    loss = SharedEffectIntervalLoss()
    ll, *_ = loss.lot_log_likelihood(
        T(mu), T(sg), T(np.full(len(mu), 0.4)),
        torch.zeros(len(mu), dtype=torch.long), T(lo), T(up), weight=T(w))
    assert ll.item() == pytest.approx(
        _brute_log_lik(mu, sg, lo, up, 0.4, w), abs=1e-4)


def test_default_quadrature_on_a_random_spread_of_lots():
    rng = np.random.default_rng(0)
    loss = SharedEffectIntervalLoss()
    worst = 0.0
    for _ in range(25):
        sigma = rng.choice([0.05, 0.1, 0.3, 0.8, 1.5])
        tau = rng.choice([0.05, 0.3, 0.8, 1.5])
        width = rng.choice([0.02, 0.1, 0.3, 1.0])
        n = int(rng.integers(2, 12))
        mu, sg, lo, up = _random_lot(rng, n=n, sigma=sigma, tau=tau, width=width)
        ll, *_ = loss.lot_log_likelihood(
            T(mu), T(sg), T(np.full(n, tau)), torch.zeros(n, dtype=torch.long),
            T(lo), T(up))
        worst = max(worst, abs(ll.item() - _brute_log_lik(mu, sg, lo, up, tau)))
    assert worst < 1e-3


def test_fast_log_prob_gives_the_same_loss_and_gradient():
    # fast_log_prob (the default) scores the quadrature nodes with
    # torch.special.log_ndtr; the reference path with the hand-written
    # log_ndtr. Same value and gradient to rounding.
    mu, sigma, lo, up, w, lots = _batch(n_lots=8, rows_per_lot=6, seed=4)
    tau = np.repeat(np.random.default_rng(4).uniform(0.1, 1.4, 8), 6)
    grads = []
    for fast in (True, False):
        m, s, t = (T(x).requires_grad_(True) for x in (mu, sigma, tau))
        out = SharedEffectIntervalLoss(fast_log_prob=fast)(
            m, s, T(lo), T(up), tau=t, lot_index=torch.as_tensor(lots),
            weight=T(w))
        out["loss"].backward()
        grads.append((out["loss"].item(), m.grad, s.grad, t.grad))
    (l1, *g1), (l2, *g2) = grads
    assert l1 == pytest.approx(l2, abs=1e-10)
    for a, b in zip(g1, g2):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-8, atol=1e-10)


def test_bracket_is_tight_for_a_lot_priced_far_from_m():
    # Early in training m can sit several sigma from every row: the
    # bracket must still hug the posterior, or the 32 nodes spread too
    # thin and the value and its gradient drift.
    rng = np.random.default_rng(11)
    n = 3
    mu = rng.normal(0.0, 4.0, n)
    sg = rng.uniform(0.05, 3.0, n)
    lo = np.exp(rng.normal(0.0, 1.0, n))
    up = lo * np.exp(rng.uniform(0.02, 1.5, n))
    for tau in (0.3, 0.75, 1.4):
        s = T(sg).requires_grad_(True)
        ll, *_ = SharedEffectIntervalLoss().lot_log_likelihood(
            T(mu), s, T(np.full(n, tau)), torch.zeros(n, dtype=torch.long),
            T(lo), T(up))
        ll.sum().backward()
        assert ll.item() == pytest.approx(
            _brute_log_lik(mu, sg, lo, up, tau), abs=1e-4)
        h = 1e-5
        for j in range(n):
            sp, sm = sg.copy(), sg.copy()
            sp[j] += h
            sm[j] -= h
            fd = (_brute_log_lik(mu, sp, lo, up, tau)
                  - _brute_log_lik(mu, sm, lo, up, tau)) / (2 * h)
            assert s.grad[j].item() == pytest.approx(fd, rel=5e-3, abs=5e-3)


def test_a_batch_of_one_row_keeps_its_row_dimension():
    for crit in (IntervalCensoredLoss(), SharedEffectIntervalLoss()):
        kw = ({"tau": T([0.5]), "lot_index": torch.tensor([0])}
              if crit.needs_lots else {})
        out = crit(T([1.0]), T([0.7]), T([1.5]), T([4.0]), **kw)
        assert torch.isfinite(out["loss"])


def test_mode_centred_gauss_hermite_fails_on_a_box_shaped_posterior():
    # Ten rows whose intervals are 6 sigma wide: the posterior of a is
    # flat between sharp edges, and curvature at the mode says nothing.
    rng = np.random.default_rng(1)
    mu, sg, lo, up = _random_lot(rng, sigma=0.05, tau=1.5, width=0.3)
    args = (T(mu), T(sg), T(np.full(len(mu), 1.5)),
            torch.zeros(len(mu), dtype=torch.long), T(lo), T(up))
    brute = _brute_log_lik(mu, sg, lo, up, 1.5)
    agh, *_ = SharedEffectIntervalLoss(
        quadrature="adaptive", num_nodes=20).lot_log_likelihood(*args)
    ok, *_ = SharedEffectIntervalLoss().lot_log_likelihood(*args)
    assert abs(agh.item() - brute) > 10.0   # 75 nats out
    assert abs(ok.item() - brute) < 1e-5


def test_standard_quadrature_is_exact_when_smooth_and_wrong_when_peaked():
    rng = np.random.default_rng(1)
    args = lambda mu, sg, lo, up, tau: (
        T(mu), T(sg), T(np.full(len(mu), tau)),
        torch.zeros(len(mu), dtype=torch.long), T(lo), T(up))
    std = SharedEffectIntervalLoss(quadrature="standard", num_nodes=20)

    smooth = _random_lot(rng, n=3, sigma=1.2, tau=0.3, width=1.0)
    ll, *_ = std.lot_log_likelihood(*args(*smooth, 0.3))
    assert ll.item() == pytest.approx(_brute_log_lik(*smooth, 0.3), abs=1e-6)

    peaked = _random_lot(rng, n=10, sigma=0.05, tau=1.5, width=0.02)
    ll, *_ = std.lot_log_likelihood(*args(*peaked, 1.5))
    assert abs(ll.item() - _brute_log_lik(*peaked, 1.5)) > 1.0


def test_gradient_in_tau_matches_finite_difference_of_the_integral():
    rng = np.random.default_rng(7)
    mu, sg, lo, up = _random_lot(rng, sigma=0.4, tau=0.8)
    tau = T(np.full(len(mu), 0.8)).requires_grad_(True)
    loss = SharedEffectIntervalLoss()
    ll, *_ = loss.lot_log_likelihood(
        T(mu), T(sg), tau, torch.zeros(len(mu), dtype=torch.long),
        T(lo), T(up))
    ll.sum().backward()
    g = tau.grad.sum().item()  # tau is shared: d/dtau of the lot's value
    h = 1e-4
    fd = (_brute_log_lik(mu, sg, lo, up, 0.8 + h)
          - _brute_log_lik(mu, sg, lo, up, 0.8 - h)) / (2 * h)
    assert g == pytest.approx(fd, rel=1e-3, abs=1e-4)


def test_lots_are_scored_independently_of_batch_order():
    mu, sigma, lo, up, w, lots = _batch(seed=4)
    tau = np.repeat(np.linspace(0.2, 1.2, 6), 5)
    loss = SharedEffectIntervalLoss()
    perm = np.random.default_rng(0).permutation(len(mu))
    a = loss(mu=T(mu), sigma=T(sigma), lower_bid=T(lo), upper_bid=T(up),
             tau=T(tau), lot_index=torch.tensor(lots), weight=T(w))["loss"]
    b = loss(mu=T(mu[perm]), sigma=T(sigma[perm]), lower_bid=T(lo[perm]),
             upper_bid=T(up[perm]), tau=T(tau[perm]),
             lot_index=torch.tensor(lots[perm] * 7 + 3),
             weight=T(w[perm]))["loss"]
    assert a.item() == pytest.approx(b.item(), rel=1e-10)


def test_a_mixed_batch_scores_tau_zero_lots_in_closed_form():
    mu, sigma, lo, up, w, lots = _batch(n_lots=2, seed=5)
    tau = np.where(lots == 0, 0.0, 0.7)
    loss = SharedEffectIntervalLoss()
    ll, inv, *_ = loss.lot_log_likelihood(
        T(mu), T(sigma), T(tau), torch.tensor(lots), T(lo), T(up))
    first = lots == 0
    indep = -IntervalCensoredLoss()(
        mu=T(mu[first]), sigma=T(sigma[first]), lower_bid=T(lo[first]),
        upper_bid=T(up[first]))["nll"].item() * first.sum()
    assert ll[0].item() == pytest.approx(indep, rel=1e-6)
    brute = _brute_log_lik(mu[~first], sigma[~first], lo[~first], up[~first], 0.7)
    assert ll[1].item() == pytest.approx(brute, abs=1e-5)


def test_shared_loss_requires_lot_ids():
    with pytest.raises(ValueError, match="lot_index"):
        SharedEffectIntervalLoss()(mu=torch.zeros(3), sigma=torch.ones(3),
                                   lower_bid=torch.ones(3),
                                   upper_bid=torch.ones(3) * 2)


# ---------------------------------------------------------------------
# 3. tau is identified: lots where the whole market moves teach tau
# ---------------------------------------------------------------------

def test_fitting_two_scalars_recovers_tau_and_sigma():
    rng = np.random.default_rng(11)
    n_lots, n_teams, tau0, sigma0 = 300, 8, 0.9, 0.35
    lots = np.repeat(np.arange(n_lots), n_teams)
    a = rng.normal(0, tau0, n_lots)[lots]
    v = a + rng.normal(0, sigma0, len(lots))
    lo, up = np.exp(v - 0.05), np.exp(v + 0.05)   # near-exact values
    mu = torch.zeros(len(lots), dtype=torch.float64)

    def fit(shared):
        log_s = torch.tensor(math.log(0.5), dtype=torch.float64, requires_grad=True)
        log_t = torch.tensor(math.log(0.5), dtype=torch.float64, requires_grad=True)
        crit = SharedEffectIntervalLoss() if shared else IntervalCensoredLoss()
        opt = torch.optim.Adam([log_s, log_t], lr=0.05)
        for _ in range(250):
            opt.zero_grad()
            kw = dict(mu=mu, sigma=log_s.exp().expand(len(lots)),
                      lower_bid=T(lo), upper_bid=T(up))
            if shared:
                kw.update(tau=log_t.exp().expand(len(lots)),
                          lot_index=torch.tensor(lots))
            crit(**kw)["loss"].backward()
            opt.step()
        return log_s.exp().item(), log_t.exp().item()

    s_hat, t_hat = fit(shared=True)
    assert s_hat == pytest.approx(sigma0, rel=0.12)
    assert t_hat == pytest.approx(tau0, rel=0.15)

    # The independent model has nowhere to put the shared part, so its
    # one sigma absorbs both: sqrt(tau^2 + sigma^2).
    s_ind, _ = fit(shared=False)
    assert s_ind == pytest.approx(math.hypot(tau0, sigma0), rel=0.12)


# ---------------------------------------------------------------------
# 4. The tau head: one value per lot, never a function of the team
# ---------------------------------------------------------------------

def _model(**kw):
    torch.manual_seed(0)
    m = ValuationModel(player_dim=4, team_state_dim=2, auction_state_dim=3,
                       num_role_features=2, num_teams=5, shared_effect=True,
                       tau_hidden_dims=(8,), **kw)
    # Move the head off its constant init so the test can see inputs.
    with torch.no_grad():
        m.shared.head.weight.normal_()
    return m.eval()


def _inputs(n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 4, generator=g), torch.randn(n, 2, generator=g),
            torch.randint(0, 5, (n,), generator=g),
            torch.randn(n, 2, generator=g), torch.randn(n, 3, generator=g))


def test_tau_is_bounded_and_starts_at_tau_init():
    m = ValuationModel(player_dim=4, team_state_dim=2, auction_state_dim=3,
                       num_role_features=2, num_teams=5, shared_effect=True,
                       tau_max=1.5, tau_init=0.5)
    out = m(*_inputs())
    np.testing.assert_allclose(out["tau"].detach().numpy(), 0.5, rtol=1e-6)
    tot = out["sigma_total"].detach().numpy()
    np.testing.assert_allclose(
        tot, np.sqrt(out["sigma"].detach().numpy() ** 2 + 0.25), rtol=1e-6)


def test_tau_does_not_depend_on_the_bidding_team():
    m = _model()
    pf, rf, team, ts, au = _inputs()
    base = m(pf, rf, team, ts, au)["tau"]
    other = m(pf, rf, (team + 1) % 5, torch.randn_like(ts), au)["tau"]
    torch.testing.assert_close(base, other)


def test_tau_is_averaged_over_each_lot():
    m = _model()
    pf, rf, team, ts, au = _inputs(n=6)
    # a team-specific player column (home-venue Impact) differs by row
    pf[:, 0] = torch.arange(6.0)
    lots = torch.tensor([4, 4, 4, 9, 9, 9])
    tau = m(pf, rf, team, ts, au, lot_index=lots)["tau"].squeeze(-1)
    assert torch.allclose(tau[:3], tau[0].expand(3))
    assert torch.allclose(tau[3:], tau[3].expand(3))
    raw = m(pf, rf, team, ts, au)["tau"].squeeze(-1)
    assert torch.allclose(tau[0], raw[:3].mean())
    assert not torch.allclose(tau[0], tau[3])


def test_lot_average_helper():
    v = torch.tensor([[1.0], [3.0], [10.0]])
    out = lot_average(v, torch.tensor([7, 7, 2]))
    torch.testing.assert_close(out, torch.tensor([[2.0], [2.0], [10.0]]))


# ---------------------------------------------------------------------
# 5. Batches hold whole lots
# ---------------------------------------------------------------------

def test_lot_ids_key_on_year_and_player():
    f = pd.DataFrame({"auction_year": [2024, 2024, 2025, 2025, 2024],
                      "playerId": [1, 1, 1, 2, 2]})
    ids = lot_ids(f)
    assert ids[0] == ids[1]
    assert len(set(ids)) == 4


@pytest.mark.parametrize("drop_last", [False, True])
def test_lot_sampler_keeps_lots_whole_and_covers_every_row(drop_last):
    rng = np.random.default_rng(0)
    sizes = rng.integers(6, 11, 57)
    lots = np.repeat(rng.permutation(1000)[:57], sizes)
    rng.shuffle(lots)
    sampler = LotBatchSampler(lots, batch_size=64, shuffle=True,
                              drop_last=drop_last)
    torch.manual_seed(0)
    batches = list(sampler)
    assert len(batches) == len(sampler)
    seen = np.concatenate(batches)
    assert len(seen) == len(set(seen))
    for b in batches:
        for lot in set(lots[b]):
            assert (lots[b] == lot).sum() == (lots == lot).sum()
    if not drop_last:
        assert len(seen) == len(lots)
    sizes_b = {len(set(lots[b])) for b in batches}
    assert max(sizes_b) == sampler.lots_per_batch


def test_lot_sampler_shuffle_is_seeded_and_length_is_fixed():
    lots = np.repeat(np.arange(40), 8)
    s = LotBatchSampler(lots, batch_size=64, shuffle=True)
    torch.manual_seed(1); a = list(s)
    torch.manual_seed(1); b = list(s)
    torch.manual_seed(2); c = list(s)
    assert a == b and a != c
    assert s.lots_per_batch == 8 and len(s) == 5


# ---------------------------------------------------------------------
# 6. The simulated price
# ---------------------------------------------------------------------

def test_simulation_with_tau_zero_draws_exactly_the_old_draws():
    mu, sg = np.array([3.0, 3.4, 2.5]), np.array([0.5, 0.9, 1.2])
    t1, t2 = simulate_top_two(mu, sg, tau=0.0, n_draws=500,
                              rng=np.random.default_rng(5))
    rng = np.random.default_rng(5)
    lv = mu[None] + sg[None] * rng.standard_normal((500, 3))
    s = -np.sort(-lv, axis=1)
    np.testing.assert_allclose(t1, s[:, 0])
    np.testing.assert_allclose(t2, s[:, 1])


def test_simulation_shares_one_effect_per_draw():
    mu, sg = np.zeros(10), np.full(10, 0.05)
    t1, t2 = simulate_top_two(mu, sg, tau=1.0, n_draws=20000,
                              rng=np.random.default_rng(0))
    assert np.std(t2) == pytest.approx(1.0, rel=0.05)      # tau scales it
    assert np.std(t1 - t2) < 0.1                            # sigma sets the gap


def test_simulated_price_floors_at_base():
    t1 = np.log(np.array([100.0, 120.0, 90.0, 60.0]))
    t2 = np.log(np.array([40.0, 80.0, 30.0, 10.0]))
    est, pc = price_from_top_two(t1, t2, base=50.0)
    # every draw sold (top value >= 50); prices 50, 80, 50, 50
    assert est == pytest.approx(50.0)
    assert pc == pytest.approx(1 / 4)
    est, pc = price_from_top_two(t1, t2, base=95.0)
    # only the 100 and 120 draws sold; prices 95 and 95
    assert est == pytest.approx(95.0) and pc == 0.0


# ---------------------------------------------------------------------
# 7. End to end: a tiny training run through the real loop
# ---------------------------------------------------------------------

def _toy_frame(n_lots=40, n_teams=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    teams = [f"T{k}" for k in range(n_teams)]
    for i in range(n_lots):
        x = rng.normal(size=3)
        m = 3.0 + x[0]
        a = rng.normal(0, 0.8)
        for t in teams:
            v = m + a + rng.normal(0, 0.3)
            rows.append({"playerId": i, "auction_year": 2020 + i % 3,
                         "playerName": f"p{i}", "team": t,
                         "f0": x[0], "f1": x[1], "f2": x[2],
                         "ts0": rng.normal(), "as0": rng.normal(),
                         "r0": float(i % 2),
                         "observation_type": "interval",
                         "lower": math.exp(v - 0.1), "upper": math.exp(v + 0.1),
                         "winner": False})
    f = pd.DataFrame(rows)
    f.attrs.update(player_feature_columns=["f0", "f1", "f2"],
                   team_state_columns=["ts0"], auction_state_columns=["as0"],
                   role_columns=["r0"])
    return f


def test_training_loop_runs_with_lot_batches_and_predict_averages_tau():
    from input_creation_2.auction_dataset import IPLAuctionDataset
    from input_creation_2.auction_dataset_utils import build_encoders
    from torch.utils.data import DataLoader
    from valuation_model import training as vt

    frame = _toy_frame()
    enc = build_encoders(frame)
    ds = IPLAuctionDataset(frame, enc, weighting="uniform")
    assert len(set(ds.lot_id.tolist())) == 40

    torch.manual_seed(0)
    model = ValuationModel(player_dim=3, team_state_dim=1,
                           auction_state_dim=1, num_role_features=1,
                           num_teams=6, shared_effect=True,
                           intrinsic_hidden_dims=(8,), auction_hidden_dims=(4,),
                           tau_hidden_dims=(4,))
    loader = DataLoader(ds, batch_sampler=LotBatchSampler(
        ds.lot_id.numpy(), batch_size=60, shuffle=True))
    crit = SharedEffectIntervalLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    first = vt.validate_one_epoch(model, loader, crit, "cpu")["loss"]
    for _ in range(15):
        vt.train_one_epoch(model, loader, crit, opt, "cpu")
    last = vt.validate_one_epoch(model, loader, crit, "cpu")["loss"]
    assert last < first

    preds = vt.evaluate_predictions(model, ds, "cpu", batch_size=7)
    for c in ("predicted_tau", "predicted_sigma_total", "predicted_rho"):
        assert c in preds
    per_lot = preds.assign(lot=ds.lot_id.numpy()).groupby("lot")["predicted_tau"]
    assert (per_lot.nunique() == 1).all()          # one tau per lot
    assert preds.attrs["shared_effect"] and preds.attrs["tau_ceiling"] == 1.5
    tot = np.sqrt(preds["predicted_sigma"] ** 2 + preds["predicted_tau"] ** 2)
    np.testing.assert_allclose(preds["predicted_sigma_total"], tot, rtol=1e-5)
    band = np.exp(preds["predicted_mu_effective"] + 3 * tot)
    np.testing.assert_allclose(preds["predicted_band_high"], band, rtol=1e-4)

    from src.experiments import lot_nll, noise_decomposition
    nd = noise_decomposition(preds)
    assert nd.loc[0, "n_lots"] == 40 and 0 < nd.loc[0, "rho"] < 1
    ll = lot_nll(preds)
    assert np.isfinite(ll["nll_lot"]) and ll["n_lots"] == 40


def test_lot_nll_coincides_with_marginal_at_tau_zero():
    from src.experiments import lot_nll
    mu, sigma, lo, up, w, lots = _batch()
    f = pd.DataFrame({"predicted_mu_effective": mu, "predicted_sigma": sigma,
                      "predicted_tau": 0.0, "lower_bid": lo, "upper_bid": up,
                      "playerId": lots, "auction_year": 2024})
    out = lot_nll(f)
    assert out["nll_lot"] == pytest.approx(out["nll_marginal"], rel=1e-9)


def test_config_switches():
    import src.training as st
    cfg = {"model": {"shared_effect": True, "tau_max": 1.5},
           "training": {"lot_batching": "auto"}}
    assert st.lot_batching_on(cfg)
    assert isinstance(st.build_criterion(cfg), SharedEffectIntervalLoss)
    cfg["model"]["tau_max"] = 0.0
    assert not st.lot_batching_on(cfg)
    assert isinstance(st.build_criterion(cfg), IntervalCensoredLoss)
    cfg = {"model": {"shared_effect": True}, "training": {"lot_batching": False}}
    with pytest.raises(ValueError, match="lot_batching"):
        st.lot_batching_on(cfg)
    cfg = {"model": {"shared_effect": False}, "training": {"lot_batching": True}}
    assert st.lot_batching_on(cfg)


def test_seed_ensemble_carries_tau_and_uses_the_total_spread():
    from src.protocol import seed_ensemble
    base = pd.DataFrame({"team": ["A", "B"], "predicted_mu_effective": [3.0, 3.5],
                         "predicted_mu": [3.0, 3.5], "predicted_sigma": [0.6, 0.8],
                         "predicted_tau": [0.5, 0.5], "lower_bid": [1.0, 1.0],
                         "upper_bid": [2.0, 2.0]})
    other = base.assign(predicted_tau=[0.7, 0.7], predicted_sigma=[0.8, 0.6])
    out = seed_ensemble([{"val_predictions": base}, {"val_predictions": other}])
    tau = math.sqrt((0.25 + 0.49) / 2)
    assert out["predicted_tau"].tolist() == pytest.approx([tau, tau])
    tot = np.sqrt(out["predicted_sigma"] ** 2 + tau ** 2)
    np.testing.assert_allclose(out["predicted_band_high"],
                               np.exp(out["predicted_mu_effective"] + 3 * tot))


@pytest.mark.parametrize("lot_mode", [True, False])
def test_batched_loader_gives_the_same_batches_as_the_row_loader(lot_mode):
    # One fancy-index call per batch instead of one __getitem__ per row:
    # same rows, same order, same values and dtypes, same shuffle.
    from input_creation_2.auction_dataset import IPLAuctionDataset
    from input_creation_2.auction_dataset_utils import build_encoders
    from torch.utils.data import DataLoader
    from src.training import build_loader

    frame = _toy_frame(n_lots=23)
    ds = IPLAuctionDataset(frame, build_encoders(frame), weighting="uniform")
    assert ds.supports_batched_index
    cfg = {"model": {"shared_effect": lot_mode},
           "training": {"lot_batching": "auto"}}
    for shuffle, drop_last in ((True, True), (False, False)):
        if lot_mode:
            ref = DataLoader(ds, batch_sampler=LotBatchSampler(
                ds.lot_id.numpy(), batch_size=20, shuffle=shuffle,
                drop_last=drop_last))
        else:
            ref = DataLoader(ds, batch_size=20, shuffle=shuffle,
                             drop_last=drop_last)
        new = build_loader(ds, 20, shuffle, drop_last=drop_last, cfg=cfg)
        torch.manual_seed(3); a = list(ref)
        torch.manual_seed(3); b = list(new)
        assert len(a) == len(b) == len(new)
        for x, y in zip(a, b):
            assert x.keys() == y.keys()
            for k in x:
                assert x[k].dtype == y[k].dtype, k
                assert torch.equal(x[k], y[k]), k
