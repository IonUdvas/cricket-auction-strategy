"""
The likelihood of the bids on one player,

    log v_ij = m_ij + a_i + e_ij,  a_i ~ N(0, tau_i^2),  e_ij ~ N(0, sigma_ij^2),

against brute force, and the parts of the value network it needs: one tau per player, batches of
whole players.
"""

import math

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from valuation_model.batching import LotBatchSampler, lot_ids
from valuation_model.losses import SharedEffectLikelihood, interval_log_prob
from valuation_model.models import ValuationModel, lot_average

T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64)


def brute(mu, sigma, lo, up, tau):
    """log of integral prod_j p_j(a) N(a; 0, tau^2) da on a dense grid."""
    a = np.linspace(-14 * tau, 14 * tau, 400_001)
    lp = stats.norm.logpdf(a, 0.0, tau)
    for j in range(len(mu)):
        p = (stats.norm.cdf((np.log(up[j]) - mu[j] - a) / sigma[j])
             - stats.norm.cdf((np.log(lo[j]) - mu[j] - a) / sigma[j]))
        lp = lp + np.log(np.maximum(p, 1e-300))
    return lp.max() + math.log(np.trapezoid(np.exp(lp - lp.max()), a))


def ours(mu, sigma, lo, up, tau, lots=None):
    """(L,) the same from the model's integral. sigma and tau may be tensors with a gradient."""
    tensor = lambda x: x if torch.is_tensor(x) else T(x)
    n = len(mu)
    tau = tau if torch.is_tensor(tau) else T(np.broadcast_to(tau, n).copy())
    lots = torch.zeros(n, dtype=torch.long) if lots is None else torch.as_tensor(lots)
    return SharedEffectLikelihood().lot_log_likelihood(tensor(mu), tensor(sigma), tau, lots, T(lo), T(up))


def one_player(rng, n=10, sigma=0.8, tau=1.0, width=0.15):
    mu = rng.normal(3.0, 1.0, n)
    true = mu + rng.normal(0, tau) + rng.normal(0, sigma, n)
    return mu, np.full(n, sigma), np.exp(true - width), np.exp(true + width)


# ---- the integral ---------------------------------------------------------

@pytest.mark.parametrize("sigma,tau", [(0.8, 1.0), (0.3, 1.5), (0.05, 1.5), (1.4, 0.2), (0.05, 0.05)])
def test_the_integral_matches_brute_force(sigma, tau):
    player = one_player(np.random.default_rng(int(sigma * 100 + tau * 10)), sigma=sigma, tau=tau)
    assert ours(*player, tau).item() == pytest.approx(brute(*player, tau), abs=1e-5)


def test_the_integral_on_many_kinds_of_player():
    rng, worst = np.random.default_rng(0), 0.0
    for _ in range(25):
        sigma, tau, width = rng.choice([0.05, 0.1, 0.3, 0.8, 1.5]), rng.choice([0.05, 0.3, 0.8, 1.5]), rng.choice([0.02, 0.1, 0.3, 1.0])
        player = one_player(rng, int(rng.integers(2, 12)), sigma, tau, width)
        worst = max(worst, abs(ours(*player, tau).item() - brute(*player, tau)))
    assert worst < 1e-3


def test_a_player_priced_far_from_the_forecast_keeps_his_gradient():
    # Early in the training m can be many sigma from every bid.
    rng, n, h = np.random.default_rng(11), 3, 1e-5
    mu, sg = rng.normal(0.0, 4.0, n), rng.uniform(0.05, 3.0, n)
    lo = np.exp(rng.normal(0.0, 1.0, n))
    up = lo * np.exp(rng.uniform(0.02, 1.5, n))
    for tau in (0.3, 0.75, 1.4):
        s = T(sg).requires_grad_(True)
        ll = ours(mu, s, lo, up, tau)
        ll.sum().backward()
        assert ll.item() == pytest.approx(brute(mu, sg, lo, up, tau), abs=1e-4)
        for j in range(n):
            step = h * np.eye(n)[j]
            slope = (brute(mu, sg + step, lo, up, tau) - brute(mu, sg - step, lo, up, tau)) / (2 * h)
            assert s.grad[j].item() == pytest.approx(slope, rel=5e-3, abs=5e-3)


def test_the_gradient_in_tau():
    player, h = one_player(np.random.default_rng(7), sigma=0.4, tau=0.8), 1e-4
    tau = T(np.full(10, 0.8)).requires_grad_(True)
    ours(*player, tau).sum().backward()
    slope = (brute(*player, 0.8 + h) - brute(*player, 0.8 - h)) / (2 * h)
    assert tau.grad.sum().item() == pytest.approx(slope, rel=1e-3, abs=1e-4)


def test_without_a_shared_effect_the_teams_are_independent():
    rng = np.random.default_rng(5)
    a, b = one_player(rng, 5), one_player(rng, 5, sigma=0.4, tau=0.7)
    both = [np.concatenate(x) for x in zip(a, b)]
    got = ours(*both, np.repeat([0.0, 0.7], 5), np.repeat([0, 1], 5))
    alone = interval_log_prob(T(a[0]), T(a[1]), T(a[2]), T(a[3])).sum().item()
    assert got[0].item() == pytest.approx(alone, rel=1e-9)
    assert got[1].item() == pytest.approx(brute(*b, 0.7), abs=1e-5)


def test_the_order_of_the_rows_does_not_matter():
    rng = np.random.default_rng(4)
    parts = [one_player(rng, 5) for _ in range(6)]
    rows, lots, tau = [np.concatenate(x) for x in zip(*parts)], np.repeat(np.arange(6), 5), np.repeat(np.linspace(0.2, 1.2, 6), 5)
    p = rng.permutation(30)
    a, b = ours(*rows, tau, lots), ours(*(x[p] for x in rows), tau[p], lots[p] * 7 + 3)
    torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


def test_one_row_is_a_batch():
    assert torch.isfinite(ours([1.0], [0.7], [1.5], [4.0], 0.5)).all()


def test_players_the_whole_market_agrees_on_teach_tau():
    rng = np.random.default_rng(11)
    players, teams, tau0, sigma0 = 300, 8, 0.9, 0.35
    lots = np.repeat(np.arange(players), teams)
    v = rng.normal(0, tau0, players)[lots] + rng.normal(0, sigma0, len(lots))
    log_s, log_t = (torch.tensor(math.log(0.5), dtype=torch.float64, requires_grad=True) for _ in range(2))
    optimizer = torch.optim.Adam([log_s, log_t], lr=0.05)
    for _ in range(120):
        optimizer.zero_grad()
        n = len(lots)
        (-ours(np.zeros(n), log_s.exp().expand(n), np.exp(v - 0.05), np.exp(v + 0.05), log_t.exp().expand(n), lots).mean()).backward()
        optimizer.step()
    assert log_s.exp().item() == pytest.approx(sigma0, rel=0.12) and log_t.exp().item() == pytest.approx(tau0, rel=0.15)


# ---- one tau for each player ----------------------------------------------

def network(**kw):
    torch.manual_seed(0)
    return ValuationModel(player_dim=4, team_state_dim=2, auction_state_dim=3, num_role_features=2, num_teams=5,
                          tau_hidden_dims=(8,), **kw).eval()


def inputs(n=6):
    g = torch.Generator().manual_seed(0)
    return [torch.randn(n, 4, generator=g), torch.randn(n, 2, generator=g), torch.randint(0, 5, (n,), generator=g),
            torch.randn(n, 2, generator=g), torch.randn(n, 3, generator=g)]


def test_the_network_starts_at_its_settings():
    out = network(tau_init=0.5, mu_prior=50.0)(*inputs())
    assert np.allclose(out["tau"].detach(), 0.5) and np.allclose(out["mu"].detach(), math.log(50)) and np.allclose(out["log_phi"].detach(), 0)


def test_tau_belongs_to_the_player_and_not_to_the_team():
    m = network()
    torch.nn.init.normal_(m.shared.head.weight)
    player, roles, team, squad, auction = inputs()
    tau = m(player, roles, team, squad, auction)["tau"]
    torch.testing.assert_close(tau, m(player, roles, (team + 1) % 5, torch.randn_like(squad), auction)["tau"])
    # The home-ground numbers of a player differ between teams, so tau is averaged over them.
    lots = torch.tensor([4, 4, 4, 9, 9, 9])
    shared = m(player, roles, team, squad, auction, lot_index=lots)["tau"]
    assert torch.allclose(shared[:3], tau[:3].mean()) and torch.allclose(shared[3:], tau[3:].mean())


def test_lot_average():
    v = torch.tensor([[1.0], [3.0], [10.0]])
    out = lot_average(v, torch.tensor([7, 7, 2]))
    torch.testing.assert_close(out, torch.tensor([[2.0], [2.0], [10.0]]))


# ---- batches of whole players ----------------------------------------------

def test_a_player_is_another_lot_in_another_auction():
    f = pd.DataFrame({"auction_year": [2024, 2024, 2025, 2025, 2024],
                      "playerId": [1, 1, 1, 2, 2]})
    ids = lot_ids(f)
    assert ids[0] == ids[1]
    assert len(set(ids)) == 4


@pytest.mark.parametrize("drop_last", [False, True])
def test_batches_hold_whole_players(drop_last):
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


def test_the_seed_fixes_the_batches():
    lots = np.repeat(np.arange(40), 8)
    s = LotBatchSampler(lots, batch_size=64, shuffle=True)
    torch.manual_seed(1); a = list(s)
    torch.manual_seed(1); b = list(s)
    torch.manual_seed(2); c = list(s)
    assert a == b and a != c
    assert s.lots_per_batch == 8 and len(s) == 5
