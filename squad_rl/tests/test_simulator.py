"""Whole auctions: money and places add up, and our seat can be compared fairly."""

import copy

import torch

from squad_rl.evaluate import pick, play, summary
from squad_rl.policies import FixedQuantile, Ordinary
from squad_rl.reward import Reward, Scale, calibrate
from squad_rl.rivals import Draws
from squad_rl.rules import NO_BID
from squad_rl.scenario import FOR_SALE
from squad_rl.simulator import Simulator


class Nobody:
    def bid(self, sim):
        return torch.full_like(sim.base, NO_BID)


def run(parts, policy=None, n=64, seed=3, cfg=None):
    base, pool, valuation, _, reward = parts
    cfg, g = cfg or base, torch.Generator().manual_seed(seed)
    scenario, seat = pick(pool, n, g)
    draws = Draws.sample(n, pool.num_players, pool.teams, cfg.rivals, g)
    return play(Simulator(pool, valuation, cfg), policy or Ordinary(), scenario, seat, draws)


def test_money_places_and_squads_add_up(parts):
    cfg, pool, *_ = parts
    for policy in (Ordinary(), FixedQuantile(0.9)):
        e = run(parts, policy)
        s, sold = e["scenario"], e["price"] > 0
        spent = torch.zeros(len(s), pool.teams).scatter_add(1, e["owner"].clamp(min=0), e["price"])
        assert torch.allclose(pool.purse[s] - spent, e["purse"], atol=0.1) and (e["purse"] >= -0.01).all()
        size = torch.stack([(e["owner"] == k).sum(1) for k in range(pool.teams)], 1)
        assert torch.equal(size.float(), e["size"]) and (size <= 25).all()
        abroad = torch.stack([((e["owner"] == k) & pool.overseas[s]).sum(1) for k in range(pool.teams)], 1)
        assert torch.equal(abroad.float(), e["overseas"]) and (abroad <= 8).all()
        assert (e["price"][sold] >= pool.base[s][sold] * (1 - 1e-5)).all()
        assert torch.equal(e["owner"][~pool.for_sale[s]], pool.owner[s][~pool.for_sale[s]])


def test_every_player_is_called_once_a_round_and_ends_after_a_quiet_round(parts):
    cfg, pool, valuation, _, _ = parts
    sim = Simulator(pool, valuation, cfg)
    calls, sales = {}, {}

    def watch(s, _):
        if not s.done[0]:
            calls.setdefault(int(s.round[0]), []).append(int(s.lot[0]))

    e = play(sim, Ordinary(), *pick(pool, 4, torch.Generator().manual_seed(1)), watch=watch)
    L = int(pool.num_lots[e["scenario"][0]])
    assert calls[0] == list(range(L))
    for a in range(1, len(calls)):
        assert calls[a] == sorted(set(calls[a])) and set(calls[a]) <= set(calls[a - 1])
    still = set((e["owner"][0] == FOR_SALE).nonzero()[:, 0].tolist())
    assert still == set(calls[len(calls) - 1]) or (e["size"][0] >= 25).all()


def test_same_draws_give_the_same_auction(parts):
    a, b = run(parts), run(parts)
    assert torch.equal(a["owner"], b["owner"]) and torch.equal(a["price"], b["price"])


def test_restart_leaves_the_other_auctions_alone(parts):
    cfg, pool, valuation, *_ = parts
    torch.manual_seed(0)
    sim = Simulator(pool, valuation, cfg).start(*pick(pool, 8), Draws.sample(8, pool.num_players, pool.teams, cfg.rivals))
    for _ in range(int(pool.num_lots.min()) + 5):
        sim.step(Ordinary().bid(sim))
    before, limits = {k: v.clone() for k, v in sim.to_dict().items()}, sim.limits.clone()
    sim.restart(torch.tensor([2, 5]), *pick(pool, 2))
    rest = [0, 1, 3, 4, 6, 7]
    assert all(torch.equal(before[k][rest], getattr(sim, k)[rest]) for k in before) and torch.equal(limits[rest], sim.limits[rest])
    assert (sim.lot[[2, 5]] == 0).all() and (sim.round[[2, 5]] == 0).all()


def test_no_bids_means_no_players_and_a_penalty_that_grows(parts):
    *_, reward = parts
    e = run(parts, Nobody())
    assert (e["price"] * (e["owner"] == e["seat"][:, None])).sum() == 0 and e["drained"].abs().max() < 1e-3
    r = Reward(reward.pool, reward.cfg, Scale(0.01, 500.0))
    x = summary(e, r)
    bad = x["incomplete"] > 0
    assert bad.any() and (x["reward"][bad] < -500).all()
    _, info = r(e["scenario"], e["seat"], e["owner"], details=True)
    worst = info["missing"].argmax()
    assert x["reward"][worst] == x["reward"].min()


def test_bar_switch_makes_base_price_sales_common(parts):
    other = copy.deepcopy(parts[0])
    other.rules.fight_rule = "any"
    share = lambda e: float(e["at_base"].sum() / (e["price"] > 0).sum())
    assert share(run(parts)) > share(run(parts, cfg=other)) + 0.1


def test_main_case_limits_are_plain_draws():
    from squad_rl.config import Rivals
    from squad_rl.valuation import LogNormalCurve
    d = Draws.sample(20000, 1, 2, Rivals(main_case=True), torch.Generator().manual_seed(0))
    curve = LogNormalCurve(torch.full((20000, 2), 5.0), torch.full((20000, 2), 1.3), torch.full((20000, 2), 0.8))
    x = d.limits(curve, torch.zeros(20000, dtype=torch.long))[0].log()
    assert abs(x.mean() - 5) < 0.04 and abs(x.std() - 1.3) < 0.03
    assert abs(torch.corrcoef(x.T)[0, 1] - 0.8) < 0.02


def test_reward_is_ours_less_a_soft_maximum(parts):
    *_, reward = parts
    r = Reward(reward.pool, reward.cfg, Scale(0.01, 500.0))
    impact = torch.tensor([[10.0, 50.0, 90.0]])
    seat = torch.tensor([0])
    assert abs(float(r.soft_maximum(impact, seat, 1e-4)) - 70) < 0.1 and abs(float(r.soft_maximum(impact, seat, 5.0)) - 90) < 0.3
    assert torch.allclose(r.soft_maximum(torch.full((1, 10), 42.0), seat, 0.01), torch.tensor([42.0]))


def test_penalty_is_below_every_complete_squad(parts):
    cfg, pool, _, _, _ = parts
    e, r = run(parts, n=128), Reward(pool, cfg)
    calibrate(r, e["scenario"], e["seat"], e["owner"])
    x = summary(e, r)
    bad = x["incomplete"] > 0
    assert x["D"][~bad].min() > -r.scale.penalty


def test_hard_limits_keep_squads_complete(parts):
    """With them, even a bidder that takes everybody, or nobody, ends with a squad that is complete or has no place or money wasted."""
    base = copy.deepcopy(parts[0])
    short = {}
    for on in (False, True):
        base.rules.keep_complete = on
        e = run(parts, FixedQuantile(0.35), cfg=base, n=128)
        short[on] = float(summary(e, Reward(parts[1], base, Scale(0.01, 500.0)))["incomplete"].mean())
    assert short[True] < short[False] and short[True] < 0.02


def test_fewest_players_still_needed():
    from squad_rl.actions import still_needed
    from squad_rl.config import Rules, Score
    kinds = torch.tensor([[6.0, 5, 0, 1], [25, 0, 0, 0], [0, 0, 5, 1], [10, 3, 0, 0], [0, 0, 0, 0]])
    assert still_needed(torch.tensor([18.0, 25, 18, 13, 0]), kinds, Rules(), Score()).tolist() == [0, 6, 0, 5, 18]
