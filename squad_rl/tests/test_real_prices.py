"""At real prices: an ordinary seat repeats the real auction, and nobody gets a player below what he really cost."""

import torch

from squad_rl.evaluate import play
from squad_rl.policies import FixedQuantile, Ordinary
from squad_rl.real_prices import RealBids
from squad_rl.rivals import Draws
from squad_rl.simulator import Simulator


def replay(parts, policy):
    cfg, pool, valuation = parts[0], parts[1], parts[2]
    g = torch.Generator().manual_seed(0)
    one = torch.zeros(1, dtype=torch.long)
    real = play(Simulator(pool, valuation, cfg), Ordinary(), one, one, Draws.sample(1, pool.num_players, pool.teams, cfg.rivals, g))
    paid = real["price"][0]
    buyer = torch.where(paid > 0, real["owner"][0], -1)
    seats, sim = torch.arange(pool.teams), Simulator(pool, valuation, cfg)
    bids = RealBids(Draws.sample(pool.teams, pool.num_players, pool.teams, cfg.rivals, g), paid, buyer, pool.base[0])
    bids.sim = sim
    return paid, buyer, play(sim, policy, torch.zeros_like(seats), seats, bids), seats


def test_an_ordinary_seat_repeats_the_real_auction(parts):
    paid, buyer, end, _ = replay(parts, Ordinary())
    sold = buyer >= 0
    assert (end["owner"][:, sold] == buyer[sold]).float().mean() > 0.97
    assert torch.allclose(end["price"][:, sold].median(0).values, paid[sold], rtol=0.02)


def test_nobody_gets_a_player_below_his_real_price(parts):
    paid, buyer, end, seats = replay(parts, FixedQuantile(0.9))
    ours = (end["owner"] == seats[:, None]) & (end["price"] > 0)
    assert ours.any()
    assert (end["price"][ours] >= paid.expand_as(ours)[ours] * 0.998).all()
