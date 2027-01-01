"""
Play frozen policies and compare them on the same auctions: same scenario, same seat, same draws.

`play` runs auctions to their end; `compare` reports the difference to ordinary bidding with a standard error.
"""

import torch

from squad_rl.rivals import Draws
from squad_rl.simulator import Simulator


def pick(pool, n, generator=None):
    """Random auctions and random seats."""
    d = pool.device
    return torch.randint(pool.size, (n,), generator=generator, device=d), torch.randint(pool.teams, (n,), generator=generator, device=d)


def play(sim, policy, scenario, seat, draws=None, watch=None):
    """Whole auctions under one policy. watch(sim, bid) is called before every sale. Returns the final state."""
    p = sim.pool
    draws = draws or Draws.sample(len(seat), p.num_players, p.teams, sim.cfg.rivals, device=p.device)
    sim.start(scenario, seat, draws)
    while not bool(sim.done.all()):
        bid = policy.bid(sim)
        if watch:
            watch(sim, bid)
        sim.step(bid)
    return {**sim.to_dict(), "draws": draws}


def summary(end, reward):
    """(N,) numbers of every finished auction."""
    r, info = reward(end["scenario"], end["seat"], end["owner"], details=True)
    rows = torch.arange(len(r), device=r.device)
    q, seat = info["squads"], end["seat"]
    bought = (end["price"] > 0) & (end["owner"] == seat[:, None])
    useful = q["plays"][rows, seat] | q["backup"][rows, seat]
    idle = torch.zeros_like(bought).scatter(1, q["index"][rows, seat], q["member"][rows, seat] & ~useful)
    return dict(reward=r, D=info["D"], ours=info["ours"], rivals=info["rivals"], incomplete=(info["missing"] > 0).float(),
                size=q["size"][rows, seat], money_left=end["purse"][rows, seat], drained=end["drained"],
                stuck=(idle & bought).sum(1).float())


def compare(pool, valuation, reward, cfg, policies, n=512, seed=1, main_case=True):
    """{name: {number: (mean, its difference to the first policy, standard error of that difference)}}"""
    from dataclasses import replace
    g = torch.Generator(pool.device).manual_seed(seed)
    scenario, seat = pick(pool, n, g)
    draws = Draws.sample(n, pool.num_players, pool.teams, replace(cfg.rivals, main_case=main_case), g, pool.device)
    out, first = {}, None
    for name, policy in policies.items():
        x = summary(play(Simulator(pool, valuation, cfg), policy, scenario, seat, draws), reward)
        first = first or x
        out[name] = {k: (float(v.mean()), float((v - first[k]).mean()), float((v - first[k]).std() / n ** 0.5)) for k, v in x.items()}
    return out
