"""The learner: what it may see, what it may do, and one update."""

import ast
import copy
from pathlib import Path

import torch

from squad_rl.agent import Agent, Learned
from squad_rl.config import make
from squad_rl.evaluate import pick
from squad_rl.observe import Observer
from squad_rl.ppo import Trainer
from squad_rl.reward import Reward
from squad_rl.rivals import Draws
from squad_rl.simulator import Simulator


def started(parts, n=32, seed=0):
    cfg, pool, valuation, *_ = parts
    torch.manual_seed(seed)
    return Simulator(pool, valuation, cfg).start(*pick(pool, n), Draws.sample(n, pool.num_players, pool.teams, cfg.rivals))


def test_the_actor_cannot_see_the_hidden_limits(parts):
    _, _, _, observer, _ = parts
    sim = started(parts)
    a = observer(sim)
    sim.draws = Draws.sample(32, sim.pool.num_players, sim.pool.teams, sim.cfg.rivals)
    sim._call()
    b = observer(sim)
    assert all(torch.equal(a[k], b[k]) for k in ("ours", "rivals", "rest")) and not torch.equal(a["hidden"], b["hidden"])


def test_the_order_of_rivals_does_not_matter(parts):
    cfg, _, _, observer, _ = parts
    seen = observer(started(parts))
    agent = Agent(observer.widths, cfg.learn)
    mixed = {**seen, "rivals": seen["rivals"][:, torch.randperm(9)]}
    assert torch.allclose(agent.choices(seen)[0].logits, agent.choices(mixed)[0].logits, atol=1e-5)
    assert torch.allclose(agent.worth(seen), agent.worth(mixed), atol=1e-5)


def test_what_it_sees_is_finite_to_the_end(parts):
    cfg, _, _, observer, _ = parts
    sim, policy = started(parts), None
    policy = Learned(Agent(observer.widths, cfg.learn), observer, best=False)
    while not sim.done.all():
        assert all(torch.isfinite(x).all() for x in observer(sim).values())
        sim.step(policy.bid(sim))


def test_learning_moves_the_policy_and_repeats(parts):
    cfg = copy.deepcopy(parts[0])
    cfg.learn.envs, cfg.learn.steps = 16, 400
    got = []
    for _ in range(2):
        t = Trainer(*parts[1:4], Reward(parts[1], cfg), cfg, seed=0)
        before = [p.clone() for p in t.agent.actor.parameters()]
        row = t.update()
        assert row["auctions"] > 0 and any(not torch.equal(a, b) for a, b in zip(before, t.agent.actor.parameters()))
        got.append(row["reward"])
    assert got[0] == got[1]


def test_the_critic_learns_from_lots_on_which_we_cannot_bid(parts):
    """A penalty at the end of an auction we could no longer bid in must reach the critic, or nothing can learn to avoid it."""
    cfg = copy.deepcopy(parts[0])
    cfg.learn.envs, cfg.learn.steps, cfg.learn.epochs, cfg.learn.minibatches = 4, 20, 1, 1
    t = Trainer(*parts[1:4], Reward(parts[1], cfg), cfg, seed=0)
    d, _ = t.collect()
    d["can"][:] = False
    d["credit"] = d["credit"] - 50.0
    t.collect = lambda: (d, torch.zeros(1, 4))
    seen = d["seen"]
    critic, actor = t.agent.worth(seen).mean().item(), [p.clone() for p in t.agent.act.parameters()]
    t.update()
    assert t.agent.worth(seen).mean().item() < critic
    assert all(torch.equal(a, b) for a, b in zip(actor, t.agent.act.parameters()))


def test_unknown_settings_stop_the_run():
    import pytest
    with pytest.raises(KeyError):
        make({"reward": {"kapa": 1}})


def test_nothing_is_imported_from_the_rest_of_the_repository():
    here = Path(__file__).resolve().parents[1]
    allowed = {"squad_rl", "torch", "numpy", "pandas", "scipy", "pytest"}
    import sys
    for f in here.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
            for n in names:
                top = n.split(".")[0]
                assert top in allowed or top in sys.stdlib_module_names, f"{f.name} imports {n}"
