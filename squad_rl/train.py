"""
Train the bidder and compare it with simple rules on auctions it never saw.

    python -m squad_rl.train --updates 100 --out outputs/first_run

Without real inputs it runs on made-up auctions (standins.py), which test the method and nothing else.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from squad_rl.actions import reading
from squad_rl.agent import Agent, Learned
from squad_rl.build import build
from squad_rl.config import as_dict, load
from squad_rl.evaluate import compare, pick, play
from squad_rl.policies import FixedQuantile, ImpactRule, Ordinary
from squad_rl.ppo import Trainer
from squad_rl.reward import Scale
from squad_rl.simulator import Simulator


def what_it_does(pool, valuation, cfg, policy, n=256):
    """How often a frozen agent passes, waits for a bargain, targets and pushes, by how good the player is."""
    count = torch.zeros(2, 4)
    cut = torch.nanquantile(torch.where(pool.for_sale, pool.value, torch.nan), 0.75, dim=1)

    def watch(sim, bid):
        can = sim.our(sim.can_bid)
        good = (pool.value[sim.scenario, sim.lot] >= cut[sim.scenario]).long()
        what = torch.where(bid < sim.base * (1 - 1e-6), 0, reading(*policy.log))           # a bid below the base price is a pass
        count.index_put_((good[can], what[can]), torch.ones(int(can.sum())), accumulate=True)

    play(Simulator(pool, valuation, cfg), policy, *pick(pool, n), watch=watch)
    share = (count / count.sum(1, keepdim=True)).tolist()
    return {who: dict(zip(("pass", "bargain", "target", "push"), (round(x, 3) for x in row))) for who, row in zip(("others", "best quarter"), share)}


def report(agent, scale, unit, cfg, n=512):
    """The agent against simple rules, on made-up auctions that were not used in training."""
    results = {}
    for kind in ("mini", "mega"):
        other = "mega" if kind == "mini" else "mini"
        pool, valuation, observer, reward = build(cfg, **{kind: 16, other: 0}, seed=2)
        reward.scale, observer.unit = scale, unit
        observer.bind(valuation)
        torch.manual_seed(0)
        learned, drawn = Learned(agent, observer), Learned(agent, observer, best=False)
        policies = {"ordinary": Ordinary(), "always the median": FixedQuantile(0.5), "always q = 0.7": FixedQuantile(0.7), "Impact rule": ImpactRule(),
                    "learned": learned, "learned, drawn": drawn}
        results[kind] = {"compared": compare(pool, valuation, reward, cfg, policies, n=n), "behaviour": what_it_does(pool, valuation, cfg, drawn)}
        print(f"\n{kind}, made-up auctions not used in training (mean, and difference to ordinary bidding +- standard error)")
        for name, r in results[kind]["compared"].items():
            print(f"  {name:18s}" + "  ".join(f"{k} {r[k][0]:7.2f} ({r[k][1]:+.2f} +- {r[k][2]:.2f})" for k in ("reward", "D", "incomplete", "drained", "stuck")))
        print("  behaviour", results[kind]["behaviour"])
    return results


def load_agent(path, cfg, widths):
    """(agent, scale, unit) of a finished run."""
    x = torch.load(path, weights_only=True)
    agent = Agent(widths, cfg.learn)
    agent.load_state_dict(x["agent"])
    return agent, Scale(**x["scale"]), torch.tensor(x["unit"])


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--config")
    a.add_argument("--updates", type=int)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--auctions", type=int, default=32, help="made-up auctions of each kind to train on")
    a.add_argument("--test", type=int, default=512, help="auctions played per policy in the comparison")
    a.add_argument("--load", help="an agent.pt: only run the comparison again")
    a.add_argument("--out", default="outputs/run")
    a = a.parse_args()
    cfg, out = load(a.config), Path(a.out)
    cfg.learn.updates = a.updates or cfg.learn.updates
    out.mkdir(parents=True, exist_ok=True)

    if a.load:
        widths = build(cfg, mini=1, mega=0)[2].widths
        (out / "results.json").write_text(json.dumps(report(*load_agent(a.load, cfg, widths), cfg, a.test), indent=1))
        return
    parts = build(cfg, mini=a.auctions, mega=a.auctions, seed=1)
    trainer, start = Trainer(*parts, cfg, seed=a.seed), time.time()
    for u in range(cfg.learn.updates):
        trainer.anneal(u / cfg.learn.updates)
        row = trainer.update()
        if u % 10 == 0 or u == cfg.learn.updates - 1:
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    took = time.time() - start
    scale = trainer.reward.scale
    torch.save({"agent": trainer.agent.state_dict(), "config": as_dict(cfg), "scale": vars(scale), "unit": float(trainer.observer.unit)}, out / "agent.pt")

    results = {"training": {"seconds": took, "lots": trainer.lots, "auctions": sum(r["auctions"] for r in trainer.history)}, **report(trainer.agent, scale, trainer.observer.unit, cfg, a.test)}
    (out / "history.json").write_text(json.dumps(trainer.history))
    (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
