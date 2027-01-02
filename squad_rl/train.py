"""
Train the bidder and compare it with simple rules on auctions it never saw.

    python -m squad_rl.train --updates 100 --out outputs/first_run

    python -m squad_rl.train --results <final-results/results> --steps <bid_increments.csv> --impact <cape_impact output> --out outputs/real

Without real inputs it runs on made-up auctions (standins.py), which test the method and nothing else. With them it trains on
varied copies of earlier auctions (--train) and is compared on later ones it never saw (--test-on).
"""

import argparse
import json
import time
from pathlib import Path

import torch

from squad_rl.actions import reading
from squad_rl.agent import Agent, Learned
from squad_rl.build import build
from squad_rl.config import as_dict, load, make
from squad_rl.evaluate import compare, pick, play
from squad_rl.policies import FixedQuantile, ImpactRule, Ordinary
from squad_rl.ppo import Trainer
from squad_rl.reward import Scale
from squad_rl.simulator import Simulator
from squad_rl.standins import make_pool
from squad_rl.tables import bid_steps
from squad_rl.tables import load as load_real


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


def made_up(cfg):
    """{name: pool, valuation} of made-up auctions that are not used in training."""
    return {f"{kind}, made up": make_pool(cfg, **{kind: 16, other: 0}, seed=2) for kind, other in (("mini", "mega"), ("mega", "mini"))}


def real_ones(cfg, a, years, copies=0):
    return load_real(a.results, cfg, years=tuple(years), steps=bid_steps(a.steps) if a.steps else None, impact=a.impact, copies=copies)[:2]


def report(agent, scale, unit, cfg, tests, n=512):
    """The agent against simple rules on `tests`, {name: (pool, valuation)}."""
    results = {}
    for test, given in tests.items():
        pool, valuation, observer, reward = build(cfg, *given)
        reward.scale, observer.unit = scale, unit
        observer.bind(valuation)
        torch.manual_seed(0)
        learned, drawn = Learned(agent, observer), Learned(agent, observer, best=False)
        policies = {"ordinary": Ordinary(), "always the median": FixedQuantile(0.5), "always q = 0.7": FixedQuantile(0.7), "Impact rule": ImpactRule(),
                    "learned": learned, "learned, drawn": drawn}
        results[test] = {"compared": compare(pool, valuation, reward, cfg, policies, n=n), "behaviour": what_it_does(pool, valuation, cfg, learned)}
        print(f"\n{test}, not used in training (mean, and difference to ordinary bidding +- standard error)")
        for name, r in results[test]["compared"].items():
            print(f"  {name:18s}" + "  ".join(f"{k} {r[k][0]:7.2f} ({r[k][1]:+.2f} +- {r[k][2]:.2f})" for k in ("reward", "D", "incomplete", "size", "drained", "stuck")))
        print("  behaviour", results[test]["behaviour"])
    return results


def load_agent(path, cfg, widths):
    """(agent, scale, unit) of a finished run."""
    x = torch.load(path, weights_only=True)
    agent = Agent(widths, make(x["config"]).learn)              # the size it was trained with
    agent.load_state_dict(x["agent"])
    return agent, Scale(**x["scale"]), torch.tensor(x["unit"])


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--config")
    a.add_argument("--updates", type=int)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--auctions", type=int, default=32, help="made-up auctions of each kind to train on, or varied copies of each real one")
    a.add_argument("--test", type=int, default=512, help="auctions played per policy in the comparison")
    a.add_argument("--load", help="an agent.pt: only run the comparison again")
    a.add_argument("--out", default="outputs/run")
    a.add_argument("--results", help="real auctions: the valuation model's result tables")
    a.add_argument("--steps", help="real auctions: the table of bid steps")
    a.add_argument("--impact", help="real auctions: what cape_impact.py wrote")
    a.add_argument("--train", type=int, nargs="+", default=[2022, 2023, 2024])
    a.add_argument("--test-on", type=int, nargs="+", default=[2025, 2026, 2027])
    a = a.parse_args()
    if bool(a.results) != bool(a.impact):
        raise SystemExit("real auctions need both --results and --impact")
    if a.results and set(a.train) & set(a.test_on):
        raise SystemExit("an auction is in both --train and --test-on")
    cfg, out = load(a.config), Path(a.out)
    cfg.learn.updates = a.updates or cfg.learn.updates
    out.mkdir(parents=True, exist_ok=True)

    tests = {str(y): real_ones(cfg, a, [y]) for y in a.test_on} if a.results else made_up(cfg)
    if a.load:
        widths = build(cfg, mini=1, mega=0)[2].widths
        (out / "results.json").write_text(json.dumps(report(*load_agent(a.load, cfg, widths), cfg, tests, a.test), indent=1))
        return
    parts = build(cfg, *real_ones(cfg, a, a.train, copies=a.auctions)) if a.results else build(cfg, mini=a.auctions, mega=a.auctions, seed=1)
    trainer, start = Trainer(*parts, cfg, seed=a.seed), time.time()
    for u in range(cfg.learn.updates):
        trainer.anneal(u / cfg.learn.updates)
        row = trainer.update()
        if u % 10 == 0 or u == cfg.learn.updates - 1:
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    took = time.time() - start
    scale = trainer.reward.scale
    torch.save({"agent": trainer.agent.state_dict(), "config": as_dict(cfg), "scale": vars(scale), "unit": float(trainer.observer.unit)}, out / "agent.pt")

    results = {"training": {"seconds": took, "lots": trainer.lots, "auctions": sum(r["auctions"] for r in trainer.history)}, **report(trainer.agent, scale, trainer.observer.unit, cfg, tests, a.test)}
    (out / "history.json").write_text(json.dumps(trainer.history))
    (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
