"""
Proximal policy optimisation with a choice (pass, base price, bid) and a number (q).

The reward comes once, at the end, and is not discounted. Auctions that end are replaced at once by new
ones, so every update sees auctions of all stages. The actor learns only from lots on which we can bid. The critic learns
from all of them: a full squad that lacks a keeper waits hundreds of lots for its penalty, and only the critic's
prediction on those lots carries it back to the bids that caused it.
"""

import time

import torch

from squad_rl.actions import highest_bid
from squad_rl.agent import Agent
from squad_rl.evaluate import pick, play
from squad_rl.policies import Ordinary
from squad_rl.reward import calibrate
from squad_rl.rivals import Draws
from squad_rl.simulator import Simulator


class Trainer:
    def __init__(self, pool, valuation, observer, reward, cfg, seed=0):
        torch.manual_seed(seed)
        self.pool, self.observer, self.reward, self.cfg, self.c = pool, observer, reward, cfg, cfg.learn
        self.agent = Agent(observer.widths, cfg.learn).to(pool.device)
        self.opt = torch.optim.Adam(self.agent.parameters(), lr=self.c.lr, eps=1e-5)
        n = self.c.envs
        if reward.scale is None:
            trial = play(Simulator(pool, valuation, cfg), Ordinary(), *pick(pool, n))
            calibrate(reward, trial["scenario"], trial["seat"], trial["owner"])
        self.unit = reward.scale.beta                           # rewards in spreads of team Impact
        self.sim = Simulator(pool, valuation, cfg).start(*pick(pool, n), Draws.sample(n, pool.num_players, pool.teams, cfg.rivals, device=pool.device))
        self.seen = observer(self.sim)
        self.history, self.lots = [], 0

    def collect(self):
        sim, T, N = self.sim, self.c.steps, self.c.envs
        kept, finished = [], []
        for _ in range(T):
            seen = self.seen
            with torch.no_grad():
                worth = self.agent.worth(seen)
            choice, q, logp = self.agent.sample(seen)
            can = sim.our(sim.can_bid)
            sim.step(highest_bid(sim, choice, q))
            r, end = torch.zeros(N, device=self.pool.device), sim.done.clone()
            at = end.nonzero()[:, 0]
            if len(at):
                value, info = self.reward(sim.scenario[at], sim.seat[at], sim.owner[at], details=True)
                r[at] = value * self.unit
                finished.append(torch.stack([value, (info["missing"] > 0).float(), info["ours"], info["rivals"]], 1))
                sim.restart(at, *pick(self.pool, len(at)))
            kept.append(dict(seen=seen, choice=choice, q=q, logp=logp, worth=worth, r=r, end=end, can=can))
            self.seen = self.observer(sim)
        with torch.no_grad():
            after = self.agent.worth(self.seen)
        credit = torch.zeros(N, device=self.pool.device)
        for k in reversed(kept):
            go = (~k["end"]).float()
            credit = k["r"] + self.c.gamma * after * go - k["worth"] + self.c.gamma * self.c.lam * go * credit
            k["credit"], after = credit, k["worth"]
        flat = {n: torch.cat([k[n] for k in kept]) for n in ("choice", "q", "logp", "worth", "credit", "can")}
        flat["seen"] = {n: torch.cat([k["seen"][n] for k in kept]) for n in self.seen}
        return flat, torch.cat(finished) if finished else torch.zeros(0, 4)

    def update(self):
        start = time.time()
        d, finished = self.collect()
        middle = time.time()
        use = d["can"].nonzero()[:, 0]
        credit = d["credit"][use]
        goal = (d["worth"] + d["credit"])
        mean, std = (credit.mean(), credit.std() + 1e-8) if len(use) > 1 else (0.0, 1.0)
        params = list(self.agent.parameters())
        stop, kl = not len(finished), torch.zeros(())           # before the first rewards there is nothing to learn a bid from
        for _ in range(self.c.epochs):
            for ix in torch.randperm(len(goal), device=goal.device).chunk(self.c.minibatches):
                can = d["can"][ix].float()
                over = lambda x: (x * can).sum() / can.sum().clamp(min=1)
                seen = {n: x[ix] for n, x in d["seen"].items()}
                which, quantile = self.agent.choices(seen)
                logp = self.agent.log_prob(which, quantile, d["choice"][ix], d["q"][ix])
                change = logp - d["logp"][ix]
                with torch.no_grad():
                    kl = over(change.exp() - 1 - change)
                stop = stop or bool(kl > self.c.target_kl)
                a = (d["credit"][ix] - mean) / std
                ratio = change.exp()
                gain = over(torch.minimum(ratio * a, ratio.clamp(1 - self.c.clip, 1 + self.c.clip) * a))
                spread = over(self.c.entropy_choice * which.entropy() + self.c.entropy_quantile * which.probs[:, 2].detach() * quantile.entropy())
                miss = torch.nn.functional.huber_loss(self.agent.worth(seen), goal[ix], delta=2.0)
                loss = self.c.value_weight * miss - (0.0 if stop else gain + spread)
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, self.c.max_grad)
                self.opt.step()
        self.lots += len(d["can"])
        explained = 1 - d["credit"].var() / goal.var()
        row = dict(update=len(self.history) + 1, lots=self.lots, auctions=len(finished), reward=float(finished[:, 0].mean()) if len(finished) else float("nan"),
                   incomplete=float(finished[:, 1].mean()) if len(finished) else float("nan"), kl=float(kl), critic=float(explained),
                   choices=[round(float((d["choice"][use] == i).float().mean()), 3) for i in range(3)], q=float(d["q"][use][d["choice"][use] == 2].mean()),
                   play_s=middle - start, learn_s=time.time() - middle)
        self.history.append(row)
        return row

    def anneal(self, done):
        for g in self.opt.param_groups:
            g["lr"] = self.c.lr * max(1 - done, 0.05)
