"""
Squads scored on what their players really did in the season after the auction. Never used in training.

    python -m squad_rl.season_result --results ... --steps ... --impact ... --snapshots ... --balls ... --engine ... --agents run1/agent.pt run2/agent.pt

The playing 12 and the order of the backups are the ones picked before the season, so there is no hindsight in the choice.
Then, with every player's real IPL balls and Impact that season, counted from the average IPL ball of the season:

    balls      a player brings his real balls per match of his real team, so matches he missed count as none
    too many   if the 12 brought more than 120 balls a match, all are scaled down
    too few    the rest goes to the squad's other players, best backup first, up to their own real balls,
               and what is left after them to a weak player

Somebody nobody signed in reality has no season. Two readings, because the truth is in between:

    none       he brings no balls, as if he could not have played: his place goes to the backups or a weak player
    elsewhere  he brings the balls expected of him, at his Impact per ball in other T20 between this auction and the next
               (a weak player's if he had fewer than 60 balls), less what the players of both gained outside the IPL
               that year. Generous still: nobody signed him, and he is given a full season
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from squad_rl.agent import Learned
from squad_rl.build import build
from squad_rl.cape_impact import CUTOFF, IPL, one_name
from squad_rl.config import load as load_config
from squad_rl.evaluate import pick, play
from squad_rl.policies import FixedQuantile, ImpactRule, Ordinary
from squad_rl.rivals import Draws
from squad_rl.simulator import Simulator
from squad_rl.tables import bid_steps, load, players_of, read
from squad_rl.train import load_agent

FEWEST = 60


def real_season(year, snapshots, balls, cape):
    """
    season: {role: (players x matches) balls and Impact} of IPL `year`, matches: of each match its two teams, team: of each player
    his team, elsewhere: {role: balls and Impact} in all other T20 between this auction and the next, and easier: {role: by how much
    the same players' Impact per ball was higher there than in the IPL}.
    """
    table = pd.read_parquet(Path(snapshots) / f"{year + 1}.parquet")
    d = balls.loc[table.index]
    ipl = table.index[(d["competition"] == IPL) & (d["match_date"].dt.year == year)]
    after = table.index[d["match_date"] >= pd.Timestamp(CUTOFF[year])]
    after = after.difference(ipl)
    out = {"season": {}, "elsewhere": {}, "easier": {}}
    for role, f in (("bat", cape.batting_values), ("bowl", cape.bowling_values)):
        x = f(balls, table, rows=ipl, by=["match_uid"])[["Balls", "Impact"]].reset_index()
        x.columns = ["player", "match", "Balls", "Impact"]
        x["player"] = one_name(x["player"].astype(str))
        x = x.astype({"match": str, "Balls": float, "Impact": float})
        out["season"][role] = {c: x.pivot_table(index="player", columns="match", values=c, aggfunc="sum", fill_value=0.0) for c in ("Balls", "Impact")}
        y = f(balls, table, rows=after)[["Balls", "Impact"]]
        y.index = one_name(pd.Series(y.index.astype(str))).to_numpy()
        y = out["elsewhere"][role] = y.groupby(level=0).sum()
        x = x.groupby("player")[["Balls", "Impact"]].sum()
        both = x.join(y, rsuffix="_other", how="inner").query(f"Balls >= {FEWEST} and Balls_other >= {FEWEST}")
        gain = both["Impact_other"] / both["Balls_other"] - both["Impact"] / both["Balls"]
        weight = 1 / (1 / both["Balls"] + 1 / both["Balls_other"])
        out["easier"][role] = float((gain * weight).sum() / weight.sum())
    s = d.loc[ipl]
    side = pd.concat([s[["batsman", "batting_team", "match_uid"]].set_axis(["player", "team", "match"], axis=1), s[["bowler", "bowling_team", "match_uid"]].set_axis(["player", "team", "match"], axis=1)])
    side = side.astype({"player": str, "team": str}).drop_duplicates()
    side["player"] = one_name(side["player"])
    out["team"] = side.groupby("player")["team"].agg(lambda t: t.mode().iat[0])
    side["match"] = side["match"].astype(str)
    out["matches"] = side.drop_duplicates(["team", "match"])[["team", "match"]]
    return out


def brought(players, real, weight):
    """
    (P, 4) bat rate, bat balls, bowl rate, bowl balls per match that each player brings. weight: a Series, how often each match counts
    (ones, or a resample of the season).
    """
    count = real["matches"].assign(w=real["matches"]["match"].map(weight)).groupby("team")["w"].sum()
    matches = players["player"].map(real["team"]).map(count).to_numpy(float)
    out = []
    for role in ("bat", "bowl"):
        t = real["season"][role]
        w = weight.reindex(t["Balls"].columns).to_numpy(float)
        balls, impact = (pd.Series(t[c].to_numpy() @ w, index=t[c].index) for c in ("Balls", "Impact"))
        level = impact.sum() / balls.sum()
        b, i = (x.reindex(players["player"]).fillna(0).to_numpy() for x in (balls, impact))
        out += [np.where(b > 0, i / np.maximum(b, 1e-9) - level, 0.0), np.where(matches > 0, b / np.maximum(matches, 1e-9), 0.0)]
    return np.column_stack(out)


def elsewhere(players, real, now, weak):
    """The same for players without an IPL season who were not signed: expected balls, at their rate in other T20 that year."""
    out = now.copy()
    unsigned = (players["status"] == "unsold").to_numpy() & ~players["player"].isin(real["team"].index).to_numpy()
    for k, role in ((0, "bat"), (2, "bowl")):
        t = real["elsewhere"][role].reindex(players["player"]).fillna(0)
        s = real["season"][role]
        level = s["Impact"].to_numpy().sum() / s["Balls"].to_numpy().sum()
        enough = t["Balls"].to_numpy() >= FEWEST
        rate = np.where(enough, t["Impact"] / t["Balls"].clip(lower=1) - level - real["easier"][role], weak[players["listed"].to_numpy(), k])
        out[:, k] = np.where(unsigned, rate, out[:, k])
        out[:, k + 1] = np.where(unsigned, players[f"{role}_balls"], out[:, k + 1])
    return out


class SeasonScore:
    """Runs above average over 14 matches of fixed squads. squads: what Reward.squads returned for them."""

    def __init__(self, pool, squads, cfg):
        self.cfg, self.index, self.member = cfg, squads["index"], squads["member"]
        value = pool.value[0][self.index]
        # First the 12, then the backups, then the rest, each from the best down.
        rank = torch.where(squads["plays"], 2e6, torch.where(squads["backup"], 1e6, 0.0)) + value
        self.order = torch.where(self.member, rank, -torch.inf).argsort(2, descending=True)
        self.first = squads["plays"].gather(2, self.order)
        self.there = self.member.gather(2, self.order)
        self.who = self.index.gather(2, self.order)
        self.weak = (float(pool.weak_kind[0, 0, 0]), float(pool.weak_kind[0, 1, 2]))          # a weak batter bats, a weak bowler bowls

    def __call__(self, numbers):
        """numbers: (P, 4) from `brought`. Returns (N, K)."""
        x, total = torch.as_tensor(numbers, dtype=torch.float32)[self.who] * self.there[..., None], 0.0
        for k, weak in ((0, self.weak[0]), (2, self.weak[1])):
            rate, balls = x[..., k], x[..., k + 1]
            first = (balls * self.first).sum(2, keepdim=True)
            playing = balls * self.first * (self.cfg.balls / first.clamp(min=1e-6)).clamp(max=1)
            left = (self.cfg.balls - playing.sum(2, keepdim=True)).clamp(min=0)
            others = balls * ~self.first
            before = others.cumsum(2) - others
            fill = torch.minimum(others, (left - before).clamp(min=0))
            used = playing + fill
            total = total + (rate * used).sum(2) + weak * (self.cfg.balls - used.sum(2)).clamp(min=0)
        return self.cfg.matches * total


def score_year(year, cfg, a, real, n, resamples, seed=5):
    """A table: policy x reading, our Impact that season, its gap to the soft maximum of the rivals, and the spread over resampled seasons."""
    steps = bid_steps(a.steps)
    pool, valuation, _ = load(a.results, cfg, (year,), steps, a.impact)
    pool, valuation, observer, reward = build(cfg, pool, valuation)
    table, _ = read(a.results)
    rows = table[table["auction_year"] == year]
    lots = rows.drop_duplicates("auction_order").sort_values("auction_order")
    first = rows.sort_values("auction_order").drop_duplicates("team").sort_values("team")
    players = players_of(year, lots, first, pd.read_csv(Path(a.impact) / f"impact_{year}.csv"))
    g = torch.Generator().manual_seed(seed)
    scenario, seat = pick(pool, n, g)
    draws = Draws.sample(n, pool.num_players, pool.teams, cfg.rivals, g)
    policies = {"ordinary": Ordinary(), "always q = 0.7": FixedQuantile(0.7), "Impact rule": ImpactRule()}
    ends = {k: play(Simulator(pool, valuation, cfg), p, scenario, seat, draws) for k, p in policies.items()}
    for i, path in enumerate(a.agents):
        agent, scale, unit = load_agent(path, cfg, observer.widths)
        reward.scale, observer.unit = scale, unit
        observer.bind(valuation)
        ends[f"agent, run {i + 1}"] = play(Simulator(pool, valuation, cfg), Learned(agent, observer), scenario, seat, draws)
    names = list(first["team"])
    signed = players["status"].isin(("sold", "rtm")) | players["held"]
    owner = torch.tensor([names.index(t) if s and t in names else -1 for s, t in zip(signed, players["team"])])
    ends["real squads"] = dict(scenario=torch.zeros(pool.teams, dtype=torch.long), seat=torch.arange(pool.teams), owner=owner[None].repeat(pool.teams, 1), price=None)

    weak = pool.weak_kind[0].numpy()
    games = pd.Series(1.0, index=sorted(real["matches"]["match"].unique()))
    rng, seasons = np.random.default_rng(seed), [games]
    for _ in range(resamples):
        seasons.append(pd.Series(np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games)).astype(float), index=games.index))
    numbers = []
    for w in seasons:
        none = brought(players, real, w)
        numbers.append({"none": none, "elsewhere": elsewhere(players, real, none, weak)})
    played = players["player"].isin(real["team"].index).to_numpy()
    out = []
    for name, e in ends.items():
        q = reward.squads(e["scenario"], e["owner"])
        score, rows_ = SeasonScore(pool, q, cfg.score), torch.arange(len(e["seat"]))
        sold = (torch.ones_like(e["owner"], dtype=torch.bool) if e["price"] is None else e["price"] > 0) & pool.for_sale[0]
        bought = ((e["owner"] == e["seat"][:, None]) & sold).float()
        twelve = q["plays"][rows_, e["seat"]]
        in_12 = torch.tensor(played)[q["index"][rows_, e["seat"]]] & twelve
        share = lambda mask: float((bought * torch.tensor(mask)).sum() / bought.sum())
        for reading in ("none", "elsewhere"):
            ours, gap = [], []
            for x in numbers:
                v = score(x[reading])
                ours.append(float(v[rows_, e["seat"]].mean()))
                gap.append(float((v[rows_, e["seat"]] - reward.soft_maximum(v, e["seat"], reward.scale.beta)).mean()))
            out.append(dict(year=year, unsigned=reading, policy=name, before=float(q["impact"][rows_, e["seat"]].mean()), ours=ours[0], gap=gap[0], _ours=ours[1:], _gap=gap[1:],
                            bought=float(bought.sum(1).mean()), unsold=share((players["status"] == "unsold").to_numpy()), no_season=share(~played), played_of_12=float(in_12.sum(1).float().mean())))
    return pd.DataFrame(out)


def against(table, base):
    """Each policy's gap less that of `base`, with the 95% range over resampled seasons."""
    out = []
    for (y, r), g in table.groupby(["year", "unsigned"]):
        b = g[g["policy"] == base].iloc[0]
        for _, x in g.iterrows():
            d = np.array(x["_gap"]) - np.array(b["_gap"])
            out.append((y, r, x["policy"], x["gap"] - b["gap"], *np.percentile(d, [2.5, 97.5])))
    return pd.DataFrame(out, columns=["year", "unsigned", "policy", f"gap less {base}", "low", "high"])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("results", "steps", "impact", "snapshots", "balls", "engine"):
        a.add_argument(f"--{n}", required=True)
    a.add_argument("--agents", nargs="+", required=True)
    a.add_argument("--years", type=int, nargs="+", default=[2025, 2026])
    a.add_argument("--auctions", type=int, default=512)
    a.add_argument("--resamples", type=int, default=200)
    a.add_argument("--config")
    a.add_argument("--out")
    a = a.parse_args()
    cfg = load_config(a.config)
    cfg.rivals.main_case = True
    sys.path.insert(0, a.engine)
    cape = importlib.import_module("cape")
    balls = pd.read_parquet(a.balls)
    balls["match_date"] = pd.to_datetime(balls["match_date"])
    table = []
    for y in a.years:
        real = real_season(y, a.snapshots, balls, cape)
        print(y, "Impact per ball outside the IPL less in it, same players:", {k: round(v, 3) for k, v in real["easier"].items()})
        table.append(score_year(y, cfg, a, real, a.auctions, a.resamples))
    table = pd.concat(table)
    show = lambda t: print(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"), "\n")
    show(table.drop(columns=["_ours", "_gap"]))
    for base in ("ordinary", "Impact rule"):
        show(against(table, base))
    if a.out:
        table.to_json(a.out, orient="records")


if __name__ == "__main__":
    main()
