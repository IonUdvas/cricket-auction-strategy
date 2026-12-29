"""
What moves a value, which teams think alike, and one player step by step.

Everything here asks the trained value networks of src/auction_model_run.py again; nothing
is fitted. Values are middles of log(value): a change of 0.10 is about 10% more money.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src import auction_model
from src.auction_model_run import fold, settings_for
from src.training import normalise_prices, price_scale
from valuation_model.models import ValuationModel
from valuation_model.needs import OVERSEAS_LIMIT, TARGETS, _own_roles
from valuation_model.lookahead import ROLES
from valuation_model.scarcity import AUCTION, LEFT, TEAM, index_of
from valuation_model.war_forecast import MIDDLE, SIGMA, TAU, kind_numbers, limits
from valuation_model.war_push import bar_of, push_size, pushed

BLOCKS = ("player_feature_columns", "team_state_columns", "auction_state_columns")
NAME = "Which team it is"


def group_of(column):
    """The idea an input belongs to."""
    if column.startswith("venue_"):
        return "Home grounds"
    if column.startswith(("ctx_basePrice", "last_salary")):
        return "Base price and last salary"
    if column.startswith(("age", "capped", "ctx_isPlayerOverseas")):
        return "Age, capped, overseas"
    if column.startswith("recent_"):
        return "Recent form"
    if column.startswith("ipl_"):
        return "IPL record"
    if column in ("auction_order", "players_completed", "players_remaining"):
        return "Stage of the auction"
    if column.startswith(("focus_supply", "focus_demand", "focus_scarcity", "focus_n_", "focus_sub", "remaining_")) and column != "remaining_slots" \
            or column.endswith(("_remaining", "_demand", "_scarcity")):
        return "Scarcity and demand"
    if column.startswith("focus_team") or column.endswith(("_needed", "_bought", "_total", "_used")) or column == "remaining_slots":
        return "The team's needs and squad"
    return "Career record"


class Network:
    """The value network of one fit and the rows of its held-out auction."""

    def __init__(self, fit, prep, change):
        cfg = settings_for(change, fit["steps"])
        rows = auction_model.labelled(fold(prep, fit["job"][0])[1], cfg["data"].get("silent_teams") or "sale_price")
        teams = fit["teams"].reset_index(drop=True)
        same = [rows[c].astype(str).tolist() == teams[c].astype(str).tolist() for c in ("playerId", "team")]
        if not all(same):
            raise ValueError("the fit and the prepared rows are not the same auction")
        for c in (*TEAM, *AUCTION, *LEFT):                       # the indices are worked out during the training
            if c in teams:
                rows[c] = teams[c].to_numpy(float)
        self.rows, self.teams, self.numbers, self.scalers = rows, teams, fit["numbers"], fit["scalers"]
        self.unit, self.roles = price_scale(rows), list(rows.attrs["role_columns"])
        self.team = prep[2].get_encoder("team").transform(rows["team"]).to_numpy()
        self.lot = pd.factorize(rows["auction_order"])[0]
        size = {k: len(self.scalers[b].columns) for k, b in zip(("player_dim", "team_state_dim", "auction_state_dim"), BLOCKS)}
        self.net = ValuationModel.from_config(cfg, {**size, "num_role_features": len(self.roles), "num_teams": len(prep[2].get_encoder("team").classes_)})
        self.net.load_state_dict(fit["model"])
        self.net.eval()
        self.columns = [*self.roles, *(c for b in BLOCKS for c in self.scalers[b].columns)]
        self.cut = np.cumsum([len(self.roles), *size.values()])[:-1]
        self.x = self.inputs(rows)

    def inputs(self, rows):
        """(N, all inputs) as the network sees them: roles, player, needs, auction."""
        scaled = normalise_prices(rows, price_scale(rows))
        return np.hstack([rows[self.roles].fillna(0).to_numpy(np.float32), *(self.scalers[b].transform(scaled) for b in BLOCKS)])

    def value(self, x=None, team=None, parts=False):
        """Middle of log(value in lakh) per row; with parts, (before needs and auction state, their effect)."""
        roles, player, needs, auction = (torch.tensor(a, dtype=torch.float32) for a in np.split(self.x if x is None else x, self.cut, axis=1))
        with torch.no_grad():
            out = self.net(player, roles, torch.tensor(self.team if team is None else team), needs, auction)
        mu, phi = (out[k].reshape(-1).numpy().astype(float) for k in ("mu", "log_phi"))
        mu = mu - np.log(self.unit)
        return (mu, phi) if parts else mu + phi


def networks(fits, prep, change, years):
    """{(auction, seed): Network}, each checked against the values its own training saved."""
    out = {}
    for job in sorted(j for j in fits if j[0] in years):
        n = out[job] = Network(fits[job], prep, change)
        gap = np.abs(n.value() - n.teams[MIDDLE].to_numpy(float)).max()
        if gap > 1e-3:
            raise ValueError(f"{job}: the rebuilt network gives other values than the trained one (up to {gap:.4f})")
    return out


def shapley(n, times=150, seed=0):
    """
    {idea: (rows,) its part of log(value)} and the average value. The parts of one row and the
    average add up to its value. Ideas are switched, in random order, from the row of another
    random player of the same auction to the row itself; a part is the average change it makes.
    """
    rng, ideas = np.random.default_rng(seed), {}
    for i, c in enumerate(n.columns):
        ideas.setdefault("Roles and style" if i < len(n.roles) else group_of(c), []).append(i)
    ideas[NAME] = []
    lots, names = n.lot.max() + 1, list(ideas)
    place = pd.factorize(n.rows["team"], sort=True)[0]
    table = np.full((lots, place.max() + 1), -1)
    table[n.lot, place] = np.arange(len(place))
    part, start = {k: np.zeros(len(place)) for k in names}, np.zeros(len(place))
    for _ in range(times):
        other = table[rng.permutation(lots)[n.lot], place]
        other = np.where(other < 0, rng.integers(len(place), size=len(place)), other)
        x, team = n.x[other].copy(), n.team[rng.permutation(len(place))]
        now = n.value(x, team)
        start += now / times
        for k in rng.permutation(names):
            if k == NAME:
                team = n.team
            else:
                x[:, ideas[k]] = n.x[:, ideas[k]]
            new = n.value(x, team)
            part[k] += (new - now) / times
            now = new
    return pd.DataFrame(part), start


def drivers(parts, nets):
    """
    Share of each idea in what moves a value, per auction, averaged over the training runs. `level`:
    how high a player is valued. `between teams`: why one team values him above another.
    parts: {(auction, seed): shapley(...)[0]}.
    """
    out = {}
    for job, p in parts.items():
        apart = p - p.groupby(nets[job].lot).transform("mean")
        for what, d in (("level", p), ("between teams", apart)):
            size = d.abs().mean()
            out[(what, job[0], job[1])] = size / size.sum()
    return pd.DataFrame(out).T.groupby(level=[0, 1]).mean().T.sort_index(axis=1, ascending=[False, True]).sort_values(("level", max(j[0] for j in parts)), ascending=False)


def _changed(n, held=None, left=None, demand=None):
    """
    The rows with another squad, supply or demand in the roles of the player called, and every
    input that follows from it. held: "none" or "full" of what the team wants in his roles.
    left: how many players still to come, as a multiple. demand: how many teams still need him.
    """
    rows = n.rows.copy()
    rows.attrs = dict(n.rows.attrs)
    own = _own_roles(rows)[0]
    get = lambda k: rows[[f"{r}_{k}" for r in ROLES]].to_numpy(float)
    have, need, more, wanted = get("bought"), get("needed"), get("remaining"), get("demand")
    if held is not None:
        have = np.where(own, 0.0 if held == "none" else np.maximum(TARGETS, 1.0), have)
        need = np.where(own, np.maximum(TARGETS - have, 0.0), need)
    more = np.where(own, more * (1.0 if left is None else left), more)
    if demand is not None:
        wanted = np.where(own, float(demand), wanted)
    lack = wanted / np.maximum(more, 1.0)
    for j, r in enumerate(ROLES):
        rows[f"{r}_bought"], rows[f"{r}_needed"], rows[f"{r}_remaining"], rows[f"{r}_demand"], rows[f"{r}_scarcity"] = have[:, j], need[:, j], more[:, j], wanted[:, j], lack[:, j]
    mine = lambda a: np.where(own, a, np.nan)
    for name, a in (("team_bought", have), ("team_needed", need), ("supply", more), ("demand", wanted), ("scarcity", lack)):
        for how, f in (("min", np.nanmin), ("max", np.nanmax), ("mean", np.nanmean)):
            if f"focus_{name}_{how}" in rows:
                rows[f"focus_{name}_{how}"] = f(mine(a), axis=1)
    rows["focus_team_wants_any"] = (np.where(own, need, 0) > 0).any(axis=1).astype(float)
    rows["focus_substitutes_remaining"] = rows["focus_substitutes_remaining"] * (1.0 if left is None else left)
    if "worth_scarcity" in rows:
        ahead = np.where(own, rows[list(LEFT)].to_numpy(float) * (1.0 if left is None else left), 1.0)
        rows["needed_total"], rows["worth_scarcity"] = need.sum(axis=1), index_of(wanted, ahead, own)
    return rows


def directions(nets):
    """
    What a value does when one thing changes and all else stays, in percent, per fit, and the
    share of rows where it goes the way it should. sign: +1 should go up, -1 down, 0 no claim.
    """
    out = []
    for (year, seed), n in nets.items():
        rows, abroad = n.rows, n.rows["isPlayerOverseas"].to_numpy(float) > 0

        def put(**columns):
            r = rows.assign(**columns)
            r.attrs = dict(rows.attrs)
            return r

        def stage(share):
            total = rows["players_completed"] + rows["players_remaining"]
            return put(players_completed=share * total, players_remaining=(1 - share) * total, auction_order=share * total + 1)

        def abroad_held(k):
            return put(overseas_bought=float(k), **({"overseas_used": abroad * k / OVERSEAS_LIMIT} if "overseas_used" in rows else {}))

        def money(column, lakh):
            return put(**{column: float(lakh), f"{column}_is_missing": 0.0})

        tests = [("The team has none of his role, against all it wants", _changed(n, held="full"), _changed(n, held="none"), 1, None),
                 ("Half as many players of his role still to come", rows, _changed(n, left=0.5), 1, None),
                 ("Seven teams still need his role, against three", _changed(n, demand=3), _changed(n, demand=7), 1, None),
                 ("Seven overseas players held, against two: overseas player", abroad_held(2), abroad_held(7), -1, abroad),
                 ("Seven overseas players held, against two: Indian player", abroad_held(2), abroad_held(7), 0, ~abroad),
                 ("Ten places left, against three", put(remaining_slots=3.0, players_bought=22.0), put(remaining_slots=10.0, players_bought=15.0), 0, None),
                 ("Late in the auction (90% over), against early (10%)", stage(0.1), stage(0.9), 0, None),
                 ("Base price 2 crore, against 50 lakh", money("ctx_basePrice", 50), money("ctx_basePrice", 200), 1, None),
                 ("Last salary 10 crore, against 50 lakh", money("last_salary", 50), money("last_salary", 1000), 1, None),
                 ("Age 33, against 23", money("age", 23), money("age", 33), -1, None)]
        for name, a, b, sign, mask in tests:
            d = n.value(n.inputs(b)) - n.value(n.inputs(a))
            d = d if mask is None else d[mask]
            out.append({"what changes": name, "auction": year, "seed": seed, "sign": sign, "change %": 100 * np.expm1(d.mean()), "goes the way it should": (d * sign > 0).mean() if sign else np.nan})
    return pd.DataFrame(out)


def direction_table(d):
    """One row per change: its size in each auction, and in how many fits it has the right sign."""
    t = d.pivot_table(index="what changes", columns="auction", values="change %", sort=False)
    g = d.groupby("what changes", sort=False)
    t["fits that go the way it should"] = [f"{int((x['change %'] * x['sign'] > 0).sum())} of {len(x)}" if x["sign"].iloc[0] else "no claim" for _, x in g]
    return t


def agreement(teams):
    """Per auction: the share of the doubt about a player that all teams have in common, tau^2 / (tau^2 + sigma^2)."""
    one = teams.assign(shared=teams[TAU] ** 2 / (teams[TAU] ** 2 + teams[SIGMA] ** 2)).groupby(["auction_year", "auction_order"])["shared"].mean()
    return one.groupby("auction_year").quantile([0.25, 0.5, 0.75]).unstack().set_axis(["lower quarter", "median", "upper quarter"], axis=1)


def similarity(teams, column="value_middle"):
    """
    (10, 10) how alike two teams' values are: the correlation of their log values over the players
    both could bid for, after taking away the average of all teams for that player.
    """
    v = teams.pivot_table(index=["auction_year", "auction_order"], columns="team", values=column)
    return v.sub(v.mean(axis=1), axis=0).corr(min_periods=30)


def taste(nets, year):
    """`similarity` of the values before needs and auction state, averaged over the training runs: what a team likes, whatever its squad."""
    runs = []
    for job, n in nets.items():
        if job[0] == year:
            able = n.teams["price_0"].notna().to_numpy()
            runs.append(similarity(n.teams[able].assign(taste=n.value(parts=True)[0][able]), "taste"))
    return sum(runs) / len(runs)


def bids_alike(teams, alike):
    """Do two teams the model calls alike go for the same players in the real auction? Rank correlation over the pairs of teams."""
    bid = teams.assign(bid=teams["observation_type"].isin(["interval", "right"]).astype(float))
    b = bid.pivot_table(index=["auction_year", "auction_order"], columns="team", values="bid")
    b = b[b.sum(axis=1) > 0]
    real = b.sub(b.mean(axis=1), axis=0).corr(min_periods=30).reindex(index=alike.index, columns=alike.columns).to_numpy()
    up = np.triu_indices(len(alike), 1)
    return pd.Series(alike.to_numpy()[up]).corr(pd.Series(real[up]), method="spearman")


PAYS = "training runs in which the team pays the base price"


def _over_runs(d, top):
    """The rows of `steps`, one per team and training run in logs, put together: one column per team."""
    d = d.replace(-np.inf, np.nan).groupby("team")
    pays = d["limit"].count()
    d = np.exp(d.mean()).sort_values("value", ascending=False).head(top)
    money = ["average player", "value", "limit", "limit in a war", "base price"]
    d[money] = d[money] / 100
    d.insert(d.columns.get_loc("limit"), PAYS, pays)
    return d.T


def steps(fits, parts, nets, teams, year, player, top=3):
    """
    One player from the average value to the pushed limit, for the teams that value him most:
    first the factor of every idea, then value, limit and limit after the push, in crore. The
    training runs are averaged on the log scale. The runs need not agree on whether the team pays
    the base price at its middle value: the table says how many do, and the two limits are averaged
    over those runs only (blank if there is none).
    """
    out = []
    for job, n in nets.items():
        if job[0] != year:
            continue
        at = np.flatnonzero((n.rows["playerName"] == player).to_numpy())
        if not len(at):
            raise KeyError(f"{player} was not in the {year} auction")
        p, start = parts[job]
        for i in at:
            row = fits[job]["teams"].iloc[[i]]
            if not np.isfinite(row["price_0"].iloc[0]):
                continue
            base, value = float(row["basePrice"].iloc[0]), float(row[MIDDLE].iloc[0])
            y, room = limits(row, base, np.zeros(1), np.zeros((1, 1)))
            k, bar = kind_numbers(n.numbers, year, (2018, 2022, 2025)), bar_of(base, float(row["done"].iloc[0]), n.numbers["bar"])
            mine = teams[(teams["auction_year"] == year) & (teams["playerName"] == player)]
            hands = max(2.0, mine["chance_hand"].sum())
            after = float(pushed(y, room, push_size(hands - 1.0, k["a"], k["b"], k["c"]), bar)[0, 0]) if y[0, 0] >= bar else y[0, 0]
            out.append({"team": n.rows["team"].iloc[i], "average player": start[i], **p.iloc[i], "value": value, "limit": np.log(base) + y[0, 0], "limit in a war": np.log(base) + after, "base price": np.log(base)})
    return _over_runs(pd.DataFrame(out), top)
