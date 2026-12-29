"""
A bidding agent learned by reinforcement learning.

One team plays an auction, lot by lot. Before lot i its state is

    s = (purse B, open slots, overseas places, places short in each role,
         players short of the minimum squad), plus what is still to come.

Action: the highest price c it will pay. Reward: the value of each player
bought; at the end, the money left minus a penalty for every role left
short and every player short of the minimum squad. With W_i(s) the best
expected total from lot i on,

    W_i(s) = E[ max( v + W_{i+1}(after buying at P),  W_{i+1}(s) ) ]

over the player's value v to this team and the price P it takes to beat
the others. v depends on the squad: v = exp(mu + log phi + noise), with phi
worked out at every lot from the squad held in that episode
(valuation_model/needs.py), so a purchase also changes what later players
are worth. The optimal action is therefore a reservation price: the c at
which buying and passing are worth the same,

    v + W_{i+1}(after buying at c) = W_{i+1}(s).

W is a network, learned by policy iteration: play many auctions with the
policy W implies, regress W on the totals obtained, repeat. The other
teams' bids are drawn from a network fitted to real bids, with purses,
slots and squads running down as they buy and phi following their squads
(simulate_rivals).

W is built to be increasing and concave in the purse, so the reservation
price is unique and v(c) = W(s) - W(after buying at c), the value
behind a bid, increases with the bid.

Money is in units of 1% of the season's purse throughout. A unit left at
the end is worth `money_weight`. Bids identify values only up to scale, so
the caller sets it to make the average value behind a bid equal the bid
(src/rl_double_training.py). Nothing here reads an outcome of the edition
it plays.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from valuation_model.needs import wants
from valuation_model.war_push import war_bids


HORIZONS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)   # % of purse


class Game:
    """
    One edition as arrays, money already in units.

    base (L,), roles (L, R) 0/1, overseas (L,) bool
    mu, sigma (L, K) and tau (L,): log value of each player to each team
    price_mu, price_sigma, price_tau: the same for how far teams bid
    start: dict of (K,) arrays purse, slots, overseas, short, (K, R) deficit
        and (K, H) held, the players of each role and kind in the squad
    needs, price_needs: valuation_model.needs.NeedsEffect, log phi to add to
        mu and price_mu at a given squad; None adds nothing
    """

    def __init__(self, base, roles, overseas, mu, sigma, tau, price_mu, price_sigma,
                 price_tau, start, reserve, needs=None, price_needs=None):
        self.base = np.asarray(base, float)
        self.roles = np.asarray(roles, float)
        self.overseas = np.asarray(overseas, float)
        self._outlook = None
        L, R = self.roles.shape
        self.gives = (price_needs or needs).gives if (price_needs or needs) else np.zeros((L, R + 4))
        self.start = {"held": np.zeros((np.shape(mu)[1], self.gives.shape[1])), **start}
        self.reserve, self.price_needs = float(reserve), price_needs
        self.price = tuple(np.asarray(a, float) for a in (price_mu, price_sigma, price_tau))
        self.expected = self.price[0]       # simulate_rivals: the mean log bid of each team
        self.set_values(mu, sigma, tau, needs)

    def set_values(self, mu, sigma, tau, needs=None):
        self.mu, self.sigma, self.tau = (np.asarray(a, float) for a in (mu, sigma, tau))
        self.needs = needs

    @property
    def shape(self):
        return self.mu.shape

    def max_bid(self, purse, short):
        return purse - self.reserve * np.maximum(short - 1, 0)

    def outlook(self):
        """
        (L + 1, F) what is still to come from lot i on: per role, how many
        players and what the dearest few should cost; how many lots,
        overseas lots, and how much they should cost together.
        """
        if self._outlook is not None:
            return self._outlook
        L, R = self.roles.shape
        typical = np.maximum(np.exp(self.expected.mean(axis=1)), self.base)
        out = np.zeros((L + 1, 2 * R + 3))
        for i in range(L):
            r = self.roles[i:]
            for m in range(R):
                p = np.sort(typical[i:][r[:, m] > 0])[::-1][:10]
                out[i, m] = np.log1p(r[:, m].sum()) / 3
                out[i, R + m] = np.log1p(p.mean()) / 2 if len(p) else 0.0
            out[i, 2 * R:] = (np.log1p(L - i) / 5, np.log1p(self.overseas[i:].sum()) / 5,
                              np.log1p(typical[i:].sum()) / 5)
        self._outlook = out
        return out


def simulate_rivals(game, paths=200, seed=0):
    """
    `paths` whole auctions in which every team bids as the bid network
    says at the squad it holds by then, within its purse, slots and overseas
    places. Returns, before each lot, every team's state, the best bid of
    the OTHERS (at least base), and the shared draw a of the lot.
    """
    rng = np.random.default_rng(seed)
    L, K = game.shape
    R = game.roles.shape[1]
    mu, sigma, tau = game.price
    s = {k: np.repeat(np.asarray(v, float)[None], paths, axis=0)
         for k, v in game.start.items()}
    log = {k: np.zeros((L,) + v.shape, np.float32) for k, v in s.items()}
    beat = np.zeros((L, paths, K), np.float32)
    shared = rng.standard_normal((L, paths))
    rows = np.arange(paths)
    expected = np.array(mu)
    wars = np.random.default_rng([seed, 1])         # who speaks first in a war
    for i in range(L):
        for k in s:
            log[k][i] = s[k]
        most = game.max_bid(s["purse"], s["short"])
        able = (s["slots"] > 0) & (most >= game.base[i] - 1e-9)
        if game.overseas[i]:
            able &= s["overseas"] > 0
        location = mu[i]
        if game.price_needs is not None:
            want = wants(s["slots"], s["held"])
            demand = np.repeat(want.sum(axis=1)[:, None], K, axis=1)
            location = mu[i] + game.price_needs(
                i, s["slots"].ravel(), s["overseas"].ravel(), s["held"].reshape(paths * K, -1),
                demand.reshape(paths * K, -1)).reshape(paths, K)
            expected[i] = location.mean(axis=0)
        bid = np.exp(location + sigma[i] * rng.standard_normal((paths, K))
                     + tau[i] * shared[i][:, None])
        bid = np.where(able, np.minimum(bid, most), 0.0)
        war = getattr(game, "war", None)
        if war:
            bid, meets = war_bids(bid, game.base[i], most, war["bar"][i], war, wars.gumbel(size=(paths, K)))
        order = np.argsort(-bid, axis=1)
        first = order[:, 0]
        top = bid[rows, first]
        second = bid[rows, order[:, 1]] if K > 1 else np.zeros(paths)
        others = np.where(np.arange(K)[None] == first[:, None], second[:, None], top[:, None])
        beat[i] = np.maximum(meets if war else others, game.base[i])
        sold = top >= game.base[i]
        r, k = rows[sold], first[sold]
        s["purse"][r, k] -= np.maximum(second, game.base[i])[sold]
        s["slots"][r, k] -= 1
        s["overseas"][r, k] -= game.overseas[i]
        s["short"][r, k] = np.maximum(s["short"][r, k] - 1, 0)
        s["deficit"][r, k] = np.maximum(s["deficit"][r, k] - game.roles[i], 0)
        s["held"][r, k] += game.gives[i]
    game.expected, game._outlook = expected, None
    return log, beat, shared


class PositionValue(nn.Module):
    """
    W = money_weight B - penalties of today's gaps + g(x) + sum_h a_h(x) (1 - exp(-B/h)),
    a_h >= 0: increasing and concave in the purse B for every x.
    """

    def __init__(self, num_roles, num_outlook, role_penalty, squad_penalty, hidden=64,
                 num_held=None):
        super().__init__()
        num_held = num_roles + 4 if num_held is None else num_held
        self.register_buffer("role_penalty", torch.as_tensor(role_penalty, dtype=torch.float32))
        self.squad_penalty = float(squad_penalty)
        self.money_weight = 1.0
        self.register_buffer("horizons", torch.tensor(HORIZONS))
        self.body = nn.Sequential(nn.Linear(num_roles + 3 + num_held + num_outlook, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU())
        self.head = nn.Linear(hidden, 1 + len(HORIZONS))
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, 0.0)

    def gaps(self, deficit, short):
        return (deficit * self.role_penalty).sum(-1) + self.squad_penalty * short

    def curve(self, slots, overseas, short, deficit, held, outlook):
        """(constant, a, open): W as a function of the purse alone."""
        x = torch.cat([deficit, (slots / 25)[:, None], (overseas / 8)[:, None],
                       (short / 18)[:, None], held / 8, outlook], dim=1)
        h = self.head(self.body(x))
        still = ((slots > 0) & (outlook.abs().sum(1) > 0)).float()
        const = still * 4 * h[:, 0] - self.gaps(deficit, short)
        return const, still[:, None] * 4 * nn.functional.softplus(h[:, 1:])

    def at(self, curve, purse):
        """W at `purse`: (N,) or (N, P) purses for N curves."""
        const, a = curve
        flat = purse.dim() == 1
        b = (purse[:, None] if flat else purse).clamp(min=0)
        w = self.money_weight * b + const[:, None] + ((1 - torch.exp(-b[..., None] / self.horizons))
                                  * a[:, None, :]).sum(-1)
        return w[:, 0] if flat else w


class Agent:
    """The learned policy, shared by every team and edition."""

    def __init__(self, num_roles, role_penalty, squad_penalty, hidden=64, seed=0):
        torch.manual_seed(seed)
        self.net = PositionValue(num_roles, 2 * num_roles + 3,
                                 role_penalty, squad_penalty, hidden)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        self.rng = np.random.default_rng(seed)
        self.log = []

    # ---- playing ------------------------------------------------------

    def play(self, game, market, episodes, explore=0.5):
        """
        Play `episodes` auctions, each from a random lot on, starting where
        a team stood in the simulated market with its purse scaled by up to
        exp(+-explore). Returns the states visited and the totals obtained.
        """
        log, beat, shared = market
        if game.needs is not None:
            others = wants(log["slots"], log["held"])          # (L, paths, K, R)
            others = others.sum(axis=2)[:, :, None] - others   # without the team itself
        rng = self.rng
        L, K = game.shape
        n = episodes
        first = np.sort((L * rng.random(n) ** 1.5).astype(int))
        first[: n // 8] = 0
        path, team = rng.integers(0, beat.shape[1], n), rng.integers(0, K, n)
        s = {k: torch.tensor(log[k][first, path, team]) for k in log}
        s["purse"] = s["purse"] * torch.tensor(
            np.exp(rng.uniform(-explore, explore, n)), dtype=torch.float32)
        look = torch.tensor(game.outlook(), dtype=torch.float32)
        roles, gives = (torch.tensor(a, dtype=torch.float32) for a in (game.roles, game.gives))
        reward = np.zeros((L + 1, n), np.float32)
        seen = {k: np.zeros((L,) + tuple(v.shape), np.float32) for k, v in s.items()}
        z = rng.standard_normal((L, n))
        order = np.argsort(first, kind="stable")
        count = np.searchsorted(first[order], np.arange(L), side="right")
        with torch.no_grad():
            for i in range(L):
                on = order[:count[i]]
                on = on[s["slots"][on].numpy() > 0]
                for k in s:
                    seen[k][i] = s[k].numpy()
                if not len(on):
                    continue
                t = torch.as_tensor(on)
                location = game.mu[i, team[on]]
                if game.needs is not None:
                    squad = [s[k].numpy()[on] for k in ("slots", "overseas", "held")]
                    location = location + game.needs(
                        i, *squad, others[i, path[on], team[on]] + wants(squad[0], squad[2]))
                v = np.exp(location + game.sigma[i, team[on]] * z[i, on]
                           + game.tau[i] * shared[i, path[on]])
                price = beat[i, path[on], team[on]]
                purse, slots, seas, short, deficit, held = (
                    s[k][t] for k in ("purse", "slots", "overseas", "short", "deficit", "held"))
                most = purse - game.reserve * (short - 1).clamp(min=0)
                able = (torch.tensor(price) <= most)
                if game.overseas[i]:
                    able &= seas > 0
                gain = self.gain(torch.tensor(v, dtype=torch.float32), torch.tensor(price),
                                 purse, slots, seas, short, deficit, held, roles[i],
                                 gives[i], float(game.overseas[i]), look[i + 1])
                buy = (able & (gain >= 0)).numpy()
                b, tb = on[buy], t[torch.as_tensor(buy)]
                reward[i, b] = v[buy]
                s["purse"][tb] -= torch.tensor(price[buy])
                s["slots"][tb] -= 1
                s["overseas"][tb] -= float(game.overseas[i])
                s["short"][tb] = (s["short"][tb] - 1).clamp(min=0)
                s["deficit"][tb] = (s["deficit"][tb] - roles[i]).clamp(min=0)
                s["held"][tb] += gives[i]
            reward[L] = (self.net.money_weight * s["purse"] - self.net.gaps(s["deficit"], s["short"])).numpy()
        total = np.cumsum(reward[::-1], axis=0)[::-1][:L]
        lot, ep = np.nonzero((np.arange(L)[:, None] >= first[None]) & (seen["slots"] > 0))
        out = {k: v[lot, ep] for k, v in seen.items()}
        out["outlook"] = look.numpy()[lot]
        out["total"] = total[lot, ep]
        out["score"] = float(total[0, : n // 8].mean())
        out["left_short"] = float(s["deficit"].sum(1)[: n // 8].mean())
        return out

    def gain(self, v, price, purse, slots, seas, short, deficit, held, roles, gives, overseas, look):
        """Buying at `price` less passing."""
        look = look.expand(len(v), -1)
        stay = self.net.at(self.net.curve(slots, seas, short, deficit, held, look), purse)
        after = self.net.curve(slots - 1, seas - overseas, (short - 1).clamp(min=0),
                               (deficit - roles).clamp(min=0), held + gives, look)
        return v + self.net.at(after, purse - price) - stay

    # ---- learning -----------------------------------------------------

    def learn(self, games, markets, iterations=10, episodes=1500, keep=20000,
              steps=250, batch=2048):
        """Policy iteration over all `games` at once; the last three rounds of play are kept."""
        memory = []
        fields = ("purse", "slots", "overseas", "short", "deficit", "held", "outlook", "total")
        for it in range(iterations):
            played = [self.play(g, m, episodes) for g, m in zip(games, markets)]
            fresh = {}
            for k in fields:
                fresh[k] = []
            for p in played:
                pick = self.rng.choice(len(p["total"]), min(keep, len(p["total"])), replace=False)
                for k in fields:
                    fresh[k].append(p[k][pick])
            memory = (memory + [{k: torch.tensor(np.concatenate(v), dtype=torch.float32)
                                 for k, v in fresh.items()}])[-3:]
            data = {k: torch.cat([m[k] for m in memory]) for k in fields}
            n = len(data["total"])
            for group in self.opt.param_groups:
                group["lr"] = 3e-3 * (1 - 0.8 * it / max(iterations - 1, 1))
            running = 0.0
            for _ in range(steps):
                ix = torch.tensor(self.rng.integers(0, n, batch))
                w = self.net.at(self.net.curve(*(data[k][ix] for k in fields[1:7])),
                                data["purse"][ix])
                loss = nn.functional.huber_loss(w, data["total"][ix], delta=10.0)
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                self.opt.step()
                running += float(loss.detach()) / steps
            self.log.append({"score": np.mean([p["score"] for p in played]),
                             "left_short": np.mean([p["left_short"] for p in played]),
                             "loss": running})
        return self

    # ---- reading bids -------------------------------------------------

    def value_of_bids(self, game, lot, state, bids, clip=1.5):
        """
        (N, P) value behind each bid of (N, P) `bids` (increasing along P)
        for N (lot, team) rows; `state` holds the rows' purse, slots,
        overseas, short, deficit and held before the lot.
        """
        look = torch.tensor(game.outlook(), dtype=torch.float32)[torch.as_tensor(lot) + 1]
        roles, gives = (torch.tensor(a[lot], dtype=torch.float32) for a in (game.roles, game.gives))
        state = {"held": np.zeros((len(roles), gives.shape[1])), **state}
        seas = torch.tensor(game.overseas[lot], dtype=torch.float32)
        t = {k: torch.tensor(np.asarray(v, float), dtype=torch.float32)
             for k, v in state.items()}
        c = torch.tensor(np.asarray(bids, float), dtype=torch.float32)
        with torch.no_grad():
            stay = self.net.at(self.net.curve(t["slots"], t["overseas"], t["short"],
                                              t["deficit"], t["held"], look), t["purse"])
            after = self.net.curve(t["slots"] - 1, t["overseas"] - seas,
                                   (t["short"] - 1).clamp(min=0),
                                   (t["deficit"] - roles).clamp(min=0), t["held"] + gives, look)
            v = stay[:, None] - self.net.at(after, t["purse"][:, None] - c)
        c = np.asarray(bids, float)
        return np.clip(v.numpy().astype(float), c * np.exp(-clip), c * np.exp(clip))
