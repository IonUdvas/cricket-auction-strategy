"""
Bidding wars, the same rule in the training and in the forecast.

Every team has a limit for a player: the price its plan says it should stop at.
Limits are written as y = log(limit / base price), between 0 (the base price)
and room = log(most the team can pay / base price).

  the bar    a team fights for a player only if its limit is above the bar,

                 bar = base x (1 + p (1 crore / base)^g exp(h (done - 1/2)))

             p: the extra at a base price of 1 crore. g: how fast it grows for
             cheaper players. h: how much it rises over the auction (done goes
             from 0 at the first player to 1 at the last). So the bar adapts to
             the player and to the stage of the auction, and p, g and h are
             learned again before every auction, from who had a war and who
             went at base in the earlier ones (war_forecast.learn_bar). With fewer than two teams above
             the bar he goes at the base price.
  hands      teams speak one after the other. A team raises a hand if its limit
             is above the price so far, the second-highest limit so far. The
             chance of speaking next is proportional to (limit / base)^keen:
             keen = 0 is a random order, and with a larger keen the teams that
             want him more speak sooner. keen is set so that simulated wars have
             as many hands as the real wars of the earlier auctions.
  the push   in a war every team goes past its limit, by the same rule:

                 x = (y - bar) / (room - bar),     x' / (1 - x') = x / (1 - x) * exp(push)

             so a pushed limit starts at the bar and never passes what the team
             can pay, and the order of two teams with the same room never changes.
  its size   push = a + c r / (b + r), r = rivals = teams that raised a hand - 1.
             a: with no rival. b: rivals needed to get halfway. a + c: the most.
             c is one number for mini and one for mega auctions.

The real bids of a war are PUSHED limits. WarPushLoss takes the push out of
them, reads the bidding rule backwards (limit -> value) and asks how likely the
values are under the network. The chance of an interval does not change when
both its ends are moved by an increasing rule, so this is the likelihood of the
bids themselves, and a, b, c are learned from it together with the values. The
plan share f is learned before that, without the bar and the push, because the
bar would take over its work (src/auction_model.py).

What each bid says about a team's limit:
    won a war at P           at least P with the push taken out, and above the bar
    outbid in a war          between its last bid and the next, push taken out,
                             and above the bar (or it would not have joined)
    silent in a war          below the price, push taken out
    won at the base price    at least the base price
    silent, sold at base     below the bar (nobody else wanted a fight)
    unsold                   below the base price
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from valuation_model.losses import SharedEffectIntervalLoss, _lot_mean

BAR = {"p": 0.45, "g": 0.5, "h": 0.0}       # where the learning starts
POINTS = 8                      # of the bidding rule, from the base price to the most a team can pay
KINDS = ("mini", "mega")
START = {"a": 0.1, "b": 1.0, "c": {"mini": 2.0, "mega": 1.0}, "f": {"mini": 0.4, "mega": 0.1}}
# Columns of a row the loss reads, all without a unit but the first (the base price, in the money of the bids).
COLUMNS = ["war_base", "war_bar", "war_room", "war_hands", "war_mega", *[f"rule_{j}" for j in range(POINTS)]]


def bid_step(price):
    """One bid step at a base price, in lakh."""
    p = np.asarray(price, float)
    return np.where(p < 100, 5.0, np.where(p < 200, 10.0, 20.0))


def bar_of(base, done=0.5, bar=None):
    """log(bar / base price); base in lakh, done = share of the auction over. Never less than one bid step."""
    base, n = np.asarray(base, float), bar or BAR
    extra = n["p"] * (100.0 / base) ** n["g"] * np.exp(n["h"] * (np.asarray(done, float) - 0.5))
    return np.log1p(np.maximum(extra, bid_step(base) / base))


def push_size(rivals, a, b, c):
    """y = a + c x / (b + x)."""
    return a + c * rivals / (b + rivals)


def pushed(y, room, push, bar=0.0):
    """The limit after a push. The bar stays the bar, room stays room, and nothing below the bar moves."""
    y, left = np.asarray(y, float), np.maximum(np.asarray(room, float) - bar, 1e-3)
    x = np.clip((y - bar) / left, 1e-6, 1 - 1e-6)
    return np.where((y > bar) & (y < bar + left), bar + left / (1 + (1 - x) / x * np.exp(-np.asarray(push, float))), y)


def unpushed(y, room, push, bar=0.0):
    """The limit before the push."""
    return pushed(y, room, -np.asarray(push, float), bar)


def raise_hands(limits, order):
    """
    Which teams raise a hand. limits: (N, K), -inf for a team that does not
    fight; order: (N, K), who speaks first. A team raises a hand if its limit is
    above the price so far, which is the second-highest limit so far.
    """
    hands = np.zeros(limits.shape, bool)
    first = np.full(len(limits), -np.inf)
    second, rows = first.copy(), np.arange(len(limits))
    for k in order.T:
        x = limits[rows, k]
        beats = np.isfinite(x) & (x > second)
        hands[rows, k] = beats
        first, second = (np.where(beats, np.maximum(first, x), first),
                         np.where(beats, np.minimum(first, x), second))
    return hands


def play(y, room, bar, war, noise):
    """
    One lot in N simulated auctions. y: (N, K) log(limit / base), -inf for a
    team that cannot bid; room: the same shape or (K,); bar: bar_of(base).
    war: {"a", "b", "c", "keen"}, c for this kind of auction. noise: (N, K)
    standard Gumbel draws, which decide the order of speaking.
    Returns fights and hands, (N, K) booleans, the push (N,) and the pushed
    limits of the teams that fight (the others keep theirs).
    """
    fights = y >= bar - 1e-9
    limit = np.where(fights, y, -np.inf)
    order = np.argsort(-(war.get("keen", 0.0) * np.where(fights, y, 0.0) + noise), axis=1)
    hands = raise_hands(limit, order)
    push = push_size(np.maximum(hands.sum(axis=1), 2) - 1.0, war["a"], war["b"], war["c"])
    return fights, hands, push, np.where(fights, pushed(np.where(fights, y, bar), room, push[:, None], bar), y)


def war_bids(bid, base, most, bar, war, noise):
    """
    `play` in money, for the agent's practice auctions. bid: (N, K) limits, 0
    for a team that cannot bid; most: (N, K). Returns the bids after the push,
    and what each team would have to beat if it joined the fight.
    """
    N, K = bid.shape
    rows = np.arange(N)
    with np.errstate(divide="ignore"):
        y = np.log(bid / base)
    fights, _, _, final = play(y, np.log(np.maximum(most / base, 1.001)), bar, war, noise)
    hot = np.where(fights, base * np.exp(final), 0.0)
    top = np.argsort(-hot, axis=1)
    b1, b2 = hot[rows, top[:, 0]], hot[rows, top[:, 1]] if K > 1 else np.zeros(N)
    meets = np.where(np.arange(K)[None] == top[:, :1], b2[:, None], b1[:, None])
    contested = fights.sum(axis=1) >= 2
    after = np.where(contested[:, None], np.where(fights, hot, bid), np.where(bid >= bid.max(axis=1, keepdims=True), bid, 0.0))
    return after, np.maximum(meets, base)


def share_done(frame):
    """Share of the auction's players already called."""
    over, left = (frame[c].to_numpy(float) for c in ("players_completed", "players_remaining"))
    return over / np.maximum(over + left, 1.0)


def label_rows(frame, bar=None):
    """
    The rows a fit uses, in lakh. Adds done, war_base, war_bar and war_hands
    (0 without a war), lifts the upper end of a silent team on a lot sold at
    base from the base price to the bar, and the lower end of a team that
    fought to the bar (unless its bids stopped below it). `frame` has war_mega and
    data.silent_teams applied; the ends as they were are kept in seen_lower and
    seen_upper, so that a new bar can be applied to the same rows.
    """
    base = frame["basePrice"].to_numpy(float)
    paid = np.asarray(frame["auctionPrice"], float)
    kind = frame["observation_type"].to_numpy()
    raised = frame["observation_type"].isin(["interval", "right"])
    hands = raised.groupby([frame["auction_year"], frame["auction_order"]]).transform("sum").to_numpy(float)
    out = frame.copy()
    war = paid > base * (1 + 1e-4)
    for c in ("lower", "upper"):
        if f"seen_{c}" not in out:
            out[f"seen_{c}"] = out[c].to_numpy(float)
    lower, upper = out["seen_lower"].to_numpy(float), out["seen_upper"].to_numpy(float)
    out["done"] = share_done(frame)
    out["war_base"] = base
    out["war_bar"] = bar_of(base, out["done"], bar)
    out["war_hands"] = np.where(war, np.maximum(hands, 2.0), 0.0)
    at_base = (paid <= base * (1 + 1e-4)) & (kind == "left")
    limit = base * np.exp(out["war_bar"].to_numpy())
    out["upper"] = np.where(at_base, limit, upper)
    out["lower"] = np.where(war & raised.to_numpy() & (upper > limit * 1.001), np.maximum(lower, limit), lower)
    out.attrs = dict(frame.attrs)
    return out


class WarPushLoss(SharedEffectIntervalLoss):
    """The lot likelihood of values, read from war bids as in the module docstring."""

    def __init__(self, learn_push=True, start=None, learn_f=False, **kwargs):
        super().__init__(**kwargs)
        s = {**START, **(start or {})}
        inverse = lambda v: float(np.log(np.expm1(max(float(v), 1e-3))))
        logit = lambda v: float(np.log(np.clip(v, 0.01, 0.99) / (1 - np.clip(v, 0.01, 0.99))))
        number = lambda v, learn: torch.nn.Parameter(torch.tensor(v), requires_grad=learn)
        self.fixed = None if learn_push else (float(s["a"]), float(s["b"]), [float(s["c"][k]) for k in KINDS])
        self.raw_a = number(inverse(s["a"]), learn_push)
        self.raw_b = number(inverse(s["b"]), learn_push)
        self.raw_c = number([inverse(s["c"][k]) for k in KINDS], learn_push)
        self.raw_f = number([logit(s["f"][k]) for k in KINDS], learn_f)

    def _now(self):
        a, b, c = map(torch.tensor, self.fixed) if self.fixed else map(F.softplus, (self.raw_a, self.raw_b, self.raw_c))
        return a.double(), b.double(), c.double(), torch.sigmoid(self.raw_f).double()

    def numbers(self):
        a, b, c, f = (v.detach().tolist() for v in self._now())
        return {"a": a, "b": b, "c": dict(zip(KINDS, c)), "f": dict(zip(KINDS, f))}

    def values_behind(self, lower, upper, war, capped):
        """The interval of values behind each interval of bids."""
        base, bar, hands, mega = war[:, 0], war[:, 1], war[:, 3], (war[:, 4] > 0).long()
        room = war[:, 2].clamp(min=1e-3)
        left_over = (room - bar).clamp(min=1e-3)
        a, b, c, f = self._now()
        rivals = (hands - 1).clamp(min=0)
        k = torch.where(hands > 0, a + c[mega] * rivals / (b + rivals), torch.zeros_like(room))

        def value(bid, keep):
            y = torch.log(bid / base)
            x = ((y - bar) / left_over).clamp(1e-6, 1 - 1e-6)
            before = bar + left_over * torch.sigmoid(torch.log(x) - torch.log1p(-x) - k)
            limit = torch.where((hands > 0) & (y > bar) & (y < bar + left_over) & ~keep, before, y)
            # log(value) = log(limit) + f x how far the best plan's value is from its price there
            at = (limit / room).clamp(0, 1) * (POINTS - 1)
            j = at.detach().floor().clamp(max=POINTS - 2).long()
            rule = war[:, 5:]
            left, right = rule.gather(1, j[:, None])[:, 0], rule.gather(1, j[:, None] + 1)[:, 0]
            return base * torch.exp(limit + f[mega] * (left + (at - j) * (right - left)))

        lo, up = value(lower, torch.zeros_like(capped)), value(upper, capped)
        lo = torch.where(lower >= base * (1 - 1e-6), lo, lower)         # a lower end below any bid says nothing
        return lo, torch.maximum(up, lo * (1 + 1e-4))

    def forward(self, mu, sigma, lower_bid, upper_bid, tau=None, lot_index=None, observation_type=None,
                weight=None, open_upper=None, war=None):
        mu, sigma, tau = (x.reshape(-1).double() for x in (mu, sigma, tau))
        capped = torch.as_tensor(np.asarray(observation_type) == "right", device=mu.device)
        lo, up = self.values_behind(lower_bid.reshape(-1).double(), upper_bid.reshape(-1).double(), war.double(), capped)
        w = torch.ones_like(mu) if weight is None else weight.reshape(-1).double()
        L, *_ = self.lot_log_likelihood(mu, sigma, tau, lot_index, lo, up, weight=w)
        total = L.sum()
        nll = (-total / len(mu)).to(torch.float32)
        return {"loss": (-total / w.sum()).to(torch.float32), "nll": nll.detach(), "likelihood": torch.exp(-nll.detach()),
                "nll_per_lot": -total.detach() / len(L), "interval_probability": torch.exp(-nll.detach()),
                "interval_loss": nll.detach(), "tau_mean": tau.mean().detach(),
                "num_lots": torch.tensor(float(len(L))), "num_samples": torch.tensor(float(len(mu)))}
