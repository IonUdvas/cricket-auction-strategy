"""
Single-team lookahead: how much a team should be willing to pay for the
player under the hammer, given what it still has to buy afterwards.

Why this exists
---------------
The valuation model says what a player is worth to a team. It does not
say what the team can AFFORD to pay for him once it has kept money back
for the roles it still needs. A team with the largest purse could, in
principle, out-value everyone on every lot; real teams do not, because
every lakh spent now is a lakh unavailable for the keeper or the
left-arm quick they have not bought yet. That opportunity cost matters
most in a mini auction, where squads are mostly fixed, slots are few,
purses are small and the pool of players for a given role can run out.

The problem, for one team (the market is the environment; rivals are
not agents here and do not react to this team's bids)
-----------------------------------------------------------------------
State before lot i: purse B, open squad slots n, open overseas slots o,
role deficit d over the 12 archetypes (target minus bought, floored at
0), players still short of the minimum squad q, and the future pool:
for each later lot j, this team's value v_j, the price p_j it would
expect to pay, the player's role tags r_j and overseas flag.

The continuation value is the linear programme

    V(B, d, n, o, q) = max   sum_j x_j (v_j - alpha p_j)
                             - sum_m lambda_m u_m - lambda_q s
                 s.t.  u_m + sum_j r_jm x_j >= d_m     (rho_m)
                       s + sum_j x_j        >= q       (rho_q)
                       sum_j p_j x_j        <= B       (pi)
                       sum_j x_j            <= n       (nu)
                       sum_j os_j x_j       <= o       (omega)
                       0 <= x_j <= 1,  u, s >= 0

lambda_m is the penalty for ending the auction one player short in role
m (the "basic needs" penalty), lambda_q the penalty per player short of
the minimum squad, alpha the value of a lakh kept (unspent purse
carries over). The budget row is where needs compete: its dual pi is
the exchange rate between money and needs.

The reservation price for lot i is the p that makes the team
indifferent between buying i at p and letting it go:

    v_i - alpha p + V(B - p, (d - r_i)^+, n - 1, o - os_i, (q - 1)^+)
        = V(B, d, n, o, q)

Both sides use the pool AFTER lot i. To first order

    c_i = (v_i + Delta_i) / (alpha + pi),
    Delta_i = V(B, d', n', o', q') - V(B, d, n, o, q)

so the price of money (pi) shrinks every ceiling and the need relief
(Delta) raises the ceiling of a player who fills a role the team still
lacks. V is concave and piecewise linear in B, so the indifference
equation is solved exactly by Newton steps on the LP's budget dual,
with bisection as the fallback (and as the only method for the greedy
solver, which has no duals).

This module is pure numpy/scipy: it knows nothing about frames or the
network. valuation_model/lookahead_replay.py runs it over an auction.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from input_creation_2.archetypes import ARCHETYPES, ARCHETYPE_TARGETS


ROLES = tuple(ARCHETYPES)
NUM_ROLES = len(ROLES)

SOLVERS = ("highs", "greedy")


########################################################################
# Inputs
########################################################################


@dataclass(frozen=True)
class TeamState:
    """
    One team's position before a lot.

    purse        remaining purse (same money unit as every price)
    slots        squad slots still open (max squad size - bought)
    overseas     overseas slots still open
    deficit      (R,) unmet role need, >= 0
    squad_short  players still needed to reach the minimum squad
    max_bid      the most the team may bid on THIS lot (purse less the
                 minimum-squad reserve, main's L5 rule); None = purse
    """

    purse: float
    slots: int
    overseas: int
    deficit: np.ndarray
    squad_short: int = 0
    max_bid: Optional[float] = None

    def after_buying(self, roles, is_overseas, price):
        """The state after buying one player with these tags at `price`."""
        return replace(
            self,
            purse=float(self.purse) - float(price),
            slots=int(self.slots) - 1,
            overseas=int(self.overseas) - int(bool(is_overseas)),
            deficit=np.maximum(
                np.asarray(self.deficit, float) - np.asarray(roles, float),
                0.0),
            squad_short=max(int(self.squad_short) - 1, 0),
            max_bid=None,
        )

    def with_purse(self, purse):
        return replace(self, purse=float(purse))


@dataclass(frozen=True)
class Pool:
    """
    The lots still to come, from one team's point of view.

    value     (M,) this team's value of each player
    price     (M,) the price this team would expect to pay for each
    roles     (M, R) 0/1 role tags
    overseas  (M,) bool
    """

    value: np.ndarray
    price: np.ndarray
    roles: np.ndarray
    overseas: np.ndarray

    def __post_init__(self):
        m = len(np.asarray(self.value).reshape(-1))
        for name in ("price", "overseas"):
            if len(np.asarray(getattr(self, name)).reshape(-1)) != m:
                raise ValueError(f"Pool.{name} must have length {m}")
        roles = np.asarray(self.roles)
        if roles.ndim != 2 or roles.shape[0] != m:
            raise ValueError(f"Pool.roles must be ({m}, R), got {roles.shape}")

    def __len__(self):
        return len(np.asarray(self.value).reshape(-1))

    @classmethod
    def empty(cls, num_roles=NUM_ROLES):
        return cls(np.zeros(0), np.zeros(0), np.zeros((0, num_roles)),
                   np.zeros(0, dtype=bool))


@dataclass(frozen=True)
class LookaheadParams:
    """
    role_penalty   (R,) lambda_m: cost of ending one player short in role m
    squad_penalty  lambda_q: cost per player short of the minimum squad
    must_penalty   lambda for a role a team marks must-fill (role_tiers in
                   lookahead_replay); the other roles keep role_penalty
    bench_factor   share of his value a player keeps for a team when he
                   fills none of its open roles (he would mostly sit on
                   the bench); 1 = no discount
    money_weight   alpha: value of a lakh kept
    kappa          risk shading on value: v = exp(mu + s^2/2 - kappa s)
    solver         "highs" (LP, exact duals) or "greedy" (fast, no duals)
    tol            indifference tolerance, in money units
    max_newton     Newton steps before falling back to bisection
    bisection_steps  bisection steps (the only method for "greedy")
    """

    role_penalty: np.ndarray = field(
        default_factory=lambda: np.full(NUM_ROLES, 100.0))
    squad_penalty: float = 200.0
    must_penalty: float = 1000.0
    bench_factor: float = 1.0
    money_weight: float = 1.0
    kappa: float = 0.25
    solver: str = "highs"
    tol: float = 0.5
    max_newton: int = 8
    bisection_steps: int = 12

    def __post_init__(self):
        lam = np.asarray(self.role_penalty, float).reshape(-1)
        if np.any(lam < 0):
            raise ValueError("role_penalty must be >= 0")
        if self.squad_penalty < 0:
            raise ValueError("squad_penalty must be >= 0")
        if not 0.0 <= self.bench_factor <= 1.0:
            raise ValueError("bench_factor must lie in [0, 1]")
        if not self.money_weight > 0:
            raise ValueError(
                "money_weight (alpha) must be > 0: with alpha = 0 a lakh "
                "spent now costs nothing except through the budget, and the "
                "indifference price is not defined when the budget is slack")
        if self.solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}")

    @classmethod
    def from_config(cls, config):
        """
        Build from the `lookahead` block of the config. role_penalty may
        be one number (every role) or a mapping archetype -> lakh, with
        `default` for the rest; `untagged` defaults to 0 since its target
        is 0 and it can never be short.
        """
        cfg = dict((config or {}).get("lookahead", {}))
        lam = role_penalty_vector(cfg.get("role_penalty", 100.0))
        return cls(
            role_penalty=lam,
            squad_penalty=float(cfg.get("squad_penalty", 200.0)),
            must_penalty=float(cfg.get("must_penalty", 1000.0)),
            bench_factor=float(cfg.get("bench_factor", 1.0)),
            money_weight=float(cfg.get("money_weight", 1.0)),
            kappa=float(cfg.get("kappa", 0.25)),
            solver=str(cfg.get("solver", "highs")),
            tol=float(cfg.get("tol", 0.5)),
            max_newton=int(cfg.get("max_newton", 8)),
            bisection_steps=int(cfg.get("bisection_steps", 12)),
        )


def role_penalty_vector(spec, roles=ROLES):
    """A number, or {archetype: lakh, 'default': lakh}, as an (R,) array."""
    if isinstance(spec, dict):
        default = float(spec.get("default", 100.0))
        unknown = set(spec) - set(roles) - {"default"}
        if unknown:
            raise ValueError(f"unknown archetypes in role_penalty: {sorted(unknown)}")
        out = np.array([float(spec.get(r, default)) for r in roles])
    else:
        out = np.full(len(roles), float(spec))
    if "untagged" in roles and not (isinstance(spec, dict) and "untagged" in spec):
        out[list(roles).index("untagged")] = 0.0
    return out


def role_deficit(bought, targets=None, roles=ROLES):
    """(R,) deficit from a mapping archetype -> number bought."""
    targets = targets or ARCHETYPE_TARGETS
    return np.array([
        max(0.0, float(targets.get(r, 0)) - float(bought.get(r, 0)))
        for r in roles
    ])


def need_adjusted_value(value, roles, deficit, bench_factor):
    """
    value * bench_factor for players who fill none of the open roles
    (deficit > 0), value unchanged for those who fill at least one.
    roles (M, R) or (R,); value (M,) or scalar.
    """
    roles = np.atleast_2d(np.asarray(roles, float))
    fills = (roles @ (np.asarray(deficit, float) > 0).astype(float)) > 0
    out = np.asarray(value, float) * np.where(fills, 1.0, float(bench_factor))
    return out if np.ndim(value) else float(out[0])


def risk_adjusted_value(mu, sigma, kappa=0.25):
    """v = exp(mu + sigma^2 / 2 - kappa sigma), the spec's value for planning."""
    mu = np.asarray(mu, float)
    sigma = np.asarray(sigma, float)
    return np.exp(np.clip(mu + 0.5 * sigma ** 2 - kappa * sigma, -700, 700))


########################################################################
# Continuation value
########################################################################


@dataclass(frozen=True)
class Continuation:
    """
    value     V
    pi        dV/dB, the price of money (>= 0)
    rho       (R,) -dV/dd_m, the value of one less player needed in m
    rho_squad -dV/dq
    nu        dV/dn, the value of one more open slot
    omega     dV/do, the value of one more overseas slot
    plan      (M,) the (fractional) purchases x
    shortfall (R,) the roles left short, u
    Duals are NaN under the greedy solver.
    """

    value: float
    pi: float
    rho: np.ndarray
    rho_squad: float
    nu: float
    omega: float
    plan: np.ndarray
    shortfall: np.ndarray


def _empty_continuation(state, params):
    d = np.asarray(state.deficit, float)
    lam = np.asarray(params.role_penalty, float)
    q = max(int(state.squad_short), 0)
    return Continuation(
        value=float(-(lam * d).sum() - params.squad_penalty * q),
        pi=0.0,
        rho=lam.copy(),
        rho_squad=float(params.squad_penalty) if q > 0 else 0.0,
        nu=0.0,
        omega=0.0,
        plan=np.zeros(0),
        shortfall=d.copy(),
    )


def _lp_continuation(state, pool, params):
    from scipy.optimize import linprog

    v = np.asarray(pool.value, float)
    p = np.asarray(pool.price, float)
    r = np.asarray(pool.roles, float)
    os_ = np.asarray(pool.overseas, bool).astype(float)
    d = np.asarray(state.deficit, float)
    lam = np.asarray(params.role_penalty, float)
    m, R = r.shape
    alpha = float(params.money_weight)

    # Variables: x (m), u (R), s (1). linprog minimises.
    c = np.concatenate([-(v - alpha * p), lam, [params.squad_penalty]])

    a_cov = np.hstack([-r.T, -np.eye(R), np.zeros((R, 1))])
    a_squad = np.concatenate([-np.ones(m), np.zeros(R), [-1.0]])[None, :]
    a_budget = np.concatenate([p, np.zeros(R), [0.0]])[None, :]
    a_slots = np.concatenate([np.ones(m), np.zeros(R), [0.0]])[None, :]
    a_os = np.concatenate([os_, np.zeros(R), [0.0]])[None, :]

    a_ub = np.vstack([a_cov, a_squad, a_budget, a_slots, a_os])
    b_ub = np.concatenate([
        -d,
        [-max(int(state.squad_short), 0)],
        [max(float(state.purse), 0.0)],
        [max(int(state.slots), 0)],
        [max(int(state.overseas), 0)],
    ])
    bounds = [(0.0, 1.0)] * m + [(0.0, None)] * (R + 1)

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"lookahead LP failed: {res.message}")

    # scipy reports d(objective)/d(b_ub), <= 0 for a <= row of a
    # minimisation. V = -objective, so:
    #   pi    = dV/dB          = -marginal(budget)
    #   nu    = dV/dn          = -marginal(slots)
    #   omega = dV/do          = -marginal(overseas)
    #   rho_m = -dV/dd_m; b = -d_m, so dV/dd_m = marginal(cov_m)
    mg = np.asarray(res.ineqlin.marginals, float)
    rho = -mg[:R]
    rho_squad = -mg[R]
    pi = -mg[R + 1]
    nu = -mg[R + 2]
    omega = -mg[R + 3]

    x = np.asarray(res.x[:m], float)
    u = np.asarray(res.x[m:m + R], float)

    return Continuation(
        value=float(-res.fun),
        pi=float(max(pi, 0.0)),
        rho=np.maximum(rho, 0.0),
        rho_squad=float(max(rho_squad, 0.0)),
        nu=float(max(nu, 0.0)),
        omega=float(max(omega, 0.0)),
        plan=x,
        shortfall=u,
    )


def _greedy_continuation(state, pool, params):
    """
    Integer greedy plan: rank future lots by their surplus plus the
    penalties they would relieve, per lakh, and buy down the list while
    the purse, slots and overseas room allow and the gain is positive.
    Fast enough for unit tests and simulations; no duals.
    """

    v = np.asarray(pool.value, float)
    p = np.asarray(pool.price, float)
    r = np.asarray(pool.roles, float)
    os_ = np.asarray(pool.overseas, bool)
    lam = np.asarray(params.role_penalty, float)
    alpha = float(params.money_weight)

    d = np.asarray(state.deficit, float).copy()
    q = max(int(state.squad_short), 0)
    budget = max(float(state.purse), 0.0)
    slots = max(int(state.slots), 0)
    overseas = max(int(state.overseas), 0)

    def gain(j):
        relief = float((lam * np.minimum(r[j], d)).sum())
        relief += params.squad_penalty if q > 0 else 0.0
        return v[j] - alpha * p[j] + relief

    # The opening ranking, vectorised (the same numbers gain(j) gives
    # before anything is bought).
    gains0 = (v - alpha * p + (lam[None, :] * np.minimum(r, d[None, :])).sum(axis=1)
              + (params.squad_penalty if q > 0 else 0.0))
    order = np.argsort(-(gains0 / np.maximum(p, 1.0)), kind="stable")

    x = np.zeros(len(v))
    total = 0.0
    for j in order:
        if slots <= 0:
            break
        if p[j] > budget + 1e-9 or (os_[j] and overseas <= 0):
            continue
        g = gain(j)
        if g <= 0:
            continue
        x[j] = 1.0
        total += v[j] - alpha * p[j]
        budget -= p[j]
        slots -= 1
        overseas -= int(os_[j])
        d = np.maximum(d - r[j], 0.0)
        q = max(q - 1, 0)

    total -= float((lam * d).sum()) + params.squad_penalty * q
    nan = float("nan")
    return Continuation(
        value=float(total), pi=nan, rho=np.full(len(lam), nan),
        rho_squad=nan, nu=nan, omega=nan, plan=x, shortfall=d,
    )


def continuation_value(state, pool, params):
    """V(state) over `pool`, with its duals (NaN under the greedy solver)."""
    if len(pool) == 0:
        return _empty_continuation(state, params)
    if params.solver == "greedy":
        return _greedy_continuation(state, pool, params)
    return _lp_continuation(state, pool, params)


########################################################################
# Reservation price
########################################################################


@dataclass(frozen=True)
class Ceiling:
    """
    reservation   the indifference price, before the base-price rule
    ceiling       reservation if it reaches base, else 0 (does not bid)
    value         v_i, the team's value of the player
    need_relief   Delta_i = V(after, full purse) - V(now)
    money_dual    pi of the after-purchase LP at the full purse
    continuation  V(now)
    eligible      False when the team has no slot / overseas room
    solves        LP (or greedy) solves used
    method        "newton", "bisection", "cap", "zero" or "ineligible"
    """

    reservation: float
    ceiling: float
    value: float
    need_relief: float
    money_dual: float
    continuation: float
    eligible: bool
    solves: int
    method: str


def reservation_price(value, roles, is_overseas, base, state, pool, params,
                      now=None):
    """
    The indifference price for the lot under the hammer.

    value, roles, is_overseas, base : the player on this lot
    state : the team before this lot
    pool  : the lots AFTER this one, from this team's point of view
    now   : V(state) over `pool`, if already computed
    """

    roles = np.asarray(roles, float).reshape(-1)
    alpha = float(params.money_weight)
    cap = float(state.purse if state.max_bid is None else
                min(state.max_bid, state.purse))

    if state.slots <= 0 or (is_overseas and state.overseas <= 0) or cap <= 0:
        return Ceiling(0.0, 0.0, float(value), float("nan"), float("nan"),
                       float("nan"), False, 0, "ineligible")

    solves = 0
    if now is None:
        now = continuation_value(state, pool, params)
        solves += 1
    after = state.after_buying(roles, is_overseas, 0.0)
    full_purse = float(state.purse)

    def g_and_slope(p):
        nonlocal solves
        cont = continuation_value(after.with_purse(full_purse - p), pool, params)
        solves += 1
        g = float(value) - alpha * p + cont.value - now.value
        return g, -(alpha + cont.pi), cont

    g0, s0, cont0 = g_and_slope(0.0)
    need_relief = cont0.value - now.value
    money_dual = cont0.pi

    def result(res, method):
        ceiling = res if res >= base - 1e-9 else 0.0
        return Ceiling(float(res), float(ceiling), float(value),
                       float(need_relief), float(money_dual),
                       float(now.value), True, solves, method)

    if g0 <= 0:
        return result(0.0, "zero")

    g_cap, s_cap, _ = g_and_slope(cap)
    if g_cap >= 0:
        return result(cap, "cap")

    lo, hi = 0.0, cap
    g_lo = g0

    # Newton on the budget dual. V(B - p) is concave in p, so g is concave
    # and decreasing: the tangent root from either side lands at or to the
    # right of the true root. Step from the right and every step stays a
    # valid upper bracket; on a piecewise-linear V it lands exactly once
    # it reaches the root's linear piece.
    if params.solver == "highs" and np.isfinite(s0) and s0 < 0:
        p = min(g0 / -s0, cap)
        for _ in range(int(params.max_newton)):
            g, s, _ = g_and_slope(p)
            if abs(g) <= params.tol:
                return result(p, "newton")
            if g > 0:
                lo, g_lo = max(lo, p), g
                break
            hi = min(hi, p)
            if not np.isfinite(s) or s >= 0:
                break
            p_new = p - g / s
            if p_new >= p - 1e-9 or p_new <= lo:
                break
            p = p_new

    # Bisection fallback (and the only method under "greedy").
    for _ in range(int(params.bisection_steps)):
        mid = 0.5 * (lo + hi)
        g, _, _ = g_and_slope(mid)
        if abs(g) <= params.tol:
            return result(mid, "bisection")
        if g > 0:
            lo, g_lo = mid, g
        else:
            hi = mid
    return result(0.5 * (lo + hi), "bisection")
