"""
Residual fitted-Q iteration on top of the single-team lookahead.

The lookahead (valuation_model/lookahead.py) prices a lot from one
team's point of view with a planning problem: its values, the prices it
expects to pay later, its role deficits and its purse. It is a model of
the auction, and models are wrong in ways the data can show: a team
that always waits for the next opener may find there is no next opener
worth having. This layer learns a small correction to the lookahead's
ceiling from simulated auctions, and nothing else:

    c_RL = min(B_max, c_lookahead * exp(delta)),
    delta in {-inf, -0.25, -0.10, 0, +0.10, +0.25}

delta = -inf is "let this one go". The correction is residual: the
lookahead does the planning, FQI only says when to lean on it.

State (14 floats, STATE_FEATURES)
---------------------------------
log1p(c_lookahead), log1p(v_i), log1p(p_hat_i), sigma_i, the role
replacement cliff (v_i minus the best later player sharing a role with
i, signed log1p), B_t / B_init, slots_rem / 18, overseas_rem / 8, the
total role deficit, league demand-to-supply on lot i's role tags (teams
still short in them over players left carrying them), purse share
B_t / sum_k B_k, auction progress, log1p(base price) and the overseas
flag.

Episodes
--------
One learner team in one training edition against the recorded market:
the other teams' eligibility comes from their recorded state at each
lot, and they bid exp(mu_eff + a + sigma z) -- the network's adjusted
valuation, with a lot effect a ~ N(0, tau^2) shared with the learner.
The learner's TRUE value is one draw per player per episode,
log v_true = mu + clip(a + sigma z, +-2.5 sigma_total); it plans with
the network's values like the lookahead does, and is paid in the truth.
Lots are shuffled within base-price tiers (the auction sets), so the
learner cannot memorise one order. The learner wins when its ceiling is
at least the base price and beats every rival bid, and pays the
higher of the base price and the best rival bid (the English auction's
second price). Reward v_true - alpha * price on a win, and at the end
-sum_m lambda_m d_m - lambda_q * squad_short, paid out as each purchase
removes part of it (potential-based shaping, which leaves the optimal
policy unchanged; see run_episode). gamma = 1.

The behaviour policy is uniform over the six actions. Q is fitted by
FQI: Q_0 = r, then `iterations` rounds of
Q_{n+1}(s, a) = r + max_a' Q_n(s', a') on the logged transitions, with
LightGBM (scikit-learn's HistGradientBoosting, then least squares, as
fallbacks when it is not installed).

No future information: the learner's ceiling at lot j uses only its own
state, the lots still to come (in the shuffled order) and the network's
values; the replay-side policy (`policy_frame`) reads only the
lookahead's output and pre-lot state.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from valuation_model.lookahead import (
    LookaheadParams,
    Pool,
    TeamState,
    need_adjusted_value,
    reservation_price,
    risk_adjusted_value,
)


ACTIONS = np.array([-np.inf, -0.25, -0.10, 0.0, 0.10, 0.25])
SKIP = 0

STATE_FEATURES = (
    "log_ceiling", "log_value", "log_price", "sigma", "role_cliff",
    "purse_frac", "slots_frac", "overseas_frac", "deficit_total",
    "league_demand_supply", "purse_share", "progress", "log_base",
    "is_overseas",
)


@dataclass(frozen=True)
class FQIConfig:
    """
    episodes        simulated episodes per fit (one learner, one edition)
    iterations      Bellman iterations
    gamma           discount (1: the auction is short and finite)
    clip_sigmas     the learner's true value is clipped at this many sigma
    min_transitions below this the fit is skipped and the policy is
                    the identity (delta = 0)
    learner_solver  solver for the learner's ceiling in episodes
    model           "lightgbm", "hist" (scikit-learn) or "linear"
    n_estimators, learning_rate, num_leaves, min_child_samples
                    gradient-boosting settings
    """

    episodes: int = 300
    iterations: int = 6
    gamma: float = 1.0
    clip_sigmas: float = 2.5
    min_transitions: int = 50
    learner_solver: str = "greedy"
    model: str = "lightgbm"
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_child_samples: int = 20

    @classmethod
    def from_config(cls, config):
        cfg = dict(((config or {}).get("joint", {}) or {}).get("fqi", {}) or {})
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in cfg.items() if k in known})


def action_ceiling(c_lookahead, max_bid, action):
    """c_RL for action index/indices: 0 for skip, else min(B_max, c exp(delta))."""
    action = np.asarray(action, int)
    delta = ACTIONS[action]
    c = np.asarray(c_lookahead, float)
    out = np.minimum(np.asarray(max_bid, float),
                     c * np.exp(np.where(np.isfinite(delta), delta, 0.0)))
    return np.where(action == SKIP, 0.0, np.maximum(out, 0.0))


def _action_columns(action):
    action = np.asarray(action, int)
    delta = ACTIONS[action]
    return np.column_stack([np.where(np.isfinite(delta), delta, -1.0),
                            (action == SKIP).astype(float)])


def _signed_log1p(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log1p(np.abs(x))


########################################################################
# State features
########################################################################


def state_vector(c_lookahead, value, price, sigma, cliff, purse, purse_init,
                 slots, overseas_room, deficit_total, demand_supply,
                 purse_share, progress, base, is_overseas):
    """The 14 features, broadcast over arrays, as an (N, 14) matrix."""
    cols = [
        np.log1p(np.maximum(np.asarray(c_lookahead, float), 0.0)),
        np.log1p(np.maximum(np.asarray(value, float), 0.0)),
        np.log1p(np.maximum(np.asarray(price, float), 0.0)),
        np.asarray(sigma, float),
        _signed_log1p(cliff),
        np.asarray(purse, float) / np.maximum(np.asarray(purse_init, float), 1.0),
        np.asarray(slots, float) / 18.0,
        np.asarray(overseas_room, float) / 8.0,
        np.asarray(deficit_total, float),
        np.asarray(demand_supply, float),
        np.asarray(purse_share, float),
        np.asarray(progress, float),
        np.log1p(np.maximum(np.asarray(base, float), 0.0)),
        np.asarray(is_overseas, float),
    ]
    cols = np.broadcast_arrays(*cols)
    return np.column_stack([np.asarray(c, float).reshape(-1) for c in cols])


def role_cliff(value_i, roles_i, later_values, later_roles):
    """v_i minus the best later value among players sharing a role with i."""
    later_values = np.asarray(later_values, float)
    if len(later_values) == 0:
        return float(value_i)
    share = (np.asarray(later_roles, float) @ np.asarray(roles_i, float)) > 0
    if not share.any():
        return float(value_i)
    return float(value_i - later_values[share].max())


def demand_supply(roles_i, deficits, supply):
    """
    League demand-to-supply on a lot's role tags: teams still short in
    them (summed over the tags) over players left carrying them.
    deficits (K, R), supply (R,).
    """
    r = np.asarray(roles_i, float)
    demand = float(((np.asarray(deficits, float) > 0).sum(axis=0) * r).sum())
    left = float((np.asarray(supply, float) * r).sum())
    return demand / max(left, 1.0)


########################################################################
# Episodes
########################################################################


class EpisodeEdition:
    """
    One training edition, ready for episodes: EditionArrays plus the
    rivals' adjusted log valuations (predicted_mu_effective) on the
    same (lot, team) grid.
    """

    def __init__(self, frame, tag_table, mega=False, **arrays_kwargs):
        from valuation_model.lookahead_replay import EditionArrays

        self.arrays = EditionArrays(frame, tag_table, **arrays_kwargs)
        a = self.arrays
        L, K = a.mu.shape
        lot_ix = {o: i for i, o in enumerate(a.order)}
        team_ix = {t: k for k, t in enumerate(a.teams)}
        li = frame["auction_order"].map(lot_ix).to_numpy()
        ki = frame["team"].map(team_ix).to_numpy()
        col = ("predicted_mu_effective" if "predicted_mu_effective" in frame
               else "predicted_mu")
        g = np.full((L, K), np.nan)
        g[li, ki] = pd.to_numeric(frame[col], errors="coerce").to_numpy(float)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lot_mean = np.nanmean(g, axis=1)
        g = np.where(np.isnan(g), lot_mean[:, None], g)
        self.mu_eff = np.where(np.isnan(g), a.mu, g)
        self.mega = bool(mega)
        # Base-price tiers: the auction sets, roughly.
        self.tiers = pd.factorize(np.round(a.base, 6))[0]
        # Each lot's eligibility of each team, from its recorded state.
        self.elig_here = np.array([a.eligible_now(i)[i] for i in range(L)]) \
            if L else np.zeros((0, K), dtype=bool)
        self.purse_init = a.purse[0].copy() if L else np.zeros(K)

    def shuffled_order(self, rng):
        order = np.arange(len(self.arrays.base))
        for t in np.unique(self.tiers):
            pos = np.flatnonzero(self.tiers == t)
            order[pos] = rng.permutation(pos)
        return order


def _learner_ceiling(ed, k, lots, m, state, value_plan, price_plan, params):
    """The learner's lookahead ceiling for lots[m], with lots[m+1:] to come."""
    a = ed.arrays
    j = lots[m]
    rest = lots[m + 1:]
    v_rest = need_adjusted_value(value_plan[rest], a.roles[rest], state.deficit,
                                 params.bench_factor)
    pool = Pool(value=v_rest, price=price_plan[rest], roles=a.roles[rest],
                overseas=a.overseas[rest])
    v_j = need_adjusted_value(value_plan[j], a.roles[j], state.deficit,
                              params.bench_factor)
    c = reservation_price(v_j, a.roles[j], a.overseas[j], a.base[j], state,
                          pool, params)
    return c, v_j, v_rest


def run_episode(ed, k, params, rng, cfg=None, policy=None, epsilon=1.0):
    """
    One episode for learner team k. Returns a list of transitions
    (state, action, reward, next_state, done) at the lots where the
    learner had a decision to make (eligible, lookahead ceiling at or
    above the base price), and the episode's summary.

    policy/epsilon: act greedily with `policy` with probability
    1 - epsilon (uniform otherwise); the fit uses epsilon = 1.
    """
    cfg = cfg or FQIConfig()
    a = ed.arrays
    L, K = a.mu.shape
    params = replace(params, solver=cfg.learner_solver)
    lots = ed.shuffled_order(rng)

    # One latent per player per episode: a lot effect shared with the
    # rivals, and the learner's own deviation, clipped.
    lot_effect = rng.standard_normal(L) * a.tau
    z = rng.standard_normal((L, K))
    sig_tot = a.sigma_total[:, k]
    dev = np.clip(lot_effect + a.sigma[:, k] * z[:, k],
                  -cfg.clip_sigmas * sig_tot, cfg.clip_sigmas * sig_tot)
    v_true = np.exp(np.clip(a.mu[:, k] + dev, -50, 50))

    rival_log = ed.mu_eff + lot_effect[:, None] + a.sigma * z
    rival_ok = ed.elig_here.copy()
    rival_ok[:, k] = False
    rival_bid = np.where(rival_ok, np.exp(np.clip(rival_log, -50, 50)), 0.0)
    best_rival = rival_bid.max(axis=1) if K > 1 else np.zeros(L)
    # The learner's planning prices: the base or the highest rival
    # median, from the network (deterministic, no draws).
    rival_med = np.where(rival_ok, np.exp(np.clip(ed.mu_eff, -50, 50)), 0.0)
    price_plan = np.maximum(a.base, rival_med.max(axis=1) if K > 1 else 0.0)
    value_plan = risk_adjusted_value(a.mu[:, k], sig_tot, params.kappa)

    state = a.team_state(0, k)
    state = replace(state, max_bid=None)
    purse_init = float(ed.purse_init[k])
    alpha = float(params.money_weight)
    lam = np.asarray(params.role_penalty, float)
    reserve = float(a.reserve)
    min_squad = int(a.min_squad_size)

    steps = []
    spent, won, value_won = 0.0, 0, 0.0
    for m, j in enumerate(lots):
        max_bid = _max_bid(state, reserve, min_squad, a.bought[0, k], won)
        st = replace(state, max_bid=max_bid)
        can = (st.slots > 0 and (not a.overseas[j] or st.overseas > 0)
               and max_bid >= a.base[j] - 1e-9)
        if not can:
            continue
        c, v_j, v_rest = _learner_ceiling(ed, k, lots, m, st, value_plan,
                                          price_plan, params)
        if c.ceiling < a.base[j] - 1e-9:
            continue
        rest = lots[m + 1:]
        later_roles = a.roles[rest]
        cliff = role_cliff(v_j, a.roles[j], v_rest, later_roles)
        deficits = a.deficit[j].copy()
        deficits[k] = st.deficit
        supply = a.supply_from[j]
        purses = a.purse[j].copy()
        purses[k] = st.purse
        s = state_vector(
            c.ceiling, v_j, price_plan[j], sig_tot[j], cliff, st.purse,
            purse_init, st.slots, st.overseas, float(np.sum(st.deficit)),
            demand_supply(a.roles[j], deficits, supply),
            st.purse / max(float(np.sum(purses)), 1.0), m / max(L - 1, 1),
            a.base[j], float(a.overseas[j]))[0]

        if policy is not None and rng.random() >= epsilon:
            act = int(policy.act(s[None, :])[0])
        else:
            act = int(rng.integers(len(ACTIONS)))
        bid = float(action_ceiling(c.ceiling, max_bid, act))
        reward = 0.0
        if bid >= a.base[j] - 1e-9 and bid > best_rival[j]:
            price = max(float(a.base[j]), float(best_rival[j]))
            before = _penalty(st, lam, params.squad_penalty)
            state = st.after_buying(a.roles[j], a.overseas[j], price)
            # Surplus, plus the fall in the end-of-auction penalty this
            # purchase buys (see the shaping note below).
            reward = (float(v_true[j]) - alpha * price
                      + before - _penalty(state, lam, params.squad_penalty))
            value_won += float(v_true[j])
            spent += price
            won += 1
        steps.append([s, act, reward])

    # The terminal reward -sum_m lambda_m d_m - lambda_q q is paid out as
    # it is earned: each purchase is credited with the penalty it
    # removes, Phi(s') - Phi(s) with Phi = -penalty. That is
    # potential-based shaping (Ng, Harada & Russell 1999): an episode's
    # return changes only by -Phi(s_0), which no action affects, so the
    # optimal policy is the same -- but the signal no longer has to
    # travel back through every decision of the auction, which six
    # Bellman iterations could not carry.
    terminal = -_penalty(state, lam, params.squad_penalty)
    out = []
    for n, (s, act, r) in enumerate(steps):
        done = n == len(steps) - 1
        nxt = steps[n + 1][0] if not done else np.zeros_like(s)
        out.append((s, act, r, nxt, done))
    summary = dict(team=a.teams[k], decisions=len(steps), won=won,
                   spent=spent, terminal=terminal, value_won=value_won,
                   episode_return=value_won - alpha * spent + terminal)
    return out, summary


def _penalty(state, lam, squad_penalty):
    """sum_m lambda_m d_m + lambda_q q for a team state."""
    return (float((lam * np.asarray(state.deficit, float)).sum())
            + float(squad_penalty) * max(int(state.squad_short), 0))


def _max_bid(state, reserve, min_squad, bought_at_start, won):
    """Purse less the minimum-squad reserve for the slots after this one."""
    bought = float(bought_at_start) + won
    return float(state.purse) - reserve * max(min_squad - bought - 1, 0)


def simulate(editions, params_for, cfg=None, seed=0, policy=None, epsilon=1.0,
             verbose=False):
    """
    cfg.episodes episodes over `editions` (a list of EpisodeEdition),
    each on a uniformly drawn (edition, team). params_for(team) gives the
    team's LookaheadParams. Returns (transitions dict of arrays, episode
    summaries).
    """
    cfg = cfg or FQIConfig()
    rng = np.random.default_rng(seed)
    S, A, R, S2, D, summaries = [], [], [], [], [], []
    started = time.time()
    choices = [(e, k) for e, ed in enumerate(editions)
               for k in range(len(ed.arrays.teams)) if len(ed.arrays.base)]
    if not choices:
        raise ValueError("no editions to simulate")
    for n in range(int(cfg.episodes)):
        e, k = choices[int(rng.integers(len(choices)))]
        ed = editions[e]
        trans, summary = run_episode(ed, k, params_for(ed.arrays.teams[k]),
                                     rng, cfg, policy=policy, epsilon=epsilon)
        summary.update(edition=ed.arrays.year, episode=n)
        summaries.append(summary)
        for s, act, r, s2, d in trans:
            S.append(s); A.append(act); R.append(r); S2.append(s2); D.append(d)
        if verbose and (n + 1) % 50 == 0:
            print(f"  fqi episodes: {n + 1}/{cfg.episodes}, "
                  f"{len(S)} transitions, {time.time() - started:.0f}s",
                  flush=True)
    width = len(STATE_FEATURES)
    data = dict(
        state=np.asarray(S, float).reshape(-1, width),
        action=np.asarray(A, int),
        reward=np.asarray(R, float),
        next_state=np.asarray(S2, float).reshape(-1, width),
        done=np.asarray(D, bool),
    )
    return data, pd.DataFrame(summaries)


########################################################################
# Fitted Q iteration
########################################################################


def _regressor(cfg, seed):
    kind = cfg.model
    if kind == "lightgbm":
        try:
            import lightgbm as lgb
            return lgb.LGBMRegressor(
                n_estimators=cfg.n_estimators, learning_rate=cfg.learning_rate,
                num_leaves=cfg.num_leaves, min_child_samples=cfg.min_child_samples,
                random_state=seed, verbose=-1)
        except ImportError:
            kind = "hist"
    if kind == "hist":
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
            return HistGradientBoostingRegressor(
                max_iter=cfg.n_estimators, learning_rate=cfg.learning_rate,
                max_leaf_nodes=cfg.num_leaves,
                min_samples_leaf=cfg.min_child_samples, random_state=seed)
        except ImportError:
            kind = "linear"
    return _LeastSquares()


class _LeastSquares:
    """Ridge regression: one linear model in the state per action."""

    def _design(self, X):
        X = np.asarray(X, float)
        s, a = X[:, :-2], X[:, -2:]
        codes = _action_columns(np.arange(len(ACTIONS)))
        onehot = np.column_stack([
            np.all(np.isclose(a, codes[n]), axis=1) for n in range(len(ACTIONS))
        ]).astype(float)
        s1 = np.column_stack([np.ones(len(X)), s])
        return (s1[:, :, None] * onehot[:, None, :]).reshape(len(X), -1)

    def fit(self, X, y):
        D = self._design(X)
        self.coef_ = np.linalg.solve(D.T @ D + 1e-3 * np.eye(D.shape[1]),
                                     D.T @ np.asarray(y, float))
        return self

    def predict(self, X):
        return self._design(X) @ self.coef_


class ResidualPolicy:
    """argmax_a Q(s, a) over ACTIONS; the identity (delta = 0) when unfitted."""

    def __init__(self, model=None, iterations=0, n_transitions=0):
        self.model = model
        self.iterations = iterations
        self.n_transitions = n_transitions

    @property
    def fitted(self):
        return self.model is not None

    def q_values(self, states):
        states = np.atleast_2d(np.asarray(states, float))
        n = len(states)
        if not self.fitted or n == 0:
            q = np.zeros((n, len(ACTIONS)))
            q[:, list(ACTIONS).index(0.0)] = 1.0
            return q
        cols = []
        for act in range(len(ACTIONS)):
            X = np.column_stack([states, _action_columns(np.full(n, act))])
            cols.append(np.asarray(self.model.predict(X), float))
        return np.column_stack(cols)

    def act(self, states):
        return np.argmax(self.q_values(states), axis=1)

    def deltas(self, states):
        return ACTIONS[self.act(states)]


def fit_fqi(data, cfg=None, seed=0):
    """
    FQI on logged transitions: Q_0 = r, Q_{n+1} = r + gamma (1 - done)
    max_a' Q_n(s', a'). Returns a ResidualPolicy (the identity when there
    are fewer than cfg.min_transitions transitions).
    """
    cfg = cfg or FQIConfig()
    n = len(data["reward"])
    if n < cfg.min_transitions:
        return ResidualPolicy(None, 0, n)
    X = np.column_stack([data["state"], _action_columns(data["action"])])
    y = data["reward"].copy()
    model = None
    nonterminal = ~data["done"]
    for it in range(int(cfg.iterations)):
        model = _regressor(cfg, seed + it)
        model.fit(X, y)
        policy = ResidualPolicy(model, it + 1, n)
        future = np.zeros(n)
        if nonterminal.any():
            future[nonterminal] = policy.q_values(
                data["next_state"][nonterminal]).max(axis=1)
        y = data["reward"] + float(cfg.gamma) * future
    return ResidualPolicy(model, int(cfg.iterations), n)


########################################################################
# The policy on a replayed edition
########################################################################


def policy_frame(lookahead_out, frame, tag_table, policy, **arrays_kwargs):
    """
    Apply the residual policy to one edition's lookahead rows.

    lookahead_out : run_lookahead's rows for this edition (ceiling,
                    value_for_team, price_to_beat, eligible)
    frame         : the prediction frame it was run on
    Returns the rows with delta, c_rl and the 14 state columns. A row
    with no decision (ineligible, or a ceiling below the base price)
    gets delta NaN and c_rl 0.
    """
    from valuation_model.lookahead_replay import EditionArrays

    a = EditionArrays(frame, tag_table, **arrays_kwargs)
    L, K = a.mu.shape
    lot_ix = {o: i for i, o in enumerate(a.order)}
    team_ix = {t: k for k, t in enumerate(a.teams)}
    out = lookahead_out.copy().reset_index(drop=True)
    i = out["auction_order"].map(lot_ix).to_numpy()
    k = out["team"].map(team_ix).to_numpy()
    value_plan = risk_adjusted_value(a.mu, a.sigma_total,
                                     float(out.attrs.get("lookahead_params", {})
                                           .get("kappa", 0.25)))
    ceiling = out["ceiling"].to_numpy(float)
    value = out.get("value_for_team", out["value"]).to_numpy(float)
    value = np.where(np.isfinite(value), value, out["value"].to_numpy(float))
    price = out["price_to_beat"].to_numpy(float)
    base = a.base[i]
    decide = (out["eligible"].fillna(False).astype(bool).to_numpy()
              & (ceiling >= base - 1e-9) & (ceiling > 0))

    cliff = np.zeros(len(out))
    ds = np.zeros(len(out))
    for n in np.flatnonzero(decide):
        later = np.arange(i[n] + 1, L)
        cliff[n] = role_cliff(value[n], a.roles[i[n]], value_plan[later, k[n]],
                              a.roles[later])
        ds[n] = demand_supply(a.roles[i[n]], a.deficit[i[n]], a.supply_from[i[n]])
    purse = a.purse[i, k]
    S = state_vector(
        ceiling, value, price, a.sigma_total[i, k], cliff, purse, a.purse[0, k],
        a.slots[i, k], a.overseas_room[i, k], a.deficit[i, k].sum(axis=1), ds,
        purse / np.maximum(a.purse[i].sum(axis=1), 1.0), i / max(L - 1, 1),
        base, a.overseas[i].astype(float))
    for c, name in enumerate(STATE_FEATURES):
        out[f"fqi_{name}"] = S[:, c]
    act = np.full(len(out), -1)
    if decide.any():
        act[decide] = policy.act(S[decide])
    out["fqi_action"] = act
    out["delta"] = np.where(decide, ACTIONS[np.maximum(act, 0)], np.nan)
    out["c_rl"] = np.where(
        decide, action_ceiling(ceiling, a.max_bid[i, k], np.maximum(act, 0)), 0.0)
    return out
