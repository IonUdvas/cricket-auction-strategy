"""
Dismissal Adjusted Runs (DAR) — the run value of a dismissal (paper Section 4).

A batting-side value function V_e(m, w, i, j) = expected remaining team runs with m legal
balls left, w wickets in hand, striker quality tier i, non-striker tier j, innings e. It is
the Bellman EXPECTATION value (observed play, no optimisation), solved exactly by one
backward sweep over balls (Algorithm 1). The wicket cost on any delivery is

    c(s) = [ V_e(m, w, i, j) − V_e(m−1, w−1, ι(w), j) + δ_fresh ]_+          (eq. 12-13)

defined on EVERY ball (it is a function of the state), so it can be summed over a player's
actual dismissals (realDAR, eq. 14) and, weighted by the league hazard h̄(phase, innings),
over every ball they take part in (xDAR, eq. 15). DAR = realDAR − xDAR (eq. 16).
No global "runs per wicket" constant appears anywhere.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ configuration
_RUNS = np.array([0, 1, 2, 3, 4, 6])          # off-bat scoring outcomes modelled
_NR = len(_RUNS)
_Q = 6                                          # batter quality tiers
_PHASES = 3                                     # Powerplay / Middle / Death
_MAX_BALLS = 120                                # T20 innings length
# empirical-Bayes pseudo-counts (prior deliveries pulling a thin estimate to pooled)
_K_MU, _K_H, _K_SCORE = 60.0, 40.0, 200.0
_STRIKE_SHARE_CLIP = (0.25, 0.75)


def _phase_of_over(ov: int) -> int:
    return 0 if ov <= 6 else (1 if ov <= 15 else 2)


# ------------------------------------------------------------------ player + rate models
def build_batter_models(df: pd.DataFrame) -> dict:
    """Estimate everything the value function needs from the ball-by-ball corpus:

      • per-batter EB-shrunk scoring rate μ_i, dismissal hazard h_i, strike share s_i
      • quality tier for every batter (μ quantiles, ball-weighted)
      • per (tier, phase, innings) scoring distribution over {0,1,2,3,4,6} and hazard
        (EB-smoothed toward the pooled phase/innings distribution)
      • the incoming-batter tier as a function of wickets fallen (actual batting order)
      • the "set curve" freshness factor f(E) (a new batter's early run deficit)
    """
    leg = df["is_legal_ball"] == True                                  # noqa: E712
    rb = pd.to_numeric(df["runs_off_bat"], errors="coerce").fillna(0.0).astype(float)
    df = df.assign(_rb=rb)
    mu0 = float(df.loc[leg, "_rb"].mean())
    h0 = float((df["is_wicket"] == True).sum() / int(leg.sum()))       # noqa: E712

    # --- per-batter EB rates ---
    g = df[leg].groupby("batsman").agg(runs=("_rb", "sum"), balls=("_rb", "size"))
    dis = df[df["is_wicket"] == True].groupby("dismissed_player").size()  # noqa: E712
    g["dis"] = g.index.map(dis).fillna(0.0)
    g["mu"] = (g["runs"] + _K_MU * mu0) / (g["balls"] + _K_MU)
    g["h"] = ((g["dis"] + _K_H * h0) / (g["balls"] + _K_H)).clip(1e-3, 0.5)

    # --- quality tiers (ball-weighted μ quantiles) ---
    wrep = np.maximum(g["balls"].values, 1).astype(int).clip(max=200)
    qs = np.quantile(np.repeat(g["mu"].values, wrep), np.linspace(0, 1, _Q + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    g["tier"] = np.clip(np.digitize(g["mu"].values, qs[1:-1]), 0, _Q - 1)
    tier_of = g["tier"].to_dict()
    mu_of, h_of = g["mu"].to_dict(), g["h"].to_dict()

    # --- strike share s_i (crease-window proxy) ---
    d = df[leg].sort_values(["match_uid", "innings", "over", "ball"]).copy()
    d["_idx"] = d.groupby(["match_uid", "innings"]).cumcount()
    win = (d.groupby(["match_uid", "innings", "batsman"])["_idx"]
             .agg(first="min", last="max", b="size").reset_index())
    win["span"] = win["last"] - win["first"] + 1
    sspan = win.groupby("batsman").agg(bb=("b", "sum"), sp=("span", "sum"))
    s_of = (sspan["bb"] / sspan["sp"]).clip(*_STRIKE_SHARE_CLIP).to_dict()

    # --- per (tier, phase, innings) scoring distribution + hazard ---
    d["_ph"] = d["over"].clip(1, 20).map(_phase_of_over)
    d["_inn"] = (d["innings"] >= 2).astype(int)
    d["_tier"] = d["batsman"].map(tier_of)
    d = d.dropna(subset=["_tier"]); d["_tier"] = d["_tier"].astype(int)
    d["_ri"] = d["_rb"].map({0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 5})
    d.loc[d["_ri"].isna(), "_ri"] = 1                 # rare 5s/odd -> treat as single
    d["_ri"] = d["_ri"].astype(int)
    d["_w"] = (df.loc[d.index, "is_wicket"] == True).astype(int)       # noqa: E712

    SP = np.zeros((_Q, _PHASES, 2, _NR)); HZ = np.zeros((_Q, _PHASES, 2))
    pool_sp = np.zeros((_PHASES, 2, _NR)); pool_hz = np.zeros((_PHASES, 2))
    for (ph, inn), sub in d.groupby(["_ph", "_inn"]):
        cnt = np.bincount(sub["_ri"], minlength=_NR).astype(float)
        pool_sp[ph, inn] = cnt / cnt.sum(); pool_hz[ph, inn] = sub["_w"].mean()
    for (t, ph, inn), sub in d.groupby(["_tier", "_ph", "_inn"]):
        cnt = np.bincount(sub["_ri"], minlength=_NR).astype(float); n = cnt.sum()
        SP[t, ph, inn] = (cnt + _K_SCORE * pool_sp[ph, inn]) / (n + _K_SCORE)
        HZ[t, ph, inn] = (sub["_w"].sum() + _K_H * pool_hz[ph, inn]) / (len(sub) + _K_H)

    # --- incoming batter tier by wickets fallen (actual batting order) ---
    first = (d.sort_values(["match_uid", "innings", "over", "ball"])
               .groupby(["match_uid", "innings", "batsman"]).head(1))
    first["_wf"] = df.loc[first.index, "wickets_fallen"].values
    inc_mu = first.groupby("_wf")["batsman"].apply(
        lambda s: float(np.mean([mu_of.get(x, mu0) for x in s])))
    inc_tier = {int(k): int(np.clip(np.digitize(v, qs[1:-1]), 0, _Q - 1))
                for k, v in inc_mu.items()}

    # --- set curve: mean runs on the k-th ball a batter faces -> freshness f(E) ---
    d["_kf"] = d.groupby(["match_uid", "innings", "batsman"]).cumcount() + 1
    curve = d.groupby("_kf")["_rb"].mean().reindex(range(1, 61)).astype(float).fillna(mu0)
    cum = np.cumsum(curve.values)

    def fresh(E: float) -> float:
        E = int(max(1, round(E)))
        return cum[E - 1] / (E * mu0) if E <= 60 else (cum[-1] + (E - 60) * mu0) / (E * mu0)

    return dict(mu0=mu0, SP=SP, HZ=HZ, inc_tier=inc_tier, tier_of=tier_of,
                mu_of=mu_of, h_of=h_of, s_of=s_of, qs=qs, fresh=fresh, set_cum=cum)


# ------------------------------------------------------------------ DP value function
def solve_value_function(models: dict, innings: int) -> np.ndarray:
    """Backward-recursion solve of V[b, w, i, j] = expected remaining team runs.

    innings: 0 (first) or 1 (second) — uses that innings' scoring/hazard tables.
    Bellman *expectation* (observed play), so a single exact sweep over balls.
    """
    SP, HZ, inc = models["SP"], models["HZ"], models["inc_tier"]
    B = _MAX_BALLS
    V = np.zeros((B + 1, 11, _Q, _Q))                    # V[b, w, striker i, non-striker j]
    for b in range(1, B + 1):
        bowled = B - b
        ov = min(bowled // 6 + 1, 20); ph = _phase_of_over(ov)
        over_end = ((bowled + 1) % 6 == 0)               # this ball completes the over
        Vn = V[b - 1]
        for w in range(1, 11):
            fallen = 10 - w
            it = inc.get(fallen + 1, 0)                  # tier of the batter entering on a wicket
            for i in range(_Q):
                hz = HZ[i, ph, innings]; sp = SP[i, ph, innings]
                acc = np.zeros(_Q)                        # accumulate over non-striker j
                for ri, r in enumerate(_RUNS):
                    swap = (((r % 2) ^ int(over_end)) == 1)
                    nxt = Vn[w, :, i] if swap else Vn[w, i, :]
                    acc = acc + sp[ri] * (r + nxt)
                if w - 1 == 0:
                    wv = 0.0                              # all out -> innings ends
                else:
                    wv = Vn[w - 1, :, it] if over_end else Vn[w - 1, it, :]
                V[b, w, i, :] = hz * wv + (1.0 - hz) * acc
    return V


def _fresh_vec(E: np.ndarray, cum: np.ndarray, mu0: float) -> np.ndarray:
    """Vectorised set-curve fraction f(E) — identical to the scalar `fresh` closure."""
    E = np.maximum(1, np.round(E)).astype(int)
    out = np.empty(len(E), dtype=float)
    m = E <= 60
    out[m] = cum[E[m] - 1] / (E[m] * mu0)
    out[~m] = (cum[-1] + (E[~m] - 60) * mu0) / (E[~m] * mu0)
    return out


def wicket_cost_series(df: pd.DataFrame, models: dict, Vs: list[np.ndarray],
                       paper_compat: bool = False) -> pd.Series:
    """Per-ball wicket cost c(s) of paper eq. (12)-(13), for EVERY row of `df`.

    c(s) = [ V_e(m, w, i, j) − V_e(m−1, w−1, ι(w), j) + δ_fresh ]_+  is a function of
    the match state, defined on every delivery (not only on wicket balls), so it can
    be summed both over a player's actual dismissals (realDAR) and, hazard-weighted,
    over every ball they take part in (xDAR).

    State conventions (identical to the code behind the paper's numbers, apart from the
    wickets-in-hand correction controlled by `paper_compat`):
      m  = legal balls left in the ACTUAL innings after this ball, plus this ball;
      w  = wickets in hand before the ball; i = tier of the batter at risk (the
           dismissed player on wicket rows, the striker otherwise); j = tier of the
           previous row's striker (non-striker proxy); the last legal ball of an
           innings costs 0 (nothing is left to forgo).
    Returns a Series aligned to df.index.
    """
    Q, MAXB = _Q, _MAX_BALLS
    tier_of, mu_of, h_of, s_of = (models["tier_of"], models["mu_of"],
                                  models["h_of"], models["s_of"])
    inc_tier, mu0, cum = models["inc_tier"], models["mu0"], models["set_cum"]
    V = np.stack(Vs)                                            # [innings, m, w, i, j]

    d = df[["match_uid", "innings", "over", "ball", "batsman", "is_legal_ball",
            "is_wicket", "dismissed_player", "wickets_fallen"]].sort_values(
        ["match_uid", "innings", "over", "ball"])
    gk = [d["match_uid"], d["innings"]]
    isleg = (d["is_legal_ball"] == True).astype(int)                   # noqa: E712
    legidx = isleg.groupby(gk).cumsum()
    totleg = isleg.groupby(gk).transform("sum")
    N = (totleg - legidx).clip(lower=0).to_numpy()
    prevbat = d.groupby(["match_uid", "innings"])["batsman"].shift(1)

    is_w = (d["is_wicket"] == True).to_numpy()                          # noqa: E712
    dis = d["dismissed_player"].fillna("").astype(str).to_numpy()
    bat = d["batsman"].fillna("").astype(str).to_numpy()
    victim = pd.Series(np.where(is_w & (dis != ""), dis, bat), index=d.index)

    wf = pd.to_numeric(d["wickets_fallen"], errors="coerce").fillna(0).astype(int).to_numpy()
    # `wickets_fallen` = wickets fallen BEFORE this delivery (verified on every row of the
    # dataset), so wickets in hand before the ball = 10 − wickets_fallen. The code that
    # produced the arXiv v2 numbers used 10 − wickets_fallen + 1 (one wicket too many in
    # hand after the first wicket; the 10th wicket never priced as all out).
    # paper_compat=True reproduces the published numbers exactly.
    w = np.clip(10 - wf + (1 if paper_compat else 0), 1, 10)
    inn = (pd.to_numeric(d["innings"], errors="coerce").fillna(1).to_numpy() >= 2).astype(int)
    b = np.minimum(MAXB, N + 1)

    i_t = victim.map(tier_of).fillna(Q // 2).astype(int).to_numpy()
    j_t = prevbat.map(tier_of).fillna(Q // 2).astype(int).to_numpy()
    inc_arr = np.array([inc_tier.get(int(10 - ww + 1), Q // 2) for ww in range(11)])
    it = inc_arr[w]

    v_in = V[inn, b, w, i_t, j_t]
    v_out = np.where(w >= 2, V[inn, b - 1, np.maximum(w - 1, 0), it, j_t], 0.0)
    h = victim.map(h_of).fillna(0.03).to_numpy()
    s = victim.map(s_of).fillna(0.55).to_numpy()
    mu_in = victim.map(mu_of).fillna(mu0).to_numpy()
    E = (1 - (1 - h) ** (s * N)) / h
    pen = np.maximum(0.0, 1.0 - _fresh_vec(E, cum, mu0)) * mu_in * np.minimum(E, 6.0)
    c = np.maximum(v_in - v_out + pen, 0.0)
    c[N <= 0] = 0.0
    return pd.Series(c, index=d.index).reindex(df.index)


def league_hazard(df: pd.DataFrame) -> np.ndarray:
    """h̄[φ, e]: league dismissal rate per legal ball by phase φ (≤6 / 7-15 / 16-20)
    and innings e (1st / 2nd). All dismissals count (paper Table S9, 'Full dataset'),
    the same event the value function's hazard models, so E[W_b | s_b] = h̄ under
    the null of Proposition 2."""
    leg = (df["is_legal_ball"] == True).to_numpy()                      # noqa: E712
    ov = pd.to_numeric(df["over"], errors="coerce").fillna(1).clip(1, 20).to_numpy()
    ph = np.where(ov <= 6, 0, np.where(ov <= 15, 1, 2))
    inn = (pd.to_numeric(df["innings"], errors="coerce").fillna(1).to_numpy() >= 2).astype(int)
    wk = (df["is_wicket"] == True).to_numpy()                           # noqa: E712
    hb = np.zeros((_PHASES, 2))
    for p in range(_PHASES):
        for e in range(2):
            m = leg & (ph == p) & (inn == e)
            hb[p, e] = wk[m].mean() if m.any() else 0.0
    return hb


def league_hazard_series(df: pd.DataFrame, hb: np.ndarray) -> pd.Series:
    """h̄(φ_b, e_b) for every row (0 on illegal deliveries — xDAR sums legal balls)."""
    leg = (df["is_legal_ball"] == True).to_numpy()                      # noqa: E712
    ov = pd.to_numeric(df["over"], errors="coerce").fillna(1).clip(1, 20).to_numpy()
    ph = np.where(ov <= 6, 0, np.where(ov <= 15, 1, 2))
    inn = (pd.to_numeric(df["innings"], errors="coerce").fillna(1).to_numpy() >= 2).astype(int)
    return pd.Series(np.where(leg, hb[ph, inn], 0.0), index=df.index)
