"""
Player ratings, player style profiles, clusters and substitutes.

Ratings
-------
Career and recent-window RAE/ball and Impact/ball for batting and bowling,
shrunk towards 0 (the average player) by `shrink_balls` of pseudo-evidence:
rate = total / (balls + shrink_balls).  Bowling RAE is sign-flipped so that,
like every other column here, higher is better.

Profiles: "same kind of player" and "as good" kept apart
--------------------------------------------------------
A team that missed a death-overs left-arm quick wants the same KIND of
player, then the best available of that kind.  So each player gets

    style    what he does and where his value comes from, level removed:
             batting  phase shares of balls faced (3), share of balls
                      faced against spin, phase Impact/ball minus his
                      overall Impact/ball (3), spin minus pace Impact/ball,
                      batting hand (left = 1)
             bowling  phase shares of balls bowled (3), bowler sub-type
                      one-hot (5), phase Impact/ball minus overall (3),
                      bowling hand (left = 1)
    quality  his overall shrunk Impact/ball

Every rate inside the style vector is shrunk the same way as the ratings, so
a 150-ball player's phase split is mostly "average" instead of noise.
Clusters are a diagonal Gaussian mixture on the standardised style vectors
(soft memberships: a top-order batter who also finishes belongs partly to
both groups, like the curated archetype tags).  Substitutes are nearest
neighbours in the same standardised space.

Impact here always means RAE and the centred DAR together (paper section 5);
DAR is never used on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from input_creation_2.cape_features.snapshots import (
    BOWLER_TYPES, PHASES, SPIN_TYPES, recency_weights,
)
from input_creation_2.cape_features.venues import PHASE_TAG

ROLES = ("bat", "bowl")


# ---------------------------------------------------------------------------
# Ratings
# ---------------------------------------------------------------------------

def rating_table(snapshot, shrink_balls: float = 100.0) -> pd.DataFrame:
    """Per CAPE player: <role>_<window>_{balls, rae_pb, impact_pb, impact}.

    window is `career` or `recent`.  impact is the TOTAL (volume-aware);
    the per-ball columns are shrunk rates (quality).  Higher = better in
    every column."""
    parts = []
    for role, sign in (("bat", 1.0), ("bowl", -1.0)):
        for window, tab in (("career", getattr(snapshot, role)),
                            ("recent", getattr(snapshot, f"{role}_recent"))):
            n = tab["Balls"].astype(float)
            p = f"{role}_{window}_"
            parts.append(pd.DataFrame({
                p + "balls": n,
                p + "rae_pb": sign * tab["RAE"] / (n + shrink_balls),
                p + "impact_pb": tab["Impact"] / (n + shrink_balls),
                p + "impact": tab["Impact"],
            }, index=tab.index))
    out = pd.concat(parts, axis=1)
    count_cols = [c for c in out.columns if c.endswith(("_balls", "_impact"))]
    out[count_cols] = out[count_cols].fillna(0.0)
    rate_cols = [c for c in out.columns if c.endswith("_pb")]
    out[rate_cols] = out[rate_cols].fillna(0.0)
    out.index.name = "player"
    return out


# ---------------------------------------------------------------------------
# Style profiles
# ---------------------------------------------------------------------------

def _hand(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.lower()
    return s.str.startswith("l").astype(float)


def style_profiles(balls: pd.DataFrame, cutoff, role: str, min_balls: int = 120,
                   shrink_balls: float = 100.0, half_life_years: float | None = 3.0
                   ) -> pd.DataFrame:
    """Style vectors (columns style_*) plus `quality` and `balls`, one row per
    player with at least `min_balls` legal balls in the role."""
    b = balls[balls["legal"]].copy()
    b["w"] = recency_weights(b["match_date"], cutoff, half_life_years)
    pcol, icol = ("batsman", "bat_imp") if role == "bat" else ("bowler", "bowl_imp")
    b["wi"] = b["w"] * b[icol]

    tot = b.groupby(pcol).agg(balls=("legal", "size"), w=("w", "sum"), wi=("wi", "sum"))
    keep = tot.index[tot["balls"] >= min_balls]
    b = b[b[pcol].isin(keep)]
    tot = tot.loc[keep]
    overall = tot["wi"] / (tot["w"] + shrink_balls)

    out = pd.DataFrame(index=pd.Index(keep, name="player"))
    ph = b.groupby([pcol, "phase"])[["w", "wi"]].sum()
    for p in PHASES:
        tag = PHASE_TAG[p]
        try:
            g = ph.xs(p, level="phase").reindex(keep).fillna(0.0)
        except KeyError:
            g = pd.DataFrame({"w": 0.0, "wi": 0.0}, index=keep)
        out[f"style_share_{tag}"] = g["w"] / tot["w"]
        rate = g["wi"] / (g["w"] + shrink_balls)
        out[f"style_rel_{tag}"] = rate - overall

    if role == "bat":
        spin = b["bowler_type"].isin(SPIN_TYPES)
        pace = b["bowler_type"].isin(("Right-arm Pace", "Left-arm Pace"))
        gs = b[spin].groupby(pcol)[["w", "wi"]].sum().reindex(keep).fillna(0.0)
        gp = b[pace].groupby(pcol)[["w", "wi"]].sum().reindex(keep).fillna(0.0)
        typed = (gs["w"] + gp["w"]).replace(0, np.nan)
        out["style_share_vs_spin"] = (gs["w"] / typed).fillna(gs["w"].sum() / max(typed.sum(), 1e-9))
        out["style_spin_minus_pace"] = (gs["wi"] / (gs["w"] + shrink_balls)
                                        - gp["wi"] / (gp["w"] + shrink_balls))
    else:
        bt = b.groupby([pcol, "bowler_type"])["w"].sum().unstack(fill_value=0.0).reindex(keep).fillna(0.0)
        for t in BOWLER_TYPES:
            col = bt[t] if t in bt.columns else 0.0
            out["style_type_" + t.lower().replace("-", "_").replace(" ", "_")] = col / tot["w"]

    hcol = "batsman_hand" if role == "bat" else "bowler_hand"
    if hcol in b.columns and (b[hcol].astype(str).str.len() > 0).any():
        hand = (b[[pcol, hcol]].astype(str).value_counts().reset_index()
                .drop_duplicates(pcol).set_index(pcol)[hcol])
        out["style_left_handed"] = _hand(hand.reindex(keep).fillna(""))
    out["quality"] = overall
    out["balls"] = tot["balls"]
    return out


def style_columns(profile: pd.DataFrame) -> list[str]:
    return [c for c in profile.columns if c.startswith("style_")]


def _standardise(x: np.ndarray) -> np.ndarray:
    sd = x.std(0)
    sd[sd == 0] = 1.0
    return (x - x.mean(0)) / sd


# ---------------------------------------------------------------------------
# Clusters: diagonal Gaussian mixture, numpy only
# ---------------------------------------------------------------------------

def gaussian_mixture(z: np.ndarray, k: int, seed: int = 0, n_init: int = 4,
                     max_iter: int = 200, tol: float = 1e-6, reg: float = 1e-3):
    """Diagonal-covariance GMM by EM, k-means++ starts, best of `n_init` by
    log-likelihood.  Returns (responsibilities n x k, means, variances,
    weights, loglik)."""
    n, d = z.shape
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        idx = [int(rng.integers(n))]
        for _ in range(1, k):
            d2 = ((z[:, None, :] - z[idx][None, :, :]) ** 2).sum(-1).min(1)
            p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
            idx.append(int(rng.choice(n, p=p)))
        mu = z[idx].copy()
        var = np.tile(z.var(0) + reg, (k, 1))
        pi = np.full(k, 1.0 / k)
        prev = -np.inf
        for _ in range(max_iter):
            logp = (-0.5 * (((z[:, None, :] - mu[None]) ** 2) / var[None]).sum(-1)
                    - 0.5 * np.log(2 * np.pi * var).sum(-1)[None] + np.log(pi)[None])
            m = logp.max(1, keepdims=True)
            ll = float((m[:, 0] + np.log(np.exp(logp - m).sum(1))).sum())
            r = np.exp(logp - m)
            r /= r.sum(1, keepdims=True)
            nk = r.sum(0) + 1e-12
            pi = nk / n
            mu = (r.T @ z) / nk[:, None]
            var = (r.T @ (z ** 2)) / nk[:, None] - mu ** 2 + reg
            if ll - prev < tol * abs(ll):
                break
            prev = ll
        if best is None or ll > best[-1]:
            best = (r, mu, var, pi, ll)
    return best


def cluster_players(profile: pd.DataFrame, k: int = 8, seed: int = 0) -> pd.DataFrame:
    """Soft memberships p_0..p_{k-1} and the hard `cluster` (argmax)."""
    cols = style_columns(profile)
    z = _standardise(profile[cols].to_numpy(float))
    r, *_ = gaussian_mixture(z, k, seed=seed)
    out = pd.DataFrame(r, index=profile.index, columns=[f"p_{j}" for j in range(r.shape[1])])
    out["cluster"] = r.argmax(1)
    return out


# ---------------------------------------------------------------------------
# Substitutes
# ---------------------------------------------------------------------------

def standardised_style(profile: pd.DataFrame) -> pd.DataFrame:
    """Style columns standardised over the WHOLE profiled population, so a
    distance between two auction players means the same in every pool."""
    cols = style_columns(profile)
    return pd.DataFrame(_standardise(profile[cols].to_numpy(float)),
                        index=profile.index, columns=cols)


def style_distance(profile: pd.DataFrame, players=None, z: pd.DataFrame | None = None
                   ) -> pd.DataFrame:
    """Pairwise style distance among `players` (all when None)."""
    z = standardised_style(profile) if z is None else z
    if players is not None:
        z = z.loc[[p for p in players if p in z.index]]
    cols = z.columns
    idx = z.index
    z = z.to_numpy()
    sq = (z ** 2).sum(1)
    d = np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2 * z @ z.T, 0, None) / max(len(cols), 1))
    np.fill_diagonal(d, 0.0)
    return pd.DataFrame(d, index=idx, columns=idx)


def substitutes(profile: pd.DataFrame, player: str, top: int = 10, pool=None,
                min_balls: int = 0) -> pd.DataFrame:
    """The `top` players most like `player` in style (within `pool` when
    given, and with at least `min_balls`), with their quality."""
    z = standardised_style(profile)
    cand = profile.index if pool is None else pd.Index([p for p in pool if p in profile.index])
    cand = cand[profile.loc[cand, "balls"] >= min_balls].union([player])
    d = style_distance(profile, cand, z)[player].drop(player).sort_values().head(top)
    return pd.DataFrame({"distance": d, "quality": profile.loc[d.index, "quality"],
                         "balls": profile.loc[d.index, "balls"]})


def close_substitute_threshold(dist: pd.DataFrame, quantile: float = 0.10) -> float:
    off = dist.to_numpy()[~np.eye(len(dist), dtype=bool)]
    return float(np.quantile(off, quantile)) if off.size else 0.0
