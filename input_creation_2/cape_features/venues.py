"""
Venue profiles, venue similarity and clustering, home-venue fit.

The profile
-----------
RAE's expectation already contains a venue factor, so the mean RAE of all
balls at a ground is ~0 by construction: an average venue-level RAE says
nothing.  A venue's character is read from two places instead:

    level        the fitted RAE venue multiplier, recency-weighted (log scale)
    interaction  for each bowler group (pace, finger spin, wrist spin) x phase:
                 the mean bowler-view RAE/ball and Impact/ball there.  The RAE
                 model has a GLOBAL bowler-type factor and a GLOBAL venue
                 factor but no venue x bowler-type term, so a ground that
                 helps spin more than the average ground shows up here as
                 spinners beating their expectation (negative RAE, positive
                 Impact) beyond what the main effects explain.

That is 1 + 3 x 3 x 2 = 19 numbers per venue.  Each cell is an empirical
Bayes shrunk mean (towards 0, the average venue) with a pseudo-count
estimated across venues per cell, the same rule the paper uses for its
multipliers, so a thin cell is pulled to "nothing special" instead of
looking extreme.  Balls are recency-weighted (half-life in years) because
pitches change.

Similarity and clusters
-----------------------
Columns are standardised by their between-venue spread (after shrinkage),
distance is Euclidean, similarity is a Gaussian kernel exp(-d^2 / 2h^2) with
h = the median pairwise distance unless given.  Ward clustering on the same
distance gives readable groups and a dendrogram; the auction features use the
continuous similarity, never the cluster labels (those change meaning from
one snapshot to the next).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from input_creation_2.cape_features.snapshots import (
    BOWLER_GROUPS, PHASES, _norm, recency_weights,
)

GROUP_ORDER = ("pace", "finger_spin", "wrist_spin")
PHASE_TAG = {"Powerplay": "pp", "Middle Overs": "mid", "Death Overs": "death"}


def eb_shrink(mean: pd.DataFrame, n_eff: pd.DataFrame, within_var: pd.Series) -> pd.DataFrame:
    """Shrink cell means towards 0 by an empirical-Bayes pseudo-count per column.

    mean, n_eff : venues x cells.  within_var : per-cell ball-level variance.
    tau2 (between-venue variance of the TRUE cell means) is the method-of-
    moments estimate var(mean) - avg(sigma^2 / n), floored at a small value;
    the pseudo-count is kappa = sigma^2 / tau2 and the shrunk mean is
    mean * n / (n + kappa)."""
    out = pd.DataFrame(0.0, index=mean.index, columns=mean.columns)
    kappas = {}
    for c in mean.columns:
        m, n = mean[c], n_eff[c]
        ok = n > 0
        if ok.sum() < 2:
            kappas[c] = np.inf
            continue
        s2 = float(within_var.get(c, np.nan))
        w = n[ok] / n[ok].sum()
        mu = float((w * m[ok]).sum())
        var_between = float((w * (m[ok] - mu) ** 2).sum())
        noise = float((w * s2 / n[ok]).sum())
        tau2 = max(var_between - noise, 1e-3 * max(var_between, 1e-12))
        kappa = s2 / tau2
        kappas[c] = kappa
        out[c] = np.where(ok, m.fillna(0.0) * n / (n + kappa), 0.0)
    out.attrs["kappa"] = kappas
    return out


def venue_profiles(balls: pd.DataFrame, cutoff, venue_level: pd.Series | None = None,
                   half_life_years: float | None = 3.0, min_balls: int = 2000) -> pd.DataFrame:
    """One row per venue with at least `min_balls` legal balls before `cutoff`.

    Columns: level, then <metric>_<group>_<phase> for metric in (rae, imp).
    `rae` is the bowler-view RAE/ball (positive = bowlers of that group concede
    more than expected there); `imp` is bowling Impact/ball (positive = good
    for that group).  Attrs: n_balls (per venue), kappa (per cell)."""
    b = balls[balls["legal"]].copy()
    b["group"] = b["bowler_type"].map(BOWLER_GROUPS)
    b["w"] = recency_weights(b["match_date"], cutoff, half_life_years)

    n_balls = b.groupby("venue").size()
    keep = n_balls.index[n_balls >= min_balls]
    b = b[b["venue"].isin(keep)]
    typed = b.dropna(subset=["group"])

    means, neffs, within = {}, {}, {}
    for metric, col in (("rae", "rae_bowl"), ("imp", "bowl_imp")):
        x = typed.assign(wx=typed["w"] * typed[col], wx2=typed["w"] * typed[col] ** 2,
                         w2=typed["w"] ** 2)
        g = x.groupby(["venue", "group", "phase"])[["w", "wx", "wx2", "w2"]].sum()
        for grp in GROUP_ORDER:
            for ph in PHASES:
                cell = f"{metric}_{grp}_{PHASE_TAG[ph]}"
                try:
                    sub = g.xs((grp, ph), level=("group", "phase"))
                except KeyError:
                    sub = pd.DataFrame(columns=["w", "wx", "wx2", "w2"], dtype=float)
                sub = sub.reindex(keep).fillna(0.0)
                m = sub["wx"] / sub["w"].replace(0, np.nan)
                means[cell] = m
                neffs[cell] = (sub["w"] ** 2 / sub["w2"].replace(0, np.nan)).fillna(0.0)
                tot = sub.sum()
                mu = tot["wx"] / tot["w"] if tot["w"] > 0 else 0.0
                within[cell] = (tot["wx2"] / tot["w"] - mu ** 2) if tot["w"] > 0 else np.nan

    shrunk = eb_shrink(pd.DataFrame(means), pd.DataFrame(neffs), pd.Series(within))
    prof = pd.DataFrame(index=pd.Index(keep, name="venue"))
    lvl = venue_level.reindex(keep) if venue_level is not None else pd.Series(0.0, index=keep)
    prof["level"] = lvl.fillna(0.0).to_numpy()
    prof = prof.join(shrunk)
    prof.attrs["n_balls"] = n_balls.reindex(keep)
    prof.attrs["kappa"] = shrunk.attrs.get("kappa", {})
    return prof


def standardise(profile: pd.DataFrame) -> pd.DataFrame:
    sd = profile.std(ddof=0).replace(0, 1.0)
    return (profile - profile.mean()) / sd


def venue_distance(profile: pd.DataFrame) -> pd.DataFrame:
    """Euclidean distance between standardised profiles, scaled by sqrt(dims)."""
    z = standardise(profile).to_numpy()
    sq = (z ** 2).sum(1)
    d2 = np.clip(sq[:, None] + sq[None, :] - 2 * z @ z.T, 0, None)
    d = np.sqrt(d2 / max(z.shape[1], 1))
    np.fill_diagonal(d, 0.0)
    return pd.DataFrame(d, index=profile.index, columns=profile.index)


def venue_similarity(profile: pd.DataFrame, bandwidth: float | None = None) -> pd.DataFrame:
    """Gaussian-kernel similarity in [0, 1]; 1 on the diagonal."""
    d = venue_distance(profile)
    if bandwidth is None:
        off = d.to_numpy()[~np.eye(len(d), dtype=bool)]
        bandwidth = float(np.median(off)) if off.size else 1.0
    s = np.exp(-(d ** 2) / (2 * bandwidth ** 2))
    s.attrs["bandwidth"] = bandwidth
    return s


def venue_clusters(profile: pd.DataFrame, n_clusters: int = 6):
    """Ward clustering on standardised profiles.  Returns (labels, linkage)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    z = standardise(profile).to_numpy()
    if len(z) < 2:
        return pd.Series(1, index=profile.index, name="cluster"), None
    L = linkage(z, method="ward")
    lab = fcluster(L, t=min(n_clusters, len(z)), criterion="maxclust")
    return pd.Series(lab, index=profile.index, name="cluster"), L


def most_similar(sim: pd.DataFrame, venue: str, top: int = 10) -> pd.Series:
    """The `top` venues most similar to `venue` (itself excluded)."""
    return sim[venue].drop(venue).sort_values(ascending=False).head(top)


def resolve_venue(patterns, venues, n_balls: pd.Series | None = None):
    """The venue key matching any of the lower-case substrings `patterns`
    (most balls wins when several match).  None when nothing matches."""
    if isinstance(patterns, str):
        patterns = [patterns]
    hits = [v for v in venues if any(p in _norm(v) for p in patterns)]
    if not hits:
        return None
    if n_balls is not None:
        return max(hits, key=lambda v: float(n_balls.get(v, 0)))
    return hits[0]


# ---------------------------------------------------------------------------
# Home-venue fit
# ---------------------------------------------------------------------------

def venue_fit(player_venue: pd.DataFrame, player_overall: pd.DataFrame,
              sim: pd.DataFrame, home: dict, kappa: float = 3000.0,
              exclude_home: bool = False, prior_balls: float = 0.0) -> pd.DataFrame:
    """Similarity-weighted Impact/ball for each player at a team's home ground(s).

    player_venue   : index (player, venue), columns Balls, Impact
    player_overall : index player, columns Balls, Impact
    home           : {venue key: weight}, weights summing to 1 (second homes)
    kappa          : balls of pseudo-evidence pulling the fit to the player's
                     overall Impact/ball (3000 by default: see
                     venue_transfer_check, which found little transfer)
    prior_balls    : the overall rate itself is shrunk towards 0 by this
                     many balls, so a 4-ball career does not anchor the fit
                     to an extreme rate

        s_v      = sum_h w_h * sim(v, h)
        raw      = sum_v s_v * Impact_pv / sum_v s_v * Balls_pv
        eff      = sum_v s_v * Balls_pv
        fit      = (eff * raw + kappa * overall) / (eff + kappa)

    Returns per player: fit, fit_minus_overall, eff_balls.  Players with no
    balls anywhere get NaN.  Venues without a profile get similarity 0
    except a home venue itself (similarity 1 to itself), so a brand-new home
    ground still counts its own balls."""
    home = {h: w for h, w in home.items() if w > 0}
    if not home:
        raise ValueError("empty home-venue map")
    pv = player_venue.reset_index()
    s = pd.Series(0.0, index=pd.Index(pv["venue"].unique(), name="venue"))
    for h, w in home.items():
        if h in sim.columns:
            s = s.add(w * sim[h].reindex(s.index).fillna(0.0), fill_value=0.0)
        if exclude_home:
            s.loc[s.index == h] = 0.0
        elif h in s.index and h not in sim.columns:
            s.loc[h] += w
    pv["s"] = pv["venue"].map(s).fillna(0.0)
    pv["sb"] = pv["s"] * pv["Balls"]
    pv["si"] = pv["s"] * pv["Impact"]
    g = pv.groupby("player")[["sb", "si"]].sum()
    ov = player_overall[["Balls", "Impact"]].copy()
    ov["rate"] = ov["Impact"] / (ov["Balls"] + prior_balls).where(ov["Balls"] > 0)
    out = ov[["rate"]].join(g, how="left").fillna({"sb": 0.0, "si": 0.0})
    fit = (out["si"] + kappa * out["rate"]) / (out["sb"] + kappa)
    return pd.DataFrame({
        "fit": fit,
        "fit_minus_overall": fit - out["rate"],
        "eff_balls": out["sb"],
    }, index=out.index)


# ---------------------------------------------------------------------------
# The pre-check: does similarity-pooled venue form transfer at all?
# ---------------------------------------------------------------------------

def _player_venue_impact(balls: pd.DataFrame, role: str) -> pd.DataFrame:
    pcol, icol = ("batsman", "bat_imp") if role == "bat" else ("bowler", "bowl_imp")
    b = balls[balls["legal"]]
    g = b.groupby([pcol, "venue"])[icol].agg(["size", "sum"])
    g.columns = ["Balls", "Impact"]
    g.index = g.index.set_names(["player", "venue"])
    return g


def venue_transfer_check(balls: pd.DataFrame, split_date, role: str = "bowl",
                         min_later_balls: int = 60, min_venue_balls: int = 2000,
                         half_life_years: float | None = 3.0, kappa: float = 3000.0,
                         venue_level: pd.Series | None = None) -> dict:
    """Split-half test of venue similarity, using only `balls` (one snapshot).

    Profiles, similarity and each player's earlier form come from balls
    before `split_date`; the target is the player's Impact/ball at venue X
    after it, for every (player, X) with at least `min_later_balls` later
    balls at X.  Predictions:

        overall      earlier overall Impact/ball
        same_venue   earlier Impact/ball at X itself, shrunk to overall
        similar_excl similarity-weighted over OTHER venues (X excluded),
                     shrunk to overall: the venue-transfer claim on its own
        similar_incl similarity-weighted including X: the feature as built

    Scored by later-balls-weighted MSE, and by the correlation between the
    predicted and realised venue DEVIATION (later at X minus later overall),
    which is the part overall skill cannot explain.  Venue fit is worth
    feeding the model only if similar_* beats overall."""
    split = pd.Timestamp(split_date)
    early = balls[balls["match_date"] < split]
    late = balls[balls["match_date"] >= split]
    prof = venue_profiles(early, split, venue_level, half_life_years, min_venue_balls)
    sim = venue_similarity(prof)

    pv_e = _player_venue_impact(early, role)
    ov_e = pv_e.groupby(level="player")[["Balls", "Impact"]].sum()
    pv_l = _player_venue_impact(late, role)
    ov_l = pv_l.groupby(level="player")[["Balls", "Impact"]].sum()
    target = pv_l[pv_l["Balls"] >= min_later_balls].reset_index()
    target = target[target["player"].isin(ov_e.index[ov_e["Balls"] > 0])
                    & target["venue"].isin(prof.index)]

    rows = []
    for venue, grp in target.groupby("venue"):
        players = grp["player"].to_numpy()
        incl = venue_fit(pv_e, ov_e.loc[players], sim, {venue: 1.0}, kappa)
        excl = venue_fit(pv_e, ov_e.loc[players], sim, {venue: 1.0}, kappa, exclude_home=True)
        same = venue_fit(pv_e, ov_e.loc[players], pd.DataFrame(np.eye(1), index=[venue], columns=[venue]),
                         {venue: 1.0}, kappa)
        overall = ov_e.loc[players, "Impact"] / ov_e.loc[players, "Balls"]
        later_overall = ov_l.loc[players, "Impact"] / ov_l.loc[players, "Balls"]
        for i, p in enumerate(players):
            rows.append({
                "player": p, "venue": venue, "later_balls": int(grp["Balls"].iloc[i]),
                "actual": float(grp["Impact"].iloc[i] / grp["Balls"].iloc[i]),
                "later_overall": float(later_overall[p]),
                "overall": float(overall[p]), "same_venue": float(same.loc[p, "fit"]),
                "similar_excl": float(excl.loc[p, "fit"]), "similar_incl": float(incl.loc[p, "fit"]),
            })
    R = pd.DataFrame(rows)
    if R.empty:
        return {"pairs": 0, "table": R}
    w = R["later_balls"].to_numpy(float)
    dev = R["actual"] - R["later_overall"]
    summary = {}
    for k in ("overall", "same_venue", "similar_excl", "similar_incl"):
        err = R["actual"] - R[k]
        pred_dev = R[k] - R["overall"]
        summary[k] = {
            "wmse": float(np.average(err ** 2, weights=w)),
            "dev_corr": (float(np.corrcoef(pred_dev, dev)[0, 1])
                         if k != "overall" and pred_dev.std() > 0 else np.nan),
        }
    base = summary["overall"]["wmse"]
    for k in summary:
        summary[k]["wmse_vs_overall_pct"] = 100.0 * (summary[k]["wmse"] / base - 1.0)
    return {"pairs": len(R), "players": R["player"].nunique(), "venues": R["venue"].nunique(),
            "summary": pd.DataFrame(summary).T, "table": R}
