"""
Venue clustering and player x venue Impact.

The question this answers: how well does THIS player suit THIS ground?
Ashwin on a turning track, Hazlewood at the Chinnaswamy.  The player's
overall Impact already says how good he is; this adds the venue-specific part.

1. Venue character (venue_character)
   A handful of readable traits per ground, each an empirical-Bayes shrunk
   CAPE quantity from venues.venue_profiles:

     level            scoring level (the fitted RAE venue multiplier, log)
     spin_adv         spin minus pace bowling Impact/ball, middle overs
     finger_vs_wrist  finger spin minus wrist spin bowling Impact/ball, middle
     seam_pp          pace bowling Impact/ball in the powerplay (new-ball help)
     pace_death       pace bowling Impact/ball at the death
     lhb_adv          left- minus right-handed batting Impact/ball

   RAE already removes each venue's overall scoring level, so these are
   INTERACTIONS: a ground where spinners beat their expectation by more than
   spinners do on average is spin-friendly, whatever its par score.

2. Venue clusters (character_clusters)
   Ward hierarchical clustering on the standardised CLUSTER_TRAITS of the grounds
   with enough data (`min_balls`); thinner grounds are attached to the
   nearest cluster centre and flagged.  describe_clusters names each cluster
   by its strongest traits.

3. Player x venue Impact (VenueImpactModel.score)

     score(p, v) = overall(p)
                 + lambda_role * type_effect(p, cluster(v))
                 + personal(p, cluster(v))

   overall       his shrunk Impact/ball everywhere
   type_effect   how players of HIS TYPE do in grounds of this cluster: the
                 cluster's ball-weighted cells, mixed by his own profile
                 (a bowler's sub-type x phase mix, a batter's hand x phase mix)
   personal      his own Impact/ball in this cluster's grounds beyond what
                 overall + type effect predict, shrunk by `kappa` balls
   lambda, mu    how much the type effect and the personal record are worth,
                 per role, LEARNED by calibrate on a split-half inside the
                 pre-cutoff data (least squares, clipped to [0, 1]): 0 means
                 the data show no out-of-sample value, 1 means full weight

     score(p, v) = overall + lambda * type_effect + mu * personal

Everything comes from one CAPE fit on matches strictly before `cutoff`, so a
model built for an auction uses nothing from on or after it.
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from input_creation_2.cape_features import venues as V
from input_creation_2.cape_features.snapshots import BOWLER_GROUPS, build_snapshot

PHASE_TAG = V.PHASE_TAG
TRAITS = ("level", "spin_adv", "finger_vs_wrist", "seam_pp", "pace_death", "lhb_adv")
# Clustered on these.  Scoring level is left out on purpose: RAE and Impact
# are already measured against each ground's par, so a high-scoring ground
# does not by itself suit anyone.  finger_vs_wrist and lhb_adv are noisier
# and split grounds on small differences; they stay in the trait table and
# still reach the score through the type cells.
CLUSTER_TRAITS = ("spin_adv", "seam_pp", "pace_death")
TRAIT_NAMES = {
    "level": ("high-scoring", "low-scoring"),
    "spin_adv": ("spin-friendly", "pace-friendly"),
    "finger_vs_wrist": ("finger spin", "wrist spin"),
    "seam_pp": ("new-ball seam", "flat new ball"),
    "pace_death": ("death pace holds up", "death pace punished"),
    "lhb_adv": ("left-hand bat friendly", "right-hand bat friendly"),
}
ROLES = ("bat", "bowl")


# ---------------------------------------------------------------------------
# 1-2. Character and clusters
# ---------------------------------------------------------------------------

def venue_character(profile: pd.DataFrame) -> pd.DataFrame:
    """The readable trait table from a venues.venue_profiles frame."""
    p = profile
    c = pd.DataFrame(index=p.index)
    c["level"] = p["level"]
    c["spin_adv"] = p[["imp_finger_spin_mid", "imp_wrist_spin_mid"]].mean(axis=1) - p["imp_pace_mid"]
    c["finger_vs_wrist"] = p["imp_finger_spin_mid"] - p["imp_wrist_spin_mid"]
    c["seam_pp"] = p["imp_pace_pp"]
    c["pace_death"] = p["imp_pace_death"]
    lhb = [f"bat_LHB_{t}" for t in ("pp", "mid", "death")]
    rhb = [f"bat_RHB_{t}" for t in ("pp", "mid", "death")]
    if set(lhb + rhb) <= set(p.columns):
        c["lhb_adv"] = p[lhb].mean(axis=1) - p[rhb].mean(axis=1)
    else:
        c["lhb_adv"] = 0.0
    return c


def character_clusters(character: pd.DataFrame, n_balls: pd.Series, k: int = 6,
                       min_balls: int = 5000):
    """Ward clusters of the well-sampled grounds; the rest join the nearest
    centre.  Returns (labels, z, centres): labels has columns cluster and
    core (True = clustered on its own data), z the standardised traits."""
    from scipy.cluster.hierarchy import fcluster, linkage
    nb = n_balls.reindex(character.index).fillna(0)
    core = character[nb >= min_balls]
    if len(core) < k:
        core = character.loc[nb.sort_values(ascending=False).index[:max(k, 2)]]
    mu, sd = core.mean(), core.std(ddof=0).replace(0, 1.0)
    z_core = (core - mu) / sd
    lab = pd.Series(fcluster(linkage(z_core.to_numpy(), "ward"), k, "maxclust"), index=core.index)
    centres = z_core.groupby(lab).mean()
    z = (character - mu) / sd
    d = ((z.to_numpy()[:, None, :] - centres.to_numpy()[None]) ** 2).sum(-1)
    labels = pd.DataFrame({"cluster": centres.index.to_numpy()[d.argmin(1)],
                           "core": z.index.isin(core.index)}, index=character.index)
    labels.loc[lab.index, "cluster"] = lab
    labels.index.name = "venue"
    return labels, z, centres


def describe_clusters(z: pd.DataFrame, labels: pd.DataFrame, n_balls: pd.Series,
                      examples: int = 6) -> pd.DataFrame:
    """Per cluster: mean standardised traits, a name from the two strongest
    traits, size, and the best-sampled member grounds."""
    rows = []
    for c, members in labels.groupby("cluster").groups.items():
        core = [v for v in members if labels.at[v, "core"]]
        m = z.loc[core or list(members)].mean()
        top = m.abs().sort_values(ascending=False).index[:2]
        name = ", ".join(TRAIT_NAMES[t][0 if m[t] > 0 else 1] for t in top if abs(m[t]) >= 0.4)
        ex = n_balls.reindex(list(members)).sort_values(ascending=False).index[:examples]
        rows.append({"cluster": c, "name": name or "average", "venues": len(members),
                     "core_venues": len(core), **{t: round(float(m[t]), 2) for t in z.columns},
                     "examples": "; ".join(ex)})
    return pd.DataFrame(rows).set_index("cluster")


# ---------------------------------------------------------------------------
# 3. Type effects
# ---------------------------------------------------------------------------

def effect_cells(profile: pd.DataFrame) -> list[str]:
    return [c for c in profile.columns if c.startswith(("imp_", "bat_LHB_", "bat_RHB_"))]


def cluster_cells(profile: pd.DataFrame, labels: pd.DataFrame, n_balls: pd.Series) -> pd.DataFrame:
    """Ball-weighted mean of each type cell over a cluster's grounds."""
    cells = effect_cells(profile)
    w = n_balls.reindex(profile.index).fillna(0)
    lab = labels["cluster"].reindex(profile.index)
    return profile[cells].mul(w, axis=0).groupby(lab).sum().div(w.groupby(lab).sum(), axis=0)


def type_mix(balls: pd.DataFrame, role: str) -> pd.DataFrame:
    """Each player's share of balls in each type cell: bowlers by sub-type
    group x phase (imp_*), batters by hand x phase (bat_*)."""
    b = balls[balls["legal"]]
    tag = b["phase"].map(PHASE_TAG)
    if role == "bowl":
        g = b["bowler_type"].map(BOWLER_GROUPS)
        cell, who = ("imp_" + g + "_" + tag).where(g.notna()), b["bowler"]
    else:
        h = b["batsman_hand"].astype(str).str.lower().str[:1].map({"l": "LHB", "r": "RHB"})
        cell, who = ("bat_" + h + "_" + tag).where(h.notna()), b["batsman"]
    f = pd.DataFrame({"p": who.to_numpy(), "cell": cell.to_numpy()}).dropna()
    n = f.groupby(["p", "cell"]).size()
    return (n / n.groupby(level=0).transform("sum")).unstack(fill_value=0.0)


def type_effect(mix: pd.DataFrame, cells: pd.DataFrame, players, clusters) -> np.ndarray:
    """type_effect(p, cluster) for aligned arrays of players and clusters."""
    cols = [c for c in mix.columns if c in cells.columns]
    M = mix.reindex(columns=cols).reindex(list(players)).fillna(0.0).to_numpy()
    C = cells.reindex(columns=cols).reindex(list(clusters)).fillna(0.0).to_numpy()
    return (M * C).sum(1)


def _player_venue(balls: pd.DataFrame, role: str) -> pd.DataFrame:
    pcol, icol = ("batsman", "bat_imp") if role == "bat" else ("bowler", "bowl_imp")
    g = balls[balls["legal"]].groupby([pcol, "venue"])[icol].agg(["size", "sum"])
    g.columns = ["Balls", "Impact"]
    g.index = g.index.set_names(["player", "venue"])
    return g


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

DEFAULTS = {
    "half_life_years": 3.0,
    "venue_min_balls": 2000,     # grounds below this get no profile
    "cluster_min_balls": 5000,   # grounds clustered on their own data
    "n_clusters": 6,
    "cluster_traits": CLUSTER_TRAITS,
    "shrink_balls": 100,         # overall rate = Impact / (balls + this)
    "kappa": 3000,               # personal venue record shrinkage (balls)
    "calibration_years": 4,      # lambda learned on a split this long before the cutoff
    "era_years": None,           # e.g. 3: cluster each ground per 3-year period (None = whole
                                 # history, recency-weighted; this predicts better, see README)
}


def era_of(dates, cutoff, years):
    """Period index counted back from the cutoff: 0 = the last `years` years."""
    days = (pd.Timestamp(cutoff) - pd.to_datetime(dates)).dt.days.to_numpy()
    return np.floor_divide(np.maximum(days - 1, 0), int(round(365.25 * years)))


def era_label(cutoff, k, years):
    end = pd.Timestamp(cutoff) - pd.Timedelta(days=int(round(365.25 * years)) * k + 1)
    start = end - pd.Timedelta(days=int(round(365.25 * years)) - 1)
    return f"{start.strftime('%b %Y')}-{end.strftime('%b %Y')}"


def with_eras(balls, cutoff, years):
    """Copy of `balls` whose venue is "<ground> [<period>]", plus venue_base."""
    b = balls.copy()
    k = era_of(b["match_date"], cutoff, years)
    labels = {e: era_label(cutoff, e, years) for e in np.unique(k)}
    b["venue_base"] = b["venue"]
    b["era"] = k
    b["venue"] = b["venue"].astype(str) + " [" + pd.Series(k, index=b.index).map(labels) + "]"
    return b


class VenueImpactModel:
    """Venue clusters and player x venue Impact for one cutoff.

        m = VenueImpactModel.build(cape_df, cutoff="2025-12-16")
        m.clusters_summary                    # what each venue cluster is
        m.similar_venues("Eden Gardens, Kolkata")
        m.score("Josh Hazlewood", "M Chinnaswamy Stadium, Bengaluru", "bowl")
        m.leaderboard("MA Chidambaram Stadium, Chepauk, Chennai", "bowl", players=pool)
        m.save(dir); VenueImpactModel.load(dir)
    """

    def __init__(self, cutoff, cfg, profile, character, labels, z, centres, summary,
                 cells, mixes, player_venue, overall, lam, mu=None, calibration=None):
        self.cutoff, self.cfg = cutoff, cfg
        self.profile, self.character = profile, character
        self.labels, self.z, self.centres, self.clusters_summary = labels, z, centres, summary
        self.cells, self.mixes = cells, mixes
        self.player_venue, self.overall = player_venue, overall
        self.lam = lam
        self.mu = mu if mu is not None else {r: 1.0 for r in ROLES}
        self.calibration = calibration

    # ---------------------------------------------------------------- build
    @classmethod
    def from_balls(cls, balls, cutoff, venue_level=None, cfg=None, lam=None, mu=None,
                   fit_weights=True):
        cfg = {**DEFAULTS, **(cfg or {})}
        raw, raw_level = balls, venue_level
        half_life = cfg["half_life_years"]
        if cfg.get("era_years"):
            balls = with_eras(balls, cutoff, cfg["era_years"])
            if venue_level is not None:
                base = balls.drop_duplicates("venue").set_index("venue")["venue_base"]
                venue_level = base.map(venue_level)
            half_life = None  # each period stands on its own
        prof = V.venue_profiles(balls, cutoff, venue_level, half_life,
                                cfg["venue_min_balls"], blocks=("bowl_type", "bat_hand"))
        # periods with no typed bowlers (early seasons) carry no character
        typed = prof.filter(like="imp_").abs().sum(axis=1) > 0
        if not typed.all():
            attrs = prof.attrs
            prof = prof[typed]
            prof.attrs = attrs
        nb = prof.attrs["n_balls"]
        char = venue_character(prof)
        labels, z, centres = character_clusters(char[list(cfg["cluster_traits"])], nb,
                                                cfg["n_clusters"], cfg["cluster_min_balls"])
        summary = describe_clusters(z, labels, nb)
        cells = cluster_cells(prof, labels, nb)
        mixes = {r: type_mix(balls, r) for r in ROLES}
        pv = {r: _player_venue(balls, r) for r in ROLES}
        ov = {r: pv[r].groupby(level="player")[["Balls", "Impact"]].sum() for r in ROLES}
        calibration = None
        if lam is None or mu is None:
            if fit_weights:
                split = pd.Timestamp(cutoff) - pd.Timedelta(days=int(365.25 * cfg["calibration_years"]))
                calibration = calibrate(raw, split, raw_level, cfg)
                lam = lam or {r: calibration[r]["lambda"] for r in ROLES}
                mu = mu or {r: calibration[r]["mu"] for r in ROLES}
            else:
                lam = lam or {r: 1.0 for r in ROLES}
                mu = mu or {r: 1.0 for r in ROLES}
        m = cls(str(pd.Timestamp(cutoff).date()), cfg, prof, char, labels, z, centres, summary,
                cells, mixes, pv, ov, lam, mu, calibration)
        m.current = {}
        if cfg.get("era_years"):
            known = balls[balls["venue"].isin(labels.index)]
            latest = known.sort_values("era").drop_duplicates("venue_base")
            m.current = dict(zip(latest["venue_base"], latest["venue"]))
        return m

    @classmethod
    def build(cls, cape_df, cutoff, cfg=None, verbose=True, **kw):
        """One CAPE fit on matches before `cutoff` (~2 min), then the model."""
        snap = build_snapshot(cape_df, cutoff, verbose=verbose)
        return cls.from_balls(snap.balls, snap.cutoff, snap.venue_level, cfg, **kw)

    # ---------------------------------------------------------------- query
    def key(self, venue):
        """Label key for a ground: an exact key, or the ground's latest
        profiled period when the model is built per period."""
        if venue in self.labels.index:
            return venue
        cur = getattr(self, "current", None) or {}
        return cur.get(venue)

    def periods(self, venue):
        """Every period of a ground with its cluster (per-period models)."""
        idx = [k for k in self.labels.index if k == venue or k.startswith(venue + " [")]
        return self.labels.loc[idx].join(self.character)

    def cluster_of(self, venue):
        k = self.key(venue)
        return None if k is None else self.labels["cluster"].get(k)

    def similar_venues(self, venue, top=10, min_balls=5000):
        """Grounds closest in character (same cluster first, then distance)."""
        nb = self.profile.attrs["n_balls"]
        venue = self.key(venue)
        d = np.sqrt(((self.z - self.z.loc[venue]) ** 2).sum(axis=1)).drop(venue)
        d = d[nb.reindex(d.index).fillna(0) >= min_balls]
        same = self.labels["cluster"].reindex(d.index) == self.cluster_of(venue)
        out = pd.DataFrame({"distance": d, "same_cluster": same})
        return out.sort_values(["same_cluster", "distance"], ascending=[False, True]).head(top)

    def table(self, role, venues=None, players=None, min_balls=1):
        """score for every (player, venue): long format with its parts."""
        venues = list(self.current_keys() if venues is None else venues)
        ov = self.overall[role]
        ov = ov[ov["Balls"] >= min_balls]
        if players is not None:
            ov = ov[ov.index.isin(set(players))]
        players = ov.index.to_numpy()
        overall = (ov["Impact"] / (ov["Balls"] + self.cfg["shrink_balls"])).to_numpy()
        lam = float(self.lam.get(role, 1.0))
        mu = float(self.mu.get(role, 1.0))
        pv = self.player_venue[role]
        pv = pv[pv.index.get_level_values("player").isin(set(players))].reset_index()
        pv["cluster"] = pv["venue"].map(self.labels["cluster"])
        pv = pv.dropna(subset=["cluster"])
        base = dict(zip(players, overall))
        pv["te"] = type_effect(self.mixes[role], self.cells, pv["player"], pv["cluster"])
        pv["resid"] = pv["Impact"] - pv["Balls"] * (pv["player"].map(base) + lam * pv["te"])
        per = pv.groupby(["player", "cluster"])[["resid", "Balls"]].sum()

        out = []
        for v in venues:
            c = self.cluster_of(v)
            if c is None:
                continue
            te = type_effect(self.mixes[role], self.cells, players, [c] * len(players))
            r = per.xs(c, level="cluster") if c in per.index.get_level_values("cluster") else None
            res = r.reindex(players) if r is not None else pd.DataFrame(index=players, columns=["resid", "Balls"])
            resid = res["resid"].fillna(0.0).to_numpy(float)
            nb = res["Balls"].fillna(0.0).to_numpy(float)
            personal = mu * resid / (nb + self.cfg["kappa"])
            score = overall + lam * te + personal
            out.append(pd.DataFrame({"player": players, "venue": v, "period": self.key(v), "cluster": c,
                                     "score": score, "overall": overall,
                                     "type_effect": lam * te, "personal": personal,
                                     "balls_in_cluster": nb, "career_balls": ov["Balls"].to_numpy()}))
        cols = ["player", "venue", "period", "cluster", "score", "overall", "type_effect", "personal",
                "balls_in_cluster", "career_balls"]
        t = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)
        t["score_vs_overall"] = t["score"] - t["overall"]
        return t

    def current_keys(self):
        """One key per ground: its latest period, or the ground itself."""
        cur = getattr(self, "current", None)
        return list(cur.keys()) if cur else list(self.labels.index)

    def score(self, player, venue, role):
        t = self.table(role, [venue], [player])
        return t.iloc[0].to_dict() if len(t) else None

    def leaderboard(self, venue, role, top=20, players=None, min_balls=300, by="score"):
        """Best players for a venue. by="score" ranks on the full venue score;
        by="score_vs_overall" ranks on who gains most from this kind of ground."""
        t = self.table(role, [venue], players, min_balls=min_balls)
        return t.sort_values(by, ascending=False).head(top).reset_index(drop=True)

    # ---------------------------------------------------------------- io
    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, f"venue_model_{self.cutoff}.pkl"), "wb") as f:
            pickle.dump(self, f)
        self.clusters_summary.to_csv(os.path.join(directory, f"venue_clusters_{self.cutoff}.csv"))
        self.labels.join(self.character.round(4)).to_csv(
            os.path.join(directory, f"venue_character_{self.cutoff}.csv"))

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# Calibration and the leak-free check
# ---------------------------------------------------------------------------

def evaluate(balls, split, venue_level=None, cfg=None, lam=None, mu=None, min_later_balls=60):
    """Split-half test inside `balls`: build the model on balls before
    `split`, predict each (player, venue) Impact/ball after it, for pairs
    with at least `min_later_balls` later balls at a profiled ground.

    Predictors, scored by later-balls-weighted MSE relative to `overall`
    (negative = better than the player's overall Impact/ball):
      type        overall + lambda * type effect (his type in this cluster)
      personal    overall + mu * his own shrunk record in this cluster
      full        the model's score (both)

    lam / mu default to 1 (the raw components).  Also returns the least-
    squares (lambda, mu) per role, clipped to [0, 1], which calibrate uses."""
    split = pd.Timestamp(split)
    early, late = balls[balls["match_date"] < split], balls[balls["match_date"] >= split]
    m = VenueImpactModel.from_balls(early, split, venue_level, cfg,
                                    lam=lam or {r: 1.0 for r in ROLES},
                                    mu=mu or {r: 1.0 for r in ROLES})
    res = {}
    for role in ROLES:
        lv = _player_venue(late, role)
        lv = lv[lv["Balls"] >= min_later_balls].reset_index()
        lv = lv[lv["venue"].map(m.key).notna() & lv["player"].isin(m.overall[role].index)]
        if lv.empty:
            res[role] = {"pairs": 0, "lambda": 0.0, "mu": 0.0}
            continue
        rows = []
        for v, g in lv.groupby("venue"):
            t = m.table(role, [v], g["player"]).set_index("player")
            rows.append(g.set_index("player").join(t, rsuffix="_m"))
        R = pd.concat(rows)
        R["actual"] = R["Impact"] / R["Balls"]
        w = R["Balls"].to_numpy(float)
        y = (R["actual"] - R["overall"]).to_numpy()
        X = np.column_stack([R["type_effect"].to_numpy(), R["personal"].to_numpy()])
        sw = np.sqrt(w)[:, None]
        coef = np.linalg.lstsq(X * sw, y * sw[:, 0], rcond=None)[0]
        coef = np.clip(coef, 0.0, 1.0)
        base = np.average(y ** 2, weights=w)
        preds = {"type": X[:, 0], "personal": X[:, 1], "full": X.sum(1)}
        res[role] = {"pairs": len(R), "players": R.index.nunique(),
                     "lambda": float(coef[0] * m.lam[role]), "mu": float(coef[1] * m.mu[role]),
                     **{f"{k}_mse_pct": float(100 * (np.average((y - p) ** 2, weights=w) / base - 1))
                        for k, p in preds.items()}}
    return res


def calibrate(balls, split, venue_level=None, cfg=None):
    """(lambda, mu) per role from a split-half inside `balls`.  Uses only
    `balls`, so a model built for an auction is calibrated on pre-auction
    data."""
    return evaluate(balls, split, venue_level, cfg)


def trait_stability(balls, split, cutoff, start=None, min_balls=5000, cfg=None):
    """Does a ground keep its character?  Character from [start, split) vs
    [split, cutoff), correlated across grounds with >= `min_balls` in both.
    Near 0 means the trait is mostly noise at the ground level."""
    cfg = {**DEFAULTS, **(cfg or {})}
    split = pd.Timestamp(split)
    early = balls[balls["match_date"] < split]
    if start is not None:
        early = early[early["match_date"] >= pd.Timestamp(start)]
    late = balls[(balls["match_date"] >= split) & (balls["match_date"] < pd.Timestamp(cutoff))]
    out = []
    for part, cut in ((early, split), (late, cutoff)):
        prof = V.venue_profiles(part, cut, None, cfg["half_life_years"], cfg["venue_min_balls"],
                                blocks=("bowl_type", "bat_hand"))
        out.append((venue_character(prof), prof.attrs["n_balls"]))
    (a, na), (b, nb) = out
    both = [v for v in a.index.intersection(b.index) if na.get(v, 0) >= min_balls and nb.get(v, 0) >= min_balls]
    traits = [t for t in TRAITS if t != "level"]
    return pd.DataFrame({"correlation": [a.loc[both, t].corr(b.loc[both, t]) for t in traits],
                         "venues": len(both)}, index=pd.Index(traits, name="trait"))
