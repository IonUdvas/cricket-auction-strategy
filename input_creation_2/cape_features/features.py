"""
CAPE features for the auction training frame.

Three groups, each switchable in configs/default.yaml under data.cape:

player ratings (player block)
    cape_<role>_<window>_{balls, rae_pb, impact_pb, impact}, role bat/bowl,
    window career/recent.  RAE and Impact as of the auction date.

home-venue fit (player block; varies by team)
    cape_<role>_venue_fit            similarity-weighted Impact/ball at this
                                     team's home ground(s), shrunk to overall
    cape_<role>_venue_fit_vs_overall the same minus his overall Impact/ball
    cape_<role>_venue_eff_balls      similarity-weighted balls behind it

substitutes (auction state and team state; vary by lot and team)
    auction state:
    cape_<role>_subs_total           close substitutes in this auction's pool
    cape_<role>_subs_remaining       ... still to come after this lot
    cape_<role>_subs_sold_before     ... already sold earlier in the auction
    cape_<role>_best_sub_gap         best remaining substitute's quality minus
                                     his (> 0: a better one is still to come)
    cape_<role>_rank_in_remaining    share of remaining substitutes he beats
    team state:
    cape_<role>_subs_bought_by_team  close substitutes THIS team already bought

Every group carries an explicit *_is_missing flag and the column set never
depends on the data (train and val must present the same block).

Leakage
-------
Every number comes from a CAPE fit on matches strictly before the row's
auction date (snapshots.py), including the venue profiles, the similarity,
the style space and the substitute threshold.  Home grounds are the nominal
ones known at the auction (configs/home_grounds.yaml).  The substitute
counts read earlier lots' outcomes (sold or not, to whom) the same way the
existing team and auction state does: known in a live auction, teacher-forced
in a replay.  The whole auction list is public before it starts, so
subs_total and the order-free parts are pre-auction facts.
"""

from __future__ import annotations

import hashlib
import os
import pickle

import numpy as np
import pandas as pd
import yaml

from input_creation_2.cape_features import players as P
from input_creation_2.cape_features import venues as V
from input_creation_2.cape_features.snapshots import _norm, build_snapshot

ROLES = ("bat", "bowl")
WINDOWS = ("career", "recent")
RATING_STATS = ("balls", "rae_pb", "impact_pb", "impact")

DEFAULTS = {
    "enabled": False,
    "player_ratings": True,
    "venue_fit": True,
    "substitutes": True,
    "recent_years": 3,
    "shrink_balls": 100,
    "half_life_years": 3,
    "venue_min_balls": 2000,
    # Chosen by venues.venue_transfer_check on t20-men.parquet (split
    # 2022-01-01): with less shrinkage the similarity-pooled venue form
    # predicted later venue form WORSE than overall form.
    "venue_fit_kappa": 3000,
    # How a player's Impact is pooled across venues for a venue score:
    # "kernel" = similarity-weighted over every venue, "cluster" = over the
    # venues in the same hierarchical (Ward) venue cluster.
    "venue_pooling": "kernel",
    "venue_n_clusters": 8,
    # Describe venues by how they treat each batter / bowler archetype (the
    # style clusters), on top of bowler type x phase and batter hand x phase.
    "venue_player_groups": True,
    "profile_min_balls": 120,
    "n_clusters": 8,
    "substitute_quantile": 0.10,
    "competitions": None,
    "cache_dir": None,
    "home_grounds": None,
}


def cape_config(cfg: dict | None) -> dict:
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (cfg or {}).items() if v is not None or k in ("competitions",)})
    return out


# ---------------------------------------------------------------------------
# Column contract
# ---------------------------------------------------------------------------

def feature_columns(cfg: dict) -> dict:
    """{block: [columns]} for the enabled groups.  Fixed by config alone."""
    player, auction, team = [], [], []
    if cfg["player_ratings"]:
        player += [f"cape_{r}_{w}_{s}" for r in ROLES for w in WINDOWS for s in RATING_STATS]
        player += ["cape_is_missing"]
    if cfg["venue_fit"]:
        player += [f"cape_{r}_{s}" for r in ROLES
                   for s in ("venue_fit", "venue_fit_vs_overall", "venue_eff_balls")]
        player += ["cape_venue_is_missing"]
    if cfg["substitutes"]:
        for r in ROLES:
            auction += [f"cape_{r}_{s}" for s in ("subs_total", "subs_remaining", "subs_sold_before",
                                                  "best_sub_gap", "rank_in_remaining", "subs_is_missing")]
            team += [f"cape_{r}_subs_bought_by_team"]
    return {"player": player, "auction_state": auction, "team_state": team}


# ---------------------------------------------------------------------------
# Home grounds
# ---------------------------------------------------------------------------

def load_home_grounds(path: str | None = None) -> dict:
    if path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, "..", "..", "configs", "home_grounds.yaml")
    with open(path) as f:
        return yaml.safe_load(f) or {}


def home_weights(table: dict, team: str, season: int, venues, n_balls=None) -> dict:
    """{venue key: share} for one team and season; {} when unresolved."""
    spells = table.get(team) or []
    for sp in spells:
        if int(sp.get("from", 0)) <= int(season) <= int(sp.get("to", 9999)):
            out = {}
            for pattern, w in (sp.get("grounds") or {}).items():
                v = V.resolve_venue([p.strip() for p in str(pattern).split("|")], venues, n_balls)
                if v is not None:
                    out[v] = out.get(v, 0.0) + float(w)
            tot = sum(out.values())
            return {k: v / tot for k, v in out.items()} if tot > 0 else {}
    return {}


# ---------------------------------------------------------------------------
# Per-auction context (one CAPE fit each)
# ---------------------------------------------------------------------------

class AuctionContext:
    """Everything the features need for one auction date, from one fit."""

    def __init__(self, snapshot, cfg):
        self.cfg = dict(cfg)
        self.cutoff = snapshot.cutoff
        self.ratings = P.rating_table(snapshot, cfg["shrink_balls"])
        balls = snapshot.balls
        self.venue_balls = balls[balls["legal"]].groupby("venue").size()
        self.player_venue = {"bat": snapshot.bat_ground, "bowl": snapshot.bowl_ground}
        self.player_overall = {"bat": snapshot.bat, "bowl": snapshot.bowl}

        # Player archetypes first: the venue profile describes how a venue
        # treats each archetype (e.g. left-handed openers, pinch hitters,
        # death-overs left-arm pace), so the groups have to exist before it.
        self.profiles, self.z, self.threshold = {}, {}, {}
        rng = np.random.default_rng(0)
        for role in ROLES:
            prof = P.style_profiles(balls, snapshot.cutoff, role, cfg["profile_min_balls"],
                                    cfg["shrink_balls"], cfg["half_life_years"])
            clusters = P.cluster_players(prof, cfg["n_clusters"])
            self.profiles[role] = prof.join(clusters)
            self.z[role] = P.standardised_style(prof)
            sample = prof.index if len(prof) <= 1500 else pd.Index(
                rng.choice(prof.index.to_numpy(), 1500, replace=False))
            self.threshold[role] = P.close_substitute_threshold(
                P.style_distance(prof, sample, self.z[role]), cfg["substitute_quantile"])

        groups = cfg["venue_player_groups"]
        self.venue_profile = V.venue_profiles(
            balls, snapshot.cutoff, snapshot.venue_level, cfg["half_life_years"],
            cfg["venue_min_balls"],
            batter_groups=self.profiles["bat"]["cluster"] if groups else None,
            bowler_groups=self.profiles["bowl"]["cluster"] if groups else None)
        self.venue_sim = V.pooling_similarity(self.venue_profile, cfg["venue_pooling"],
                                              cfg["venue_n_clusters"])
        self.venue_cluster = V.venue_clusters(self.venue_profile, cfg["venue_n_clusters"])[0]
        self.info = dict(snapshot.info)

    def venue_scores(self, role: str, venues=None, players=None, kappa=None, prior_balls=None):
        """The player x venue Impact score table for one role (see
        venues.player_venue_scores), optionally restricted to `players`."""
        pv, ov = self.player_venue[role], self.player_overall[role]
        if players is not None:
            keep = set(players)
            pv = pv[pv.index.get_level_values("player").isin(keep)]
            ov = ov[ov.index.isin(keep)]
        return V.player_venue_scores(pv, ov, self.venue_sim, venues,
                                     kappa if kappa is not None else self.cfg["venue_fit_kappa"],
                                     prior_balls if prior_balls is not None else self.cfg["shrink_balls"])


def _cache_key(cape_df, cutoff, cfg) -> str:
    keys = ("recent_years", "shrink_balls", "half_life_years", "venue_min_balls",
            "profile_min_balls", "n_clusters", "substitute_quantile", "competitions",
            "venue_pooling", "venue_n_clusters", "venue_player_groups")
    h = hashlib.sha1(repr((len(cape_df), str(cape_df["match_date"].max()), cutoff,
                           {k: cfg.get(k) for k in keys})).encode()).hexdigest()[:12]
    return f"cape_{cutoff}_{h}.pkl"


def auction_context(cape_df, auction_date, cfg, verbose=True) -> AuctionContext:
    cutoff = str(pd.Timestamp(auction_date).date())
    cache_dir = cfg.get("cache_dir")
    path = os.path.join(cache_dir, _cache_key(cape_df, cutoff, cfg)) if cache_dir else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    if verbose:
        print(f"  CAPE fit on matches before {cutoff} ...", flush=True)
    snap = build_snapshot(cape_df, cutoff, recent_years=cfg["recent_years"],
                          half_life_years=cfg["half_life_years"],
                          competitions=cfg["competitions"])
    ctx = AuctionContext(snap, cfg)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(ctx, f)
    if verbose:
        print(f"    {ctx.info.get('n_legal_balls', 0):,} balls, fit "
              f"{ctx.info.get('fit_seconds', 0):.0f}s, {len(ctx.venue_profile)} venues profiled, "
              f"{len(ctx.profiles['bat'])} batters / {len(ctx.profiles['bowl'])} bowlers profiled")
    return ctx


# ---------------------------------------------------------------------------
# Feature blocks
# ---------------------------------------------------------------------------

def _ratings_block(rows, names, ctx) -> pd.DataFrame:
    cols = [f"{r}_{w}_{s}" for r in ROLES for w in WINDOWS for s in RATING_STATS]
    R = ctx.ratings.reindex(names.to_numpy())[cols]
    out = pd.DataFrame(R.to_numpy(), index=rows.index, columns=["cape_" + c for c in cols])
    miss = R.isna().all(axis=1).to_numpy()
    out = out.fillna(0.0)
    out["cape_is_missing"] = miss.astype(float)
    return out


def _venue_block(rows, names, ctx, cfg, homes) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=rows.index, columns=[
        f"cape_{r}_{s}" for r in ROLES for s in ("venue_fit", "venue_fit_vs_overall", "venue_eff_balls")])
    missing = np.ones(len(rows), dtype=float)
    pool = set(names.dropna())
    for (team, season), idx in rows.groupby(["team", "auction_year"]).groups.items():
        home = home_weights(homes, team, season, ctx.venue_balls.index, ctx.venue_balls)
        if not home:
            continue
        pos = rows.index.get_indexer(idx)
        nm = names.iloc[pos]
        any_role = np.zeros(len(pos), dtype=bool)
        for role in ROLES:
            pv = ctx.player_venue[role]
            pv = pv[pv.index.get_level_values("player").isin(pool)]
            ov = ctx.player_overall[role]
            ov = ov[ov.index.isin(pool)]
            if ov.empty:
                continue
            fit = V.venue_fit(pv, ov, ctx.venue_sim, home, cfg["venue_fit_kappa"],
                              prior_balls=cfg["shrink_balls"])
            f = fit.reindex(nm.to_numpy())
            has = f["fit"].notna().to_numpy()
            any_role |= has
            out.iloc[pos, out.columns.get_loc(f"cape_{role}_venue_fit")] = f["fit"].fillna(0.0).to_numpy()
            out.iloc[pos, out.columns.get_loc(f"cape_{role}_venue_fit_vs_overall")] = (
                f["fit_minus_overall"].fillna(0.0).to_numpy())
            out.iloc[pos, out.columns.get_loc(f"cape_{role}_venue_eff_balls")] = (
                f["eff_balls"].fillna(0.0).to_numpy())
        missing[pos] = (~any_role).astype(float)
    out["cape_venue_is_missing"] = missing
    return out


def _lot_table(rows: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    """One row per player in this auction: lot order, sold flag, buyer."""
    f = rows.assign(_name=names.to_numpy())
    lots = f.groupby("playerId").agg(order=("auction_order", "min"), name=("_name", "first"))
    if "winner" in f.columns:
        win = f[f["winner"].fillna(False).astype(bool)].groupby("playerId")["team"].first()
    else:
        win = pd.Series(dtype=object)
    lots["buyer"] = win.reindex(lots.index)
    lots["sold"] = lots["buyer"].notna()
    return lots


def _substitute_block(rows, names, ctx) -> pd.DataFrame:
    stats = ("subs_total", "subs_remaining", "subs_sold_before", "best_sub_gap",
             "rank_in_remaining", "subs_is_missing", "subs_bought_by_team")
    out = pd.DataFrame(0.0, index=rows.index, columns=[f"cape_{r}_{s}" for r in ROLES for s in stats])
    for _, yr in rows.groupby("auction_year").groups.items():
        sub_rows = rows.loc[yr]
        lots = _lot_table(sub_rows, names.loc[yr])
        for role in ROLES:
            prof, z, thr = ctx.profiles[role], ctx.z[role], ctx.threshold[role]
            known = lots[lots["name"].isin(prof.index)]
            d = P.style_distance(prof, known["name"].unique(), z) if len(known) else None
            per_player = {}
            for pid, lot in lots.iterrows():
                nm = lot["name"]
                if d is None or nm not in d.index:
                    continue
                close = d[nm]
                close = close[(close <= thr) & (close.index != nm)].index
                others = known[known["name"].isin(close) & (known.index != pid)]
                q_self = float(prof.loc[nm, "quality"])
                later = others[others["order"] > lot["order"]]
                before = others[others["order"] < lot["order"]]
                q_later = prof.loc[later["name"], "quality"].to_numpy(float)
                per_player[pid] = {
                    "subs_total": float(len(others)),
                    "subs_remaining": float(len(later)),
                    "subs_sold_before": float(before["sold"].sum()),
                    "best_sub_gap": float(q_later.max() - q_self) if len(q_later) else 0.0,
                    "rank_in_remaining": float((q_later < q_self).mean()) if len(q_later) else 1.0,
                    "buyers_before": before.loc[before["sold"], "buyer"].value_counts().to_dict(),
                }
            for i in sub_rows.index:
                pid = sub_rows.at[i, "playerId"]
                rec = per_player.get(pid)
                p = f"cape_{role}_"
                if rec is None:
                    out.at[i, p + "subs_is_missing"] = 1.0
                    continue
                for k in ("subs_total", "subs_remaining", "subs_sold_before", "best_sub_gap",
                          "rank_in_remaining"):
                    out.at[i, p + k] = rec[k]
                out.at[i, p + "subs_bought_by_team"] = float(
                    rec["buyers_before"].get(sub_rows.at[i, "team"], 0))
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def resolve_names(frame: pd.DataFrame, person_by_player: dict | None,
                  name_by_person: dict | None, cape_names=None) -> tuple[pd.Series, dict]:
    """CAPE name per row: playerId -> Cricsheet person_id -> CAPE name (the
    identity bridge), falling back to an exact case-insensitive match of the
    roster name when the bridge has no answer.  Returns (names, report)."""
    person_by_player = person_by_player or {}
    name_by_person = name_by_person or {}
    lower = {}
    if cape_names is not None:
        for n in cape_names:
            lower.setdefault(_norm(n), n)
    via_bridge, via_name = {}, {}
    for pid, nm in frame[["playerId", "playerName"]].drop_duplicates("playerId").itertuples(index=False):
        person = person_by_player.get(pid)
        if person is not None and name_by_person.get(person):
            via_bridge[pid] = name_by_person[person]
        elif nm is not None and _norm(nm) in lower:
            via_name[pid] = lower[_norm(nm)]
    m = {**via_name, **via_bridge}
    names = frame["playerId"].map(m)
    n_ids = frame["playerId"].nunique()
    report = {"players": n_ids, "via_bridge": len(via_bridge), "via_name": len(via_name),
              "unmatched": n_ids - len(m),
              "unmatched_names": sorted(set(frame.loc[names.isna(), "playerName"].astype(str)))}
    return names, report


def build_cape_features(frame: pd.DataFrame, cape_df: pd.DataFrame, cfg: dict | None = None,
                        person_by_player: dict | None = None, name_by_person: dict | None = None,
                        verbose: bool = True):
    """Return (feature_frame aligned to `frame`, {block: columns}, report)."""
    cfg = cape_config(cfg)
    cols = feature_columns(cfg)
    homes = load_home_grounds(cfg.get("home_grounds"))
    names, report = resolve_names(frame, person_by_player, name_by_person,
                                  cape_names=pd.unique(pd.concat([cape_df["batsman"], cape_df["bowler"]])))
    if verbose:
        print(f"  CAPE identity: {report['players']} players, {report['via_bridge']} by match-line "
              f"bridge, {report['via_name']} by exact name, {report['unmatched']} unmatched")

    parts = []
    for date, idx in frame.groupby("auction_date").groups.items():
        rows = frame.loc[idx]
        nm = names.loc[idx]
        ctx = auction_context(cape_df, date, cfg, verbose)
        blocks = []
        if cfg["player_ratings"]:
            blocks.append(_ratings_block(rows, nm, ctx))
        if cfg["venue_fit"]:
            blocks.append(_venue_block(rows, nm, ctx, cfg, homes))
        if cfg["substitutes"]:
            blocks.append(_substitute_block(rows, nm, ctx))
        parts.append(pd.concat(blocks, axis=1) if blocks else pd.DataFrame(index=idx))
    out = pd.concat(parts).reindex(frame.index)
    wanted = cols["player"] + cols["auction_state"] + cols["team_state"]
    out = out.reindex(columns=wanted).fillna(0.0).astype("float32")
    report["names"] = names
    return out, cols, report
