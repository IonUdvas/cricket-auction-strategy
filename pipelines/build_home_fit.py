"""
How a player does at grounds like each team's home, from the Cricsheet matches: the folder
venue_impact_cricsheet that input_creation_2/venue_impact.py reads.

    python -m pipelines.build_home_fit [auction ...]

For every auction, from the matches before it only:

  1  CAPE (cape/) gives every ball an Impact, without a par for the ground.
  2  A row is a ground in a 3-year band, described by how cricket is played there (FEATURES).
     Grounds with similar rows are similar grounds.
  3  The ground's own level is taken out: Impact is measured against what everybody did there in
     those years. Without this step a flat pitch makes every batter look good.
  4  rating: a player's recency-weighted Impact against that level, pulled towards an average
     player by K_RATING balls. A newcomer simply sits near the average.
  5  fit = type_fit (what his type gains there: pace, finger or wrist spin; left or right hand)
     + own_fit (his own average at similar grounds against his rating, shrunk by K_OWN balls).

The strengths in FIT were chosen on the auctions of 2018 to 2022, by how well they predict what the
same player did at the same ground until the next auction, and checked on 2023 to 2026.

Cricsheet does not say who bats which way or bowls what. That comes from STYLES (see `styles`).
Which grounds are a team's home is set in configs/home_grounds.yaml.

The auctions run side by side, as many as there are processors and memory for (GB_EACH).
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage

import cape
import cape.rae_model as rae
import data_sources as ds
from input_creation_2.seasons import AUCTION_DATES

rae._FACTOR_ORDER = [f for f in rae._FACTOR_ORDER if f[0] != "__venue__"]   # no par for the ground: Impact keeps its conditions

FOLDER = "venue_impact_cricsheet"
STYLES = f"player_styles_{ds.UPDATE}.csv"
GB_EACH = 4.5                  # memory that building one auction needs at its peak

# Rows and features
BAND_YEARS    = 3              # rows are venue x band of this many years, counted back from each cutoff
MIN_ROW_BALLS = 600            # venue-band rows with fewer top-level legal balls are not used
PRIOR_GROUND  = 300            # a row's feature is pulled toward the same ground's all-band value by this many balls
PRIOR_GLOBAL  = 300            # ...and the ground's value toward the competition-season average by this many balls
PRIOR_MATCHES = 6              # the same two priors for match-level features, in matches
MIN_BASE_GROUNDS = 4           # a competition-season is its own baseline only if it was played on at least this many grounds
USE_RELIABILITY = True         # weight each feature by its split-half reliability
N_CLUSTERS    = "auto"         # an int, or "auto" = best silhouette in K_RANGE
K_RANGE       = range(6, 17)

# Strengths, in balls (chosen on the auctions of 2018-2022, see the top of the notebook)
HALF_LIFE     = 3.0            # years; recency weight of a ball = 0.5 ** (age / HALF_LIFE)
LEVEL_PRIOR   = 300            # a ground-band's level is pulled toward the ground's, and that toward cricket's, by this many balls
SIMILAR       = 25             # own_fit pools the ground itself and the 25 most similar ground-bands
FIT = {"bat":  {"K_RATING": 500,  "K_TYPE_SIMILAR": 40000, "K_TYPE_GROUND": 20000, "K_OWN": 4000},
       "bowl": {"K_RATING": 1000, "K_TYPE_SIMILAR": 10000, "K_TYPE_GROUND": 10000, "K_OWN": 1000}}

# Which pairs to write
GROUND_YEARS  = 6              # grounds: every ground that ever hosted IPL, any with at least GROUND_BALLS of IPL or
GROUND_BALLS  = 1500           # Syed Mushtaq Ali cricket in the GROUND_YEARS before the cutoff...
EXTRA_VENUES = [               # ...plus any listed here (canonical names): every IPL home ground, so a team's
    "MA Chidambaram Stadium, Chepauk, Chennai",          # home is in the feed even before it first hosted IPL
    "Arun Jaitley Stadium, Delhi", "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam",
    "Narendra Modi Stadium, Ahmedabad", "Eden Gardens, Kolkata",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow", "Wankhede Stadium, Mumbai",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh",
    "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur",
    "Himachal Pradesh Cricket Association Stadium, Dharamsala", "M Chinnaswamy Stadium, Bengaluru",
    "Sawai Mansingh Stadium, Jaipur", "Barsapara Cricket Stadium, Guwahati",
    "Rajiv Gandhi International Stadium, Uppal, Hyderabad",
]
ACTIVE_YEARS  = 3              # players: at least one ball in this many years before the cutoff

TOP_COMPETITIONS = {"Indian Premier League", "Big Bash League", "Pakistan Super League", "Caribbean Premier League",
                    "Bangladesh Premier League", "T20 Blast", "Syed Mushtaq Ali Trophy", "CSA T20 Challenge", "Super Smash",
                    "The Hundred", "Lanka Premier League", "International League T20", "SA20", "Major League Cricket",
                    "Mzansi Super League", "T20I (full members)"}
FULL_MEMBERS = {"India", "Australia", "England", "South Africa", "New Zealand", "Pakistan", "Sri Lanka",
                "West Indies", "Bangladesh", "Afghanistan", "Ireland", "Zimbabwe"}

STYLE = {**dict.fromkeys(("RF", "RMF", "RFM", "RM"), "Right-arm Pace"), **dict.fromkeys(("LFM", "LMF", "LF", "LM"), "Left-arm Pace"),
         "OB": "Off-spin", "SLA": "Left-arm Spin", "LWS": "Left-arm Spin", "LB": "Leg-spin", "LBG": "Leg-spin"}
LEAGUE = {**dict.fromkeys(("NatWest T20 Blast", "Vitality Blast", "Vitality Blast Men"), "T20 Blast"),
          **dict.fromkeys(("HRV Cup", "HRV Twenty20"), "Super Smash"),
          **dict.fromkeys(("Ram Slam T20 Challenge", "MiWAY T20 Challenge", "Standard Bank Pro20 Series"), "CSA T20 Challenge")}


# ---------------------------------------------------------------------------
# The balls
# ---------------------------------------------------------------------------

def styles(people):
    """
    Batting hand and kind of bowling: person_id, hand, kind. From STYLES if a dataset has it, else worked out
    from the private ball-by-ball feed (the hand and the style a player has most often there) and, for
    players it does not have, from player_types_2027.csv.
    """
    ready = ds.find_file(STYLES, required=False)
    if ready:
        return pd.read_csv(ready).set_index("person_id")
    key = people.dropna(subset=["key_cricinfo"]).assign(k=lambda t: t["key_cricinfo"].astype("int64")).drop_duplicates("k").set_index("k")["person_id"]
    s = pd.read_parquet(ds.find_file("t20_bbb-updated.parquet"), columns=["p_bat", "p_bowl", "bat_hand", "bowl_style"])

    def usual(who, what):
        t = pd.DataFrame({"k": s[who], "v": what}).dropna().groupby("k")["v"].agg(lambda v: v.mode().iat[0])
        t.index = pd.Series(t.index.astype("int64")).map(key)
        return t[t.index.notna() & ~t.index.duplicated()]
    hand, kind = usual("p_bat", s["bat_hand"].map({"RHB": "Right", "LHB": "Left"})), usual("p_bowl", s["bowl_style"].map(STYLE))
    more = pd.read_csv(ds.find_file(f"player_types_{ds.UPDATE}.csv"), index_col=0)
    return pd.DataFrame({"hand": hand.combine_first(more["hand"].dropna()), "kind": kind.combine_first(more["kind"].dropna())}).rename_axis("person_id")


def load_balls(bbb):
    """The ball-by-ball tables in the column names CAPE reads."""
    x = pd.read_parquet(os.path.join(bbb, "deliveries.parquet"))
    m = pd.read_parquet(os.path.join(bbb, "matches.parquet")).set_index("match_id")
    people = pd.read_parquet(os.path.join(bbb, "people.parquet"))
    x = x.sort_values(["match_date", "match_id", "innings", "ball_seq"], kind="stable")
    name = people.dropna(subset=["unique_name"]).set_index("person_id")["unique_name"]      # one spelling per player
    comp = m["competition"].fillna("").replace(LEAGUE).where(m["team_type"] != "international", "")
    with open(os.path.join(ds.REPO_ROOT, "configs", "ground_names.yaml")) as f:
        grounds = yaml.safe_load(f)
    d = pd.DataFrame({
        "match_uid": x["match_id"], "innings": x["innings"], "over": x["over"] + 1, "ball": x["ball_in_over"],
        "batsman": x["striker_id"].map(name).fillna(x["striker"]), "batsman_id": x["striker_id"],
        "bowler": x["bowler_id"].map(name).fillna(x["bowler"]), "bowler_id": x["bowler_id"],
        "batting_team": x["batting_team"], "bowling_team": x["bowling_team"],
        "competition": x["match_id"].map(comp), "ground": x["venue"].map(grounds).fillna(x["venue"]).astype(str), "match_date": pd.to_datetime(x["match_date"]),
        "runs_off_bat": x["runs_batter"], "is_wicket": x["is_wicket"].astype(bool),
        "wide": x["is_wide"].astype(int), "dismissed_player": x["player_out"], "wickets_fallen": x["wickets_before"],
    }).reset_index(drop=True)
    style = styles(people)
    d["batsman_hand"], d["bowler_type_grp"] = d["batsman_id"].map(style["hand"]).fillna(""), d["bowler_id"].map(style["kind"]).fillna("Unknown")
    d["is_legal_ball"] = d["wide"] == 0
    d["phase"] = pd.cut(d["over"], [0, 6, 15, 1000], labels=["Powerplay", "Middle Overs", "Death Overs"]).astype(str)
    d["country"], d["year"] = "", d["match_date"].dt.year
    return d


def ball_table(df, cutoff):
    """One row per legal ball before `cutoff`, with CAPE Impact for batter and bowler (CAPE fitted on those balls only)."""
    model, T = cape.fit(df, cutoff=cutoff, verbose=False)
    d = df.loc[T.index]
    striker_out = T["wkt"].to_numpy() & (T["victim"].astype(str).to_numpy() == d["batsman"].astype(str).to_numpy())
    comp = d["competition"].astype(str).str.strip()
    full = d["batting_team"].astype(str).isin(FULL_MEMBERS) & d["bowling_team"].astype(str).isin(FULL_MEMBERS)
    comp = comp.where(comp != "", np.where(full, "T20I (full members)", "(no competition) " + d["country"].astype(str)))
    b = pd.DataFrame({
        "date": pd.to_datetime(d["match_date"]).to_numpy(), "match": d["match_uid"].astype(str).to_numpy(),
        "innings": pd.to_numeric(d["innings"], errors="coerce").to_numpy(),
        "venue": d["ground"].astype(str).to_numpy(), "phase": d["phase"].astype(str).to_numpy(),
        "competition": comp.to_numpy(),
        "batsman": d["batsman"].astype(str).to_numpy(), "bowler": d["bowler"].astype(str).to_numpy(),
        "btype": d["bowler_type_grp"].astype(str).to_numpy(), "hand": d["batsman_hand"].astype(str).to_numpy(),
        "runs": pd.to_numeric(d["runs_off_bat"], errors="coerce").fillna(0).to_numpy(),
        "wkt": T["wkt"].to_numpy(), "legal": T["legal"].to_numpy(),
        "bat_imp": (T["rae_bat"] + T["xdar"]).to_numpy() - T["cost"].to_numpy() * striker_out,
        "bowl_imp": (-T["rae_bowl"] - T["xdar"]).to_numpy() + T["cost"].to_numpy() * T["wkt"].to_numpy(),
    }, index=T.index)
    return b[b["legal"]].copy()


PHASE = {"Powerplay": "pp", "Middle Overs": "mid", "Death Overs": "death"}
KIND = {"Right-arm Pace": "pace", "Left-arm Pace": "pace", "Off-spin": "spin", "Left-arm Spin": "spin", "Leg-spin": "spin"}

def prepare(b, cutoff, years=BAND_YEARS):
    days = (pd.Timestamp(cutoff) - b["date"]).dt.days.clip(lower=1) - 1
    k = (days // int(round(365.25 * years))).astype(int)
    end = pd.Timestamp(cutoff).year - years * k
    b = b.assign(band=(end - years + 1).astype(str) + "-" + end.astype(str))
    b["row"] = b["venue"] + " [" + b["band"] + "]"
    b["season"] = b["date"].dt.year
    b["ph"] = b["phase"].map(PHASE)
    b["kind"] = b["btype"].map(KIND)
    b["side"] = b["hand"].map({"Left": "LHB", "Right": "RHB"})
    b["boundary"] = (b["runs"] >= 4).astype(float)
    b["six"] = (b["runs"] == 6).astype(float)
    b["dot"] = ((b["runs"] == 0) & ~b["wkt"]).astype(float)
    b["wkt"] = b["wkt"].astype(float)
    b["is_spin"] = b["kind"].map({"spin": 1.0, "pace": 0.0})
    b["bowl_type"] = b["btype"].map({"Right-arm Pace": "pace", "Left-arm Pace": "pace", "Off-spin": "finger spin",
                                     "Left-arm Spin": "finger spin", "Leg-spin": "wrist spin"})   # player type for type-aware scores
    # baseline group: the competition-season, unless it was played on too few grounds to separate ground from league
    cs = b["competition"] + " | " + b["season"].astype(str)
    n_grounds = b.groupby(cs)["venue"].transform("nunique")
    b["base"] = cs.where(n_grounds >= MIN_BASE_GROUNDS, "(all) | " + b["season"].astype(str))
    return b

def match_table(b):
    """One row per match at a venue: first-innings total. Add match-level columns here."""
    inn1 = b[b["innings"] == 1].groupby(["match", "row", "venue", "base"], as_index=False)["runs"].sum()
    return inn1[inn1["runs"] > 60].rename(columns={"runs": "first_innings_runs"})


# ---------------------------------------------------------------------------
# What a ground is like, and which grounds are alike
# ---------------------------------------------------------------------------

FEATURES = [
    # scoring level: how much the ground gives batters overall
    dict(name="runs_per_ball",        block="scoring",      value="runs"),
    dict(name="boundary_pct",         block="scoring",      value="boundary"),
    dict(name="six_pct",              block="scoring",      value="six"),
    dict(name="dot_pct",              block="scoring",      value="dot"),
    dict(name="wkt_per_ball",         block="scoring",      value="wkt"),
    dict(name="first_innings_runs",   block="scoring",      value="first_innings_runs", table="match"),
    # spin vs pace: does the ground favour spin over pace, whatever its scoring level
    dict(name="spin_share_{}",        block="spin_vs_pace", value="is_spin", by=["ph"]),
    dict(name="spin_minus_pace_runs_{}", block="spin_vs_pace", value="runs", by=["ph"], diff=("kind", "spin", "pace")),
    dict(name="spin_minus_pace_wkt_{}",  block="spin_vs_pace", value="wkt",  by=["ph"], diff=("kind", "spin", "pace")),
    dict(name="spin_minus_pace_impact_{}", block="spin_vs_pace", value="bowl_imp", by=["ph"], diff=("kind", "spin", "pace")),
    # new ball
    dict(name="pace_runs_pp",         block="new_ball",     value="runs",     by=["ph", "kind"], keep={"ph": "pp", "kind": "pace"}),
    dict(name="pace_wkt_pp",          block="new_ball",     value="wkt",      by=["ph", "kind"], keep={"ph": "pp", "kind": "pace"}),
    dict(name="pace_impact_pp",       block="new_ball",     value="bowl_imp", by=["ph", "kind"], keep={"ph": "pp", "kind": "pace"}),
    dict(name="dot_pp",               block="new_ball",     value="dot",      by=["ph"], keep={"ph": "pp"}),
    # death overs
    dict(name="runs_death",              block="death",        value="runs",     by=["ph"], keep={"ph": "death"}),
    dict(name="six_death",               block="death",        value="six",      by=["ph"], keep={"ph": "death"}),
    dict(name="wkt_death",               block="death",        value="wkt",      by=["ph"], keep={"ph": "death"}),
    dict(name="pace_impact_death",       block="death",        value="bowl_imp", by=["ph", "kind"], keep={"ph": "death", "kind": "pace"}),
    # batter hand
    dict(name="lhb_minus_rhb_runs_{}",   block="hand",      value="runs",    by=["ph"], diff=("side", "LHB", "RHB")),
    dict(name="lhb_minus_rhb_impact",    block="hand",      value="bat_imp", diff=("side", "LHB", "RHB")),
]
BLOCK_WEIGHTS = {}   # e.g. {"spin_vs_pace": 1.5}; blocks not listed get 1


def relative_cells(t, value, by, prior_ground=PRIOR_GROUND, prior_global=PRIOR_GLOBAL):
    """Row x cell table of the value relative to its competition-season baseline, shrunk: row -> ground -> 0."""
    x = t.dropna(subset=[*by, value]).copy()
    x[value] = x[value].astype(float)
    x["_r"] = x[value] - x.groupby(["base", *by])[value].transform("mean")
    g_ground = x.groupby(["venue", *by])["_r"].agg(["sum", "count"])
    ground = g_ground["sum"] / (g_ground["count"] + prior_global)
    g_row = x.groupby(["row", "venue", *by])["_r"].agg(["sum", "count"])
    gr = ground.reindex(g_row.index.droplevel("row")).to_numpy()
    val = (g_row["sum"] + prior_ground * gr) / (g_row["count"] + prior_ground)
    return val.droplevel("venue")

def build_features(tables, specs=FEATURES):
    cols, block_of = [], {}
    for s in specs:
        t = tables[s.get("table", "ball")]
        by = list(s.get("by", []))
        diff = s.get("diff")
        pri = dict(prior_ground=PRIOR_MATCHES, prior_global=PRIOR_MATCHES) if s.get("table", "ball") == "match" else {}
        if diff:
            col, a, bb = diff
            v = relative_cells(t, s["value"], by + [col], **pri)
            v = v.xs(a, level=col) - v.xs(bb, level=col)
        else:
            v = relative_cells(t, s["value"], by, **pri)
        for lvl, keep in s.get("keep", {}).items():   # keep one cell of a split, e.g. powerplay pace only
            v = v.xs(keep, level=lvl)
        if v.index.nlevels > 1:
            v = v.unstack(list(range(1, v.index.nlevels)))
            v.columns = [s["name"].format("_".join(c) if isinstance(c, tuple) else c) for c in v.columns]
        else:
            v = v.rename(s["name"]).to_frame()
        for c in v.columns:
            block_of[c] = s["block"]
        cols.append(v)
    f = pd.concat(cols, axis=1)
    f = f.loc[:, f.notna().mean() > 0.5]
    return f.fillna(0.0), {c: block_of[c] for c in f.columns}   # missing cell = no evidence = league average

def feature_rows(b):
    """Features for every venue-band row with enough top-level balls, plus each feature's split-half reliability."""
    top = b[b["competition"].isin(TOP_COMPETITIONS)]
    n_row = top.groupby("row").size()
    keep = n_row.index[n_row >= MIN_ROW_BALLS]
    top = top[top["row"].isin(keep)]
    feats, blocks = build_features({"ball": top, "match": match_table(top)})
    # split-half: odd vs even matches, correlated across rows, stepped up to full length (Spearman-Brown)
    odd = pd.Series(pd.util.hash_array(top["match"].to_numpy()) % 2 == 1, index=top.index)
    fa, _ = build_features({"ball": top[odd], "match": match_table(top[odd])})
    fb, _ = build_features({"ball": top[~odd], "match": match_table(top[~odd])})
    common = fa.index.intersection(fb.index)
    r = pd.Series({c: fa.loc[common, c].corr(fb.loc[common, c]) if c in fa and c in fb else 0.0 for c in feats.columns})
    reliability = (2 * r / (1 + r)).clip(lower=0).fillna(0)
    return feats, blocks, n_row, reliability


def weighted_z(f, blocks, reliability=None):
    z = (f - f.mean()) / f.std(ddof=0).replace(0, 1)
    size = pd.Series(blocks).value_counts()
    w = pd.Series({c: BLOCK_WEIGHTS.get(blocks[c], 1.0) / np.sqrt(size[blocks[c]]) for c in f.columns})
    if USE_RELIABILITY and reliability is not None:
        w = w * np.sqrt(reliability.reindex(f.columns).fillna(0))
    return z, z * w

def silhouette(x, lab):
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1)); out = []
    for i in range(len(x)):
        same = lab == lab[i]
        if same.sum() < 2: out.append(0.0); continue
        a = d[i, same].sum() / (same.sum() - 1)
        b = min(d[i, lab == c].mean() for c in np.unique(lab) if c != lab[i])
        out.append((b - a) / max(a, b))
    return float(np.mean(out))

def cluster_rows(f, blocks, reliability=None, k=N_CLUSTERS, verbose=False):
    z, x = weighted_z(f, blocks, reliability)
    L = linkage(x.to_numpy(), "ward")
    sil = pd.Series({kk: silhouette(x.to_numpy(), fcluster(L, kk, "maxclust")) for kk in K_RANGE})
    k = int(sil.idxmax()) if k == "auto" else int(k)
    if verbose:
        print("silhouette by k:", sil.round(3).to_dict(), "-> k =", k)
    return pd.Series(fcluster(L, k, "maxclust"), index=f.index, name="cluster"), z


def pool_cluster(clusters):
    lab = clusters.to_numpy()
    return (lab[:, None] == lab[None]).astype(float)

def pool_knn(X, k=50):
    d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    A = np.zeros_like(d)
    for i in range(len(d)):
        idx = np.argsort(d[i])[:k]
        h = max(d[i, idx[-1]], 1e-9)
        A[i, idx] = np.exp(-2 * (d[i, idx] / h) ** 2)
    return A

def current_row_idx(venue, rows):
    cand = [r for r in rows if r.rsplit(" [", 1)[0] == venue]
    return rows.get_loc(max(cand, key=lambda r: r.rsplit("[", 1)[1])) if cand else -1


# ---------------------------------------------------------------------------
# Rating and fit
# ---------------------------------------------------------------------------

def recency(b, cutoff, half_life=HALF_LIFE):
    return 0.5 ** (((pd.Timestamp(cutoff) - b["date"]).dt.days / 365.25) / half_life)

def against_level(b, w, imp):
    """Impact minus what everybody did in the same ground-band."""
    x = pd.DataFrame({"row": b["row"].to_numpy(), "venue": b["venue"].to_numpy(), "w": w, "wi": w * b[imp].to_numpy()})
    everywhere = x["wi"].sum() / x["w"].sum()
    g = x.groupby("venue")[["wi", "w"]].sum()
    ground = (g["wi"] + LEVEL_PRIOR * everywhere) / (g["w"] + LEVEL_PRIOR)
    r = x.groupby(["row", "venue"])[["wi", "w"]].sum()
    level = (r["wi"] + LEVEL_PRIOR * ground.reindex(r.index.get_level_values("venue")).to_numpy()) / (r["w"] + LEVEL_PRIOR)
    return b[imp].to_numpy() - level.droplevel("venue").reindex(b["row"]).to_numpy()

def rate(b, rows, target, pools, cutoff, role):
    """One row per active player and target ground (`target` = positions in `rows`)."""
    who, imp, kind = ("batsman", "bat_imp", "side") if role == "bat" else ("bowler", "bowl_imp", "bowl_type")
    k = FIT[role]
    w = recency(b, cutoff).to_numpy()
    x = pd.DataFrame({"player": b[who].to_numpy(), "r": rows.get_indexer(b["row"]), "w": w,
                      "wi": w * against_level(b, w, imp), "type": b[kind].to_numpy(), "date": b["date"].to_numpy()})
    all_ = x.groupby("player").agg(w=("w", "sum"), wi=("wi", "sum"), balls=("w", "size"), last=("date", "max"))
    all_ = all_[all_["last"] >= pd.Timestamp(cutoff) - pd.DateOffset(years=ACTIVE_YEARS)]
    P = all_.index
    typed = x.dropna(subset=["type"])
    ptype = typed.groupby("player")["type"].agg(lambda s: s.mode().iat[0]).reindex(P)

    # what each type gains at the target ground, backed by its cluster
    y = x[x["r"] >= 0]
    yt = y.dropna(subset=["type"])
    T = pd.Index(sorted(yt["type"].unique()))
    by_type = lambda v: sparse.csr_matrix((v, (T.get_indexer(yt["type"]), yt["r"].to_numpy())), shape=(len(T), len(rows))).toarray()
    TW, TWI = by_type(yt["w"].to_numpy()), by_type(yt["wi"].to_numpy())
    g = typed.groupby("type")[["wi", "w"]].sum()
    usual = (g["wi"] / g["w"]).reindex(T).to_numpy()[:, None]
    def gain(A):
        tw = TW @ A
        return tw, TWI @ A - usual * tw
    (cw, cg), (sw, sg) = gain(pools["cluster"][target].T), gain(pools["same"][target].T)
    similar = cg / (cw + k["K_TYPE_SIMILAR"])
    by_t = (sg + k["K_TYPE_GROUND"] * similar) / (sw + k["K_TYPE_GROUND"])
    ti = T.get_indexer(ptype.fillna(""))
    type_fit = np.where((ti >= 0)[:, None], by_t[np.maximum(ti, 0)], 0.0)

    # his own average at the ground and the ones like it
    A = pools["own"][target].T
    pi = P.get_indexer(y["player"]); ok = pi >= 0
    mat = lambda v: sparse.csr_matrix((v[ok], (pi[ok], y["r"].to_numpy()[ok])), shape=(len(P), len(rows)))
    ow, owi = np.asarray(mat(y["w"].to_numpy()) @ A), np.asarray(mat(y["wi"].to_numpy()) @ A)
    near = np.asarray(mat(np.ones(len(y))) @ (A > 0))
    W = all_["w"].to_numpy()[:, None]
    mean = all_["wi"].to_numpy()[:, None] / W
    own_fit = (owi - ow * (mean + type_fit)) / (ow + k["K_OWN"])

    n, m = len(P), len(target)
    return pd.DataFrame({
        "role": role, "player": np.repeat(P.to_numpy(), m),
        "venue": np.tile([rows[i].rsplit(" [", 1)[0] for i in target], n),
        "venue_band": np.tile([rows[i].rsplit("[", 1)[1][:-1] for i in target], n),
        "type": np.repeat(ptype.to_numpy(), m),
        "rating": np.repeat((mean * W / (W + k["K_RATING"])).ravel(), m),
        "fit": (type_fit + own_fit).ravel(), "type_fit": type_fit.ravel(), "own_fit": own_fit.ravel(),
        "career_balls": np.repeat(all_["balls"].to_numpy(), m), "balls_similar": near.ravel().round().astype(int)})


def venues_for(b, cutoff):
    lo = pd.Timestamp(cutoff) - pd.DateOffset(years=GROUND_YEARS)
    ipl = b.loc[b["competition"] == "Indian Premier League", "venue"].unique()
    home = b[(b["date"] >= lo) & b["competition"].isin(["Indian Premier League", "Syed Mushtaq Ali Trophy"])].groupby("venue").size()
    return sorted(set(ipl) | set(home.index[home >= GROUND_BALLS]) | set(EXTRA_VENUES))

def snapshot(year, cutoff):
    b = prepare(ball_table(df, cutoff), cutoff)
    feats, blocks, n_row, rel = feature_rows(b)
    clusters, _ = cluster_rows(feats, blocks, rel)
    rows = feats.index
    ground = np.array([r.rsplit(" [", 1)[0] for r in rows])
    same = (ground[:, None] == ground[None]).astype(float)
    pools = {"cluster": pool_cluster(clusters), "same": same,
             "own": np.maximum(same, pool_knn(weighted_z(feats, blocks, rel)[1].to_numpy(), SIMILAR))}
    target = [i for i in (current_row_idx(v, rows) for v in venues_for(b, cutoff)) if i >= 0]
    t = pd.concat([rate(b, rows, target, pools, cutoff, role) for role in ("bat", "bowl")], ignore_index=True)
    t.insert(0, "cutoff", cutoff); t.insert(0, "auction_year", year)
    vr = feats.join(clusters).reset_index(names="row")
    vr.insert(0, "cutoff", cutoff); vr.insert(0, "auction_year", year)
    print(f"{year} ({cutoff}): {len(rows)} ground-bands, {clusters.nunique()} clusters, {len(target)} grounds, "
          f"{t.player.nunique()} players, {len(t):,} rows")
    return t, vr


def match_lines(df):
    """One line per player and match date: what venue_impact.py matches the names to person ids with. Identity only, all dates."""
    d = df[pd.to_numeric(df["innings"], errors="coerce").fillna(1) <= 2]
    legal = d["is_legal_ball"].astype(bool).astype(int); runs = pd.to_numeric(d["runs_off_bat"], errors="coerce").fillna(0)
    wkt = d["is_wicket"].astype(bool).astype(int); date = pd.to_datetime(d["match_date"]).dt.normalize()
    bat = pd.DataFrame({"player": d["batsman"].astype(str), "date": date, "runs": runs, "faced": legal, "bowled": 0, "conceded": 0, "wkts": 0})
    bowl = pd.DataFrame({"player": d["bowler"].astype(str), "date": date, "runs": 0, "faced": 0, "bowled": legal, "conceded": runs, "wkts": wkt})
    return pd.concat([bat, bowl]).groupby(["player", "date"], as_index=False)[["runs", "faced", "bowled", "conceded", "wkts"]].sum()


def _one(job):
    return snapshot(*job)


def side_by_side():
    """How many auctions at a time: one per processor, as far as the free memory goes (GB_EACH)."""
    try:
        with open("/proc/meminfo") as f:
            free = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1e6
    except (OSError, StopIteration):
        free = float("inf")
    return max(1, min(os.cpu_count() or 1, int(free // GB_EACH)))


def build(bbb, years=None, at_a_time=None):
    """(player_venue_impact, venue_rows, cape_match_lines)."""
    global df
    df = load_balls(bbb)
    jobs = [(y, d) for y, d in AUCTION_DATES.items() if y in (years or AUCTION_DATES)]
    n = min(at_a_time or side_by_side(), len(jobs))
    if n > 1:                                        # the processes share the table of balls, newest and longest auctions first
        with ProcessPoolExecutor(n, mp_context=get_context("fork")) as pool:      # stops with an error if the system ends one of them
            done = list(pool.map(_one, jobs[::-1]))[::-1]
    else:
        done = [_one(j) for j in jobs]
    impact, rows = (pd.concat(t, ignore_index=True) for t in zip(*done))
    num = impact.select_dtypes("number").columns.difference(["auction_year", "career_balls", "balls_similar"])
    impact[num] = impact[num].astype("float32")
    return impact, rows, match_lines(df)


def main():
    began = time.time()
    tables = build(ds.bbb_dir(), [int(y) for y in sys.argv[1:]])
    folder = ds.output_dir(FOLDER)
    for name, t in zip(("venue_rows", "cape_match_lines", "player_venue_impact"), (tables[1], tables[2], tables[0])):      # the file that marks the folder as complete comes last
        t.to_parquet(os.path.join(folder, f"{name}.parquet"), index=False)
    with open(os.path.join(folder, "manifest.json"), "w") as f:
        json.dump({"cutoffs": {y: str(d) for y, d in AUCTION_DATES.items()}, "settings": FIT, "similar": SIMILAR, "level_prior": LEVEL_PRIOR, "band_years": BAND_YEARS,
                   "half_life": HALF_LIFE, "min_row_balls": MIN_ROW_BALLS}, f, indent=1)
    print(f"{len(tables[0]):,} rows of player and ground written to {folder}, {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
