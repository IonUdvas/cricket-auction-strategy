"""
Home-venue Impact features, read from the venue-impact feed notebook's output.

The feed notebook (kept outside this repo, attached on Kaggle as a notebook
data source) writes a folder `venue_impact/` holding, per auction:

    player_venue_impact.parquet   one row per (auction_year, role, player, venue)
    cape_match_lines.parquet      one line per CAPE player per match date
    manifest.json                 cutoffs and settings it was built with

`expected` there is a player's venue-specific Impact per ball: his overall
recency-weighted Impact, plus what players of his type (pace / finger spin /
wrist spin, LHB / RHB) gain in conditions like that venue's, plus his own
record in those conditions (bowling only), all from matches before the
auction.  `score - overall` is the venue part alone.

A training row is one (player, bidding team) at one auction, so the useful
question is "how good is this player at THIS team's home grounds", which is
what a franchise building for Chepauk is pricing.  The home grounds per team
and season are in configs/home_grounds.yaml.  For each row this module emits

    venue_bat_impact_home     batting `expected`, averaged over the team's home grounds
    venue_bat_fit_home        batting `score - overall` over the same grounds
    venue_bowl_impact_home    the same for bowling
    venue_bowl_fit_home
    venue_bat_is_missing      1 when the player has no batting rows in the feed
    venue_bowl_is_missing     (too few balls, inactive, or not matched to a CAPE name)

Missing values are 0 with the flag set, so the column set never depends on
the data.  When the player is in the feed but none of the team's home grounds
is (rare: a ground with no top-level cricket yet), impact falls back to his
overall and fit to 0.

Identity.  The feed keys players by CAPE name; this pipeline keys them by
Cricsheet person_id.  Names do not match reliably as strings ("Bhuvneshwar
Kumar" vs "B Kumar"), so they are matched by what the players did: for each
(player, match date) both sources give a line (runs off the bat, balls faced,
balls bowled, runs conceded off the bat, wickets), and the CAPE name whose
lines agree with a person's most often, by a clear margin, is that person.
Where that finds nothing, an exact normalised match of the auction roster
name is used.  Identity is not outcome information, so this is built over all
dates at once, like the roster resolution in PlayerFeatureContext.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HOME_GROUNDS = os.path.join(REPO_ROOT, "configs", "home_grounds.yaml")

ROLES = ("bat", "bowl")
LINE = ["runs", "faced", "bowled", "conceded", "wkts"]


def feature_columns():
    """The fixed column set, in order."""
    cols = []
    for r in ROLES:
        cols += [f"venue_{r}_impact_home", f"venue_{r}_fit_home"]
    cols += [f"venue_{r}_is_missing" for r in ROLES]
    return cols


# ---------------------------------------------------------------------------
# Loading the feed
# ---------------------------------------------------------------------------

def load_feed(feed_dir):
    """(impact frame, match lines frame, manifest dict) from a venue_impact/ folder."""
    impact = pd.read_parquet(
        os.path.join(feed_dir, "player_venue_impact.parquet"),
        columns=["auction_year", "cutoff", "role", "player", "venue",
                 "overall", "score", "expected"],
    )
    lines = pd.read_parquet(os.path.join(feed_dir, "cape_match_lines.parquet"))
    manifest = {}
    mpath = os.path.join(feed_dir, "manifest.json")
    if os.path.exists(mpath):
        with open(mpath) as f:
            manifest = json.load(f)
    return impact, lines, manifest


def check_cutoffs(impact, auction_dates, years):
    """
    The feed must not see past any auction it is used for.

    Raises when a feed cutoff is AFTER the auction date (that would leak the
    games between the two into the features), and when a needed year is
    absent.  An earlier cutoff only makes the features stale, so it warns.
    """
    cut = impact.groupby("auction_year")["cutoff"].first()
    for y in sorted(set(int(v) for v in years)):
        if y not in cut.index:
            raise ValueError(
                f"venue_impact feed has no auction_year {y}; rebuild the feed "
                f"notebook with {y} in CUTOFFS")
        fc = pd.Timestamp(cut.loc[y]).normalize()
        ad = pd.Timestamp(auction_dates[y]).normalize()
        if fc > ad:
            raise ValueError(
                f"venue_impact feed cutoff for {y} is {fc.date()}, after the "
                f"auction on {ad.date()}: the features would see games played "
                f"after the auction. Rebuild the feed with CUTOFFS matching "
                f"AUCTION_DATES.")
        if fc < ad:
            print(f"  venue_impact: {y} feed cutoff {fc.date()} is before the "
                  f"auction ({ad.date()}); features are stale but not leaky")


# ---------------------------------------------------------------------------
# Home grounds
# ---------------------------------------------------------------------------

def load_home_grounds(path=None):
    with open(path or DEFAULT_HOME_GROUNDS) as f:
        return yaml.safe_load(f) or {}


def home_weights(table, team, season, venues):
    """
    {venue: share} for one team and season, over the venues the feed has.

    A ground key is a lower-case substring of the venue name; `a|b` means "a,
    or b standing in for it when a is not in the feed" (a new ground with no
    history yet takes the old one's place).  Grounds that resolve to nothing
    are dropped and the rest renormalised; {} when nothing resolves.
    """
    lowered = [(v, v.lower()) for v in venues]
    for spell in table.get(team) or []:
        if not int(spell.get("from", 0)) <= int(season) <= int(spell.get("to", 9999)):
            continue
        out = {}
        for key, w in (spell.get("grounds") or {}).items():
            for alt in str(key).split("|"):
                hits = [v for v, low in lowered if alt.strip().lower() in low]
                if hits:
                    if len(hits) > 1:
                        raise ValueError(
                            f"home ground {alt!r} ({team} {season}) matches "
                            f"several venues: {hits}")
                    out[hits[0]] = out.get(hits[0], 0.0) + float(w)
                    break
        tot = sum(out.values())
        return {v: w / tot for v, w in out.items()} if tot > 0 else {}
    return {}


# ---------------------------------------------------------------------------
# Identity: CAPE name -> Cricsheet person_id
# ---------------------------------------------------------------------------

def _lines(player, date, **cols):
    out = pd.DataFrame({"player": player,
                        "date": pd.to_datetime(date).dt.normalize()})
    for c in LINE:
        out[c] = cols.get(c, 0)
    return out


def cricsheet_match_lines(deliveries, person_ids=None):
    """
    Lines from build_bbb's deliveries.parquet, counted the way the feed counts
    them: innings 1-2 (no super overs), wides excluded from balls, runs off
    the bat, every dismissal on the bowler's ball.
    """
    d = deliveries
    if "is_super_over" in d.columns:
        d = d[~d["is_super_over"].fillna(False).astype(bool)]
    not_wide = (~d["is_wide"].fillna(False).astype(bool)).astype(int)
    runs = pd.to_numeric(d["runs_batter"], errors="coerce").fillna(0)
    wkt = d["is_wicket"].fillna(False).astype(bool).astype(int)
    bat = _lines(d["striker_id"], d["match_date"], runs=runs, faced=not_wide)
    bowl = _lines(d["bowler_id"], d["match_date"], bowled=not_wide,
                  conceded=runs, wkts=wkt)
    f = pd.concat([bat, bowl]).dropna(subset=["player"])
    if person_ids is not None:
        f = f[f["player"].isin(set(person_ids))]
    return f.groupby(["player", "date"], as_index=False)[LINE].sum()


def bridge(cape_lines, cricsheet_lines, min_share=0.5, min_lines=2, margin=2.0):
    """
    One row per person_id: the CAPE name it maps to and the evidence.

    Accepted when the best CAPE name explains at least `min_share` of the
    person's lines on dates the feed covers, agrees on at least `min_lines`,
    and beats the runner-up `margin` times over.  A CAPE name claimed by two
    people is given to neither.  status: matched / weak / ambiguous / no_overlap.
    """
    cl = cape_lines.copy()
    cl["date"] = pd.to_datetime(cl["date"]).dt.normalize()
    for c in LINE:
        cl[c] = pd.to_numeric(cl[c], errors="coerce").fillna(0).astype("int64")
    pl = cricsheet_lines.copy()
    for c in LINE:
        pl[c] = pd.to_numeric(pl[c], errors="coerce").fillna(0).astype("int64")
    pl = pl[pl["date"].isin(set(cl["date"].unique()))]
    n_lines = pl.groupby("player").size()

    hit = pl.merge(cl, on=["date"] + LINE, suffixes=("_cs", "_cape"))
    votes = (hit.groupby(["player_cs", "player_cape"]).size().rename("agree")
             .reset_index()
             .sort_values(["player_cs", "agree", "player_cape"],
                          ascending=[True, False, True]))
    by_person = {p: g for p, g in votes.groupby("player_cs")}

    rows = []
    for pid, n in n_lines.items():
        g = by_person.get(pid)
        if g is None:
            rows.append({"person_id": pid, "cape_name": None, "agree": 0,
                         "lines": int(n), "status": "no_overlap"})
            continue
        best, agree = g.iloc[0]["player_cape"], int(g.iloc[0]["agree"])
        ru = int(g.iloc[1]["agree"]) if len(g) > 1 else 0
        if agree < min_lines or agree / n < min_share:
            status = "weak"
        elif ru * margin > agree:
            status = "ambiguous"
        else:
            status = "matched"
        rows.append({"person_id": pid,
                     "cape_name": best if status == "matched" else None,
                     "agree": agree, "lines": int(n), "status": status})
    out = pd.DataFrame(rows, columns=["person_id", "cape_name", "agree",
                                      "lines", "status"])
    m = out["cape_name"].notna()
    dup = out.loc[m, "cape_name"].duplicated(keep=False)
    if dup.any():
        bad = out.loc[m].index[dup.to_numpy()]
        out.loc[bad, "status"] = "ambiguous"
        out.loc[bad, "cape_name"] = None
    return out


def _norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())


def resolve_names(frame, person_by_player, name_by_person, cape_names):
    """
    CAPE name per row of `frame`: playerId -> person_id -> CAPE name, else an
    exact normalised match of playerName.  Returns (Series, report dict).
    """
    person_by_player = person_by_player or {}
    by_norm = {}
    for n in cape_names:
        by_norm.setdefault(_norm(n), n)
    via_bridge, via_name = {}, {}
    ids = frame[["playerId", "playerName"]].drop_duplicates("playerId")
    for pid, nm in ids.itertuples(index=False):
        person = person_by_player.get(pid)
        if person is not None and name_by_person.get(person):
            via_bridge[pid] = name_by_person[person]
        elif nm is not None and _norm(nm) in by_norm:
            via_name[pid] = by_norm[_norm(nm)]
    names = frame["playerId"].map({**via_name, **via_bridge})
    report = {"players": len(ids), "via_bridge": len(via_bridge),
              "via_name": len(via_name),
              "unmatched": len(ids) - len(via_bridge) - len(via_name)}
    return names, report


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def build_features(frame, impact, names, homes):
    """
    The feature frame for `frame` (rows: auction_year, team), aligned to its
    index, given each row's CAPE name in `names`.
    """
    cols = feature_columns()
    out = pd.DataFrame(0.0, index=frame.index, columns=cols)
    out[[f"venue_{r}_is_missing" for r in ROLES]] = 1.0

    imp = impact.assign(fit=impact["score"] - impact["overall"])
    keys = pd.DataFrame({"year": frame["auction_year"].astype(int).to_numpy(),
                         "team": frame["team"].astype(str).to_numpy(),
                         "player": names.to_numpy()}, index=frame.index)
    unresolved = set()

    for year, idx in keys.groupby("year").groups.items():
        k = keys.loc[idx]
        yr = imp[imp["auction_year"] == year]
        venues = sorted(yr["venue"].unique())
        # (team -> {venue: weight}) for this season
        weights = {}
        for team in k["team"].unique():
            w = home_weights(homes, team, year, venues)
            if not w:
                unresolved.add((team, int(year)))
            weights[team] = w
        wt = pd.DataFrame([(t, v, s) for t, w in weights.items() for v, s in w.items()],
                          columns=["team", "venue", "w"])

        for role in ROLES:
            r = yr[yr["role"] == role]
            overall = r.groupby("player")["overall"].first()
            home = r.merge(wt, on="venue")
            home["wi"] = home["w"] * home["expected"]
            home["wf"] = home["w"] * home["fit"]
            agg = home.groupby(["team", "player"])[["wi", "wf", "w"]].sum()
            agg = agg[agg["w"] > 0]
            agg["impact"] = agg["wi"] / agg["w"]
            agg["fit"] = agg["wf"] / agg["w"]

            present = k["player"].isin(overall.index)
            kk = k[present]
            if kk.empty:
                continue
            mi = pd.MultiIndex.from_arrays([kk["team"], kk["player"]])
            got = agg.reindex(mi)
            fallback = kk["player"].map(overall).to_numpy()
            out.loc[kk.index, f"venue_{role}_impact_home"] = np.where(
                got["impact"].notna(), got["impact"], fallback)
            out.loc[kk.index, f"venue_{role}_fit_home"] = got["fit"].fillna(0.0).to_numpy()
            out.loc[kk.index, f"venue_{role}_is_missing"] = 0.0

    if unresolved:
        print("  venue_impact: no home ground in the feed for "
              + ", ".join(f"{t} {y}" for t, y in sorted(unresolved))
              + " -- those rows fall back to the player's overall Impact")
    return out.astype("float32")


def attach_venue_impact(frames, feed_dir, deliveries, person_by_player,
                        auction_dates, home_grounds=None, verbose=True):
    """
    Add the venue-impact columns to every frame in `frames` and extend each
    one's attrs["player_feature_columns"].  Returns (frames, bridge report).

    All frames are resolved together so a player maps to one CAPE name in
    every split.
    """
    impact, cape_lines, manifest = load_feed(feed_dir)
    years = pd.concat([f["auction_year"] for f in frames]).astype(int).unique()
    check_cutoffs(impact, auction_dates, years)
    impact = impact[impact["auction_year"].isin(years)]

    persons = set(v for v in (person_by_player or {}).values() if v is not None)
    cs_lines = cricsheet_match_lines(deliveries, persons)
    b = bridge(cape_lines, cs_lines)
    name_by_person = dict(zip(b.loc[b["status"] == "matched", "person_id"],
                              b.loc[b["status"] == "matched", "cape_name"]))

    homes = load_home_grounds(home_grounds)
    combined = pd.concat([f[["playerId", "playerName", "team", "auction_year"]]
                          for f in frames], ignore_index=True)
    names, report = resolve_names(combined, person_by_player, name_by_person,
                                  impact["player"].unique())
    if verbose:
        built = manifest.get("built", "?")
        print(f"  venue_impact: feed built {built}; {report['players']} players, "
              f"{report['via_bridge']} by match lines, {report['via_name']} by "
              f"exact name, {report['unmatched']} unmatched")
    feats = build_features(combined, impact, names, homes)

    cols = feature_columns()
    out, start = [], 0
    for f in frames:
        part = feats.iloc[start:start + len(f)].reset_index(drop=True)
        start += len(f)
        attrs = dict(f.attrs)
        g = pd.concat([f.reset_index(drop=True).drop(columns=cols, errors="ignore"),
                       part], axis=1)
        g.attrs = attrs
        g.attrs["player_feature_columns"] = (
            [c for c in attrs.get("player_feature_columns", []) if c not in cols]
            + cols)
        out.append(g)
    if verbose:
        for role in ROLES:
            miss = feats[f"venue_{role}_is_missing"].mean()
            print(f"  venue_impact: {role} missing on {miss:.1%} of rows")
    return out, {"bridge": b, "names": report}
