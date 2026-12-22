"""
Home-venue Impact features, read from the venue-impact feed notebook's output.

The feed notebook (kept outside this repo, attached on Kaggle as a notebook
data source) writes a folder `venue_impact/` holding, per auction:

    player_venue_impact.parquet   one row per (auction_year, role, player, venue)
    cape_match_lines.parquet      one line per CAPE player per match date
    manifest.json                 cutoffs and settings it was built with

A training row is one (player, bidding team) at one auction, so the question
is "should THIS team target him, given the grounds it plays at".  The feed
answers it from how he has done at grounds that behave like the team's home
grounds.  For each row this module emits, for batting and for bowling,

    venue_{role}_impact_home   how good he is at grounds like the team's own:
                               his rating plus his fit there
    venue_{role}_fit_home      the fit alone: how much better or worse he does
                               at such grounds than he does in general
    venue_{role}_is_missing    1 when he has no rows in the feed (too few
                               balls, inactive, or not matched to a CAPE name)

Both numbers are measured against what everybody does at a ground.  The feed's
`expected` is not: it includes how good the ground is for batting as such, which
is the same for every player.  As an input that made 99% of the difference
between two teams' batting numbers a constant of the ground, i.e. a second team
name.  `basis: expected` brings it back, only to reproduce older runs.

Home grounds are an input.  configs/home_grounds.yaml has the nominal grounds
per franchise and season; `home_grounds_changes` (or `HomeVenueFeatures.features`
at prediction time, without retraining) replaces them for any team, with any
ground in the feed.

Missing values are 0 with the flag set, so the column set never depends on
the data.  When the player is in the feed but none of the team's home grounds
is (rare: a ground with no top-level cricket yet), impact falls back to his
rating and fit to 0.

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
import pyarrow.parquet as pq
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HOME_GROUNDS = os.path.join(REPO_ROOT, "configs", "home_grounds.yaml")

ROLES = ("bat", "bowl")
BASES = ("rating", "expected")
ACCEPTED = ("matched", "split")
SPLIT_LINES = 10    # matching lines under a second CAPE name that make it his too
OWNER_RATIO = 5     # how much more evidence settles a name two people claim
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
    path = os.path.join(feed_dir, "player_venue_impact.parquet")
    have = pq.read_schema(path).names
    impact = pd.read_parquet(path, columns=[
        c for c in ("auction_year", "cutoff", "role", "player", "venue",
                    "overall", "score", "expected", "rating", "fit")
        if c in have])
    if "rating" not in have:
        print("  venue_impact: this feed has no ground-neutral rating (it was "
              "built by an older venue-impact-feed notebook); using `overall`")
        # Feeds built before the ground-neutral rating existed.
        impact["rating"] = impact["overall"]
        impact["fit"] = impact["score"] - impact["overall"]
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


def change_home_grounds(table, changes):
    """
    A copy of the home-ground table with some teams' grounds replaced.

    changes : {team: {ground: share}} for every season, or
              {team: {season: {ground: share}}} for the seasons named.
              Grounds are written as in home_grounds.yaml, e.g.
              {"RCB": {2027: {"chinnaswamy": 5, "raipur": 2}}}
    """
    out = {t: list(spells or []) for t, spells in (table or {}).items()}
    for team, new in (changes or {}).items():
        if not new:
            raise ValueError(f"no grounds given for {team}")
        by_season = all(isinstance(v, dict) for v in new.values())
        spells = ([{"from": int(y), "to": int(y), "grounds": g}
                   for y, g in new.items()] if by_season
                  else [{"from": 0, "grounds": new}])
        # home_weights takes the first spell that covers the season.
        out[team] = spells + out.get(team, [])
    return out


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
    people goes to the one with OWNER_RATIO times the evidence, else to neither.
    status: matched / split / weak / ambiguous / no_overlap.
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
        elif ru >= SPLIT_LINES:
            # Two names that each match many of his lines are both him: the
            # CAPE source spells some players two ways ("Sai Kishore" and
            # "Ravisrinivasan Sai Kishore").  Take the fuller one and say so.
            status = "split"
        elif ru * margin > agree:
            status = "ambiguous"
        else:
            status = "matched"
        rows.append({"person_id": pid,
                     "cape_name": best if status in ACCEPTED else None,
                     "agree": agree, "lines": int(n), "status": status})
    out = pd.DataFrame(rows, columns=["person_id", "cape_name", "agree",
                                      "lines", "status"])
    for _, g in out[out["cape_name"].notna()].groupby("cape_name"):
        if len(g) == 1:
            continue
        # One CAPE name, two people.  It belongs to the one it fits far more
        # often, if there is one; the other is left out.
        top = g.sort_values("agree", ascending=False)
        clear = top["agree"].iloc[0] >= OWNER_RATIO * top["agree"].iloc[1]
        lose = top.index[1:] if clear else top.index
        out.loc[lose, "status"] = "ambiguous"
        out.loc[lose, "cape_name"] = None
    return out


def _norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())


def resolve_names(frame, person_by_player, name_by_person, cape_names):
    """
    CAPE name per row of `frame`: playerId -> person_id -> CAPE name, else an
    exact normalised match of playerName, unless that name already belongs to
    somebody else.  Returns (Series, report dict).
    """
    person_by_player = person_by_player or {}
    by_norm = {}
    for n in cape_names:
        by_norm.setdefault(_norm(n), n)
    taken = set(name_by_person.values())
    via_bridge, via_name = {}, {}
    ids = frame[["playerId", "playerName"]].drop_duplicates("playerId")
    for pid, nm in ids.itertuples(index=False):
        person = person_by_player.get(pid)
        if person is not None and name_by_person.get(person):
            via_bridge[pid] = name_by_person[person]
        elif (nm is not None and _norm(nm) in by_norm
              and by_norm[_norm(nm)] not in taken):
            via_name[pid] = by_norm[_norm(nm)]
    names = frame["playerId"].map({**via_name, **via_bridge})
    report = {"players": len(ids), "via_bridge": len(via_bridge),
              "via_name": len(via_name),
              "unmatched": len(ids) - len(via_bridge) - len(via_name)}
    return names, report


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def build_features(frame, impact, names, homes, basis="rating"):
    """
    The feature frame for `frame` (rows: auction_year, team), aligned to its
    index, given each row's CAPE name in `names`.
    """
    cols = feature_columns()
    out = pd.DataFrame(0.0, index=frame.index, columns=cols)
    out[[f"venue_{r}_is_missing" for r in ROLES]] = 1.0

    if basis not in BASES:
        raise ValueError(f"venue_impact basis must be one of {BASES}, not {basis!r}")
    if basis == "expected":
        if "expected" not in impact.columns:
            raise ValueError("basis 'expected' needs a feed with `expected`; the "
                             "current feed notebook writes `rating` and `fit`")
        imp = impact.assign(fit=impact["score"] - impact["overall"],
                            home=impact["expected"], alone=impact["overall"])
    else:
        imp = impact.assign(home=impact["rating"] + impact["fit"],
                            alone=impact["rating"])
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
            overall = r.groupby("player")["alone"].first()
            home = r.merge(wt, on="venue")
            home["wi"] = home["w"] * home["home"]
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
              + " -- those rows fall back to the player's rating alone")
    return out.astype("float32")


class HomeVenueFeatures:
    """
    The feed, the names and the home grounds, kept together so the block can be
    recomputed for other home grounds without rebuilding the frame or touching
    the trained network:

        hv = HomeVenueFeatures.for_frame(val_df, feed_dir)
        val_df[feature_columns()] = hv.features(
            val_df, {"RCB": {"chinnaswamy": 5, "raipur": 2}})
    """

    def __init__(self, impact, name_by_player, homes, basis="rating"):
        self.impact = impact
        self.name_by_player = dict(name_by_player)
        self.homes = homes
        self.basis = basis

    @classmethod
    def for_frame(cls, frame, feed_dir, home_grounds=None, basis="rating"):
        """For a frame this module has already been attached to: its players'
        CAPE names travel in attrs, so nothing is matched again."""
        names = frame.attrs.get("cape_names")
        if names is None:
            raise ValueError("this frame was built without data.venue_impact")
        homes = (home_grounds if isinstance(home_grounds, dict)
                 else load_home_grounds(home_grounds))
        impact = load_feed(feed_dir)[0]
        years = set(frame["auction_year"].astype(int))
        return cls(impact[impact["auction_year"].isin(years)], names, homes, basis)

    def grounds(self, season):
        """The ground names that can be used for `season`."""
        at = self.impact["auction_year"] == int(season)
        return sorted(self.impact.loc[at, "venue"].unique())

    def check(self, changes, seasons):
        """Raise if a changed team is given a ground the feed does not have."""
        for team, new in (changes or {}).items():
            table = change_home_grounds({}, {team: new})
            for y in seasons:
                for spell in table[team]:
                    if not spell["from"] <= y <= spell.get("to", 9999):
                        continue
                    for key in spell["grounds"]:
                        one = {team: [{**spell, "grounds": {key: 1}}]}
                        if not home_weights(one, team, y, self.grounds(y)):
                            raise ValueError(
                                f"{team} {y}: {key!r} is not in the feed, which "
                                f"has {self.grounds(y)}")

    def features(self, frame, changes=None):
        """The six columns for `frame` (playerId, team, auction_year)."""
        self.check(changes, sorted(set(frame["auction_year"].astype(int))))
        names = frame["playerId"].map(self.name_by_player)
        return build_features(frame, self.impact, names,
                              change_home_grounds(self.homes, changes), self.basis)


def attach_venue_impact(frames, feed_dir, deliveries, person_by_player,
                        auction_dates, home_grounds=None, verbose=True,
                        home_grounds_changes=None, basis="rating"):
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
    ok = b["status"].isin(ACCEPTED)
    name_by_person = dict(zip(b.loc[ok, "person_id"], b.loc[ok, "cape_name"]))
    split = b.loc[b["status"] == "split", "cape_name"].tolist()
    if split:
        print(f"  venue_impact: {len(split)} players have their record under two "
              f"CAPE names, only the fuller is used: {', '.join(split[:8])}. Add "
              f"them to PLAYER_ALIASES in the feed notebook.")

    homes = (home_grounds if isinstance(home_grounds, dict)
             else load_home_grounds(home_grounds))
    combined = pd.concat([f[["playerId", "playerName", "team", "auction_year"]]
                          for f in frames], ignore_index=True)
    names, report = resolve_names(combined, person_by_player, name_by_person,
                                  impact["player"].unique())
    if verbose:
        built = manifest.get("built", "?")
        print(f"  venue_impact: feed built {built}; {report['players']} players, "
              f"{report['via_bridge']} by match lines, {report['via_name']} by "
              f"exact name, {report['unmatched']} unmatched")
    cape_names = {p: n for p, n in zip(combined["playerId"], names) if pd.notna(n)}
    feats = HomeVenueFeatures(impact, cape_names, homes, basis).features(
        combined, home_grounds_changes)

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
        g.attrs["cape_names"] = cape_names
        out.append(g)
    if verbose:
        for role in ROLES:
            miss = feats[f"venue_{role}_is_missing"].mean()
            print(f"  venue_impact: {role} missing on {miss:.1%} of rows")
    return out, {"bridge": b, "names": report}
