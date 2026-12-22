"""
Performance tags as they stood at each auction (data.archetype_tags: as_of).

player_archetypes.csv says who is an opener, a finisher, a death bowler and so
on, but it is one table built from everything known today.  Used for the 2018
auction it says Shubman Gill is an opener and Arshdeep Singh a death bowler,
years before either was.  The tags reach the network twice, through the role
block and through every squad-need and scarcity column of the replay engine, so
the older auctions are trained and tested with knowledge of the future.

Here the same tags are recomputed from the balls played before each auction.
Each rule is a share (how much of his cricket was in that role) and a minimum
number of balls.  The thresholds were set so that, applied to everything played
to date, they give back the hand-made table; F1 against it is in the comment.

What a player is (hand, pace or spin, keeper) does not change and still comes
from the table.  Two tags are switched off because the ball data used here does
not say who bowls what (`spin_hitting_specialist`, `pace_hitting_specialist`),
and the counts `n_tags`, `n_performance_tags` and `has_bbb_record` are dropped:
they grow with the length of the career that followed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RULES = {   # tag: (rule on the as-of career row, F1 against the table)
    "opener": lambda c: (c.opened >= .50) & (c.faced >= 400),              # .92
    "top_order": lambda c: (c.top3 >= .50) & (c.faced >= 400),             # .94
    "middle_order": lambda c: (c.pos4to6 >= .45) & (c.faced >= 300),       # .84
    "finisher": lambda c: (c.pos6down >= .40) & (c.faced >= 300),          # .88
    "aggressive": lambda c: (c.strike_rate >= 145) & (c.faced >= 300),     # .69
    "anchor": lambda c: ((c.strike_rate <= 133) & (c.faced >= 400)
                         & (c.faced_per_innings >= 20)),                   # .71
    "powerplay_bowler": lambda c: (c.powerplay >= .55) & (c.bowled >= 300),    # .88
    "middle_overs_bowler": lambda c: (c.middle >= .74) & (c.bowled >= 400),    # .85
    "death_overs_bowler": lambda c: (c.death >= .32) & (c.bowled >= 500),      # .84
    "batting_allrounder": lambda c: ((c.bowled_per_match >= 6) & (c.top3 >= .30)
                                     & (c.bowled >= 300)),                 # .79
    "bowling_allrounder": lambda c: ((c.bowled_per_match >= 14)
                                     & (c.faced_per_match >= 8)),          # .79
}
SWITCHED_OFF = ("spin_hitting_specialist", "pace_hitting_specialist")
PERFORMANCE_TAGS = tuple(RULES) + SWITCHED_OFF
COUNTS = ("n_tags", "n_performance_tags", "has_bbb_record")
MIN_MATCHES = 5     # nobody has a per-match role after fewer


class AsOfTags:
    """person_id -> performance tags, from balls strictly before a date."""

    def __init__(self, deliveries):
        d = deliveries
        n = len(d)
        order = np.arange(n)
        key = ["match_id", "innings"]

        # Batting position: the order in which each innings' batters appear.
        at = pd.concat([
            pd.DataFrame({"match_id": d["match_id"].to_numpy(),
                          "innings": d["innings"].to_numpy(),
                          "date": d["match_date"].to_numpy(),
                          "pid": d[c].to_numpy(), "o": 2 * order + k})
            for k, c in enumerate(("striker_id", "non_striker_id"))
        ]).dropna(subset=["pid"]).sort_values("o").drop_duplicates(key + ["pid"])
        at["pos"] = at.groupby(key).cumcount() + 1
        self._innings = at[["date", "pid", "pos"]].assign(innings=1)

        bat = d.groupby(["striker_id", "match_date"], sort=False).agg(
            faced=("ball_faced", "sum"), runs=("runs_batter", "sum")).reset_index()
        self._bat = bat.set_axis(["pid", "date", "faced", "runs"], axis=1)

        legal = d["legal_ball"].astype(float)
        bowl = pd.DataFrame({
            "pid": d["bowler_id"].to_numpy(), "date": d["match_date"].to_numpy(),
            "bowled": legal.to_numpy(),
            **{ph: (legal * (d["phase"] == ph)).to_numpy()
               for ph in ("powerplay", "middle", "death")}})
        self._bowl = bowl.groupby(["pid", "date"], sort=False).sum().reset_index()

        self._matches = pd.concat([
            pd.DataFrame({"pid": d[c].to_numpy(), "m": d["match_id"].to_numpy(),
                          "date": d["match_date"].to_numpy()})
            for c in ("striker_id", "non_striker_id", "bowler_id")
        ]).dropna(subset=["pid"]).drop_duplicates(["pid", "m"])

    def careers(self, as_of_date):
        """One row per person: the shares the rules read."""
        t = pd.Timestamp(as_of_date)
        i = self._innings[self._innings["date"] < t]
        g = i.assign(opened=i["pos"] <= 2, top3=i["pos"] <= 3,
                     pos4to6=i["pos"].between(4, 6), pos6down=i["pos"] >= 6
                     ).groupby("pid")
        c = g[["opened", "top3", "pos4to6", "pos6down"]].mean()
        c["innings"] = g.size()
        c = c.join(self._bat[self._bat["date"] < t].groupby("pid")[["faced", "runs"]].sum(),
                   how="outer")
        w = self._bowl[self._bowl["date"] < t].groupby("pid")[
            ["bowled", "powerplay", "middle", "death"]].sum()
        for ph in ("powerplay", "middle", "death"):
            w[ph] = w[ph] / w["bowled"].clip(lower=1)
        c = c.join(w, how="outer")
        c["matches"] = self._matches[self._matches["date"] < t].groupby("pid").size()
        c = c.fillna(0.0)
        c["strike_rate"] = 100 * c["runs"] / c["faced"].clip(lower=1)
        c["faced_per_innings"] = c["faced"] / c["innings"].clip(lower=1)
        m = c["matches"].clip(lower=MIN_MATCHES)
        c["faced_per_match"] = c["faced"] / m
        c["bowled_per_match"] = c["bowled"] / m
        return c

    def tags(self, as_of_date):
        c = self.careers(as_of_date)
        out = pd.DataFrame({t: rule(c) for t, rule in RULES.items()}, index=c.index)
        for t in SWITCHED_OFF:
            out[t] = False
        return out[list(PERFORMANCE_TAGS)]

    def for_players(self, player_ids, person_by_player, as_of_date):
        """Tags indexed by auction playerId; nobody resolved -> no tags."""
        ids = pd.Index(player_ids)
        t = self.tags(as_of_date).reindex(
            [person_by_player.get(p) for p in ids]).fillna(False).astype(bool)
        t.index = ids
        return t


def retag_table(archetype_df, tagger, person_by_player, as_of_date,
                id_column="player_id"):
    """The archetype table with its performance tags as of `as_of_date`."""
    a = archetype_df.copy()
    t = tagger.for_players(a[id_column], person_by_player, as_of_date)
    for c in PERFORMANCE_TAGS:
        if c in a.columns:
            a[c] = t[c].to_numpy()
    return a


def retag_role_block(role_frame, role_columns, rows, tagger, person_by_player,
                     auction_dates):
    """
    The network's role block with as-of performance tags and without the counts.
    `rows` carries playerId and auction_year, aligned to `role_frame`.
    """
    keep = [c for c in role_columns if c not in COUNTS and c not in SWITCHED_OFF]
    out = role_frame[keep].copy()
    cols = [c for c in RULES if c in keep]
    years = rows["auction_year"].astype(int).to_numpy()
    for y in np.unique(years):
        at = years == y
        ids = rows["playerId"].to_numpy()[at]
        t = tagger.for_players(pd.unique(ids), person_by_player, auction_dates[y])
        out.loc[at, cols] = t.loc[ids, cols].to_numpy(dtype=float)
    return out, keep
