"""
The career-record block of the valuation network (data.career_stats: shrunk).

`PlayerFeatureBuilder.flatten` writes 121 columns: every total, every rate and a
missing flag per rate.  Three things about that block mislead a network trained
on about a thousand sales:

* An undefined rate is filled with 0.  A batter who has never bowled gets an
  economy of 0, the best in the table, and a bowler without a wicket gets a
  bowling average of 0.  A quarter of the auction list has never bowled, so
  "economy" mostly separates bowlers from batters, and lowering a real bowler's
  economy moves him towards the batters.
* Rates from a handful of balls count as much as rates from thousands.
* Many columns repeat each other (59 pairs correlate above 0.99), so there are
  far more weights to fit than there are facts.

This block keeps one column per fact.  Every rate is pulled towards the average
of all T20 cricket before the auction by a fixed number of balls:

    rate = (own total + SHRINK_BALLS * league rate) / (own balls + SHRINK_BALLS)

so a player with no balls has the league average, a player with few balls is
close to it, and no missing flags are needed.  Volume is carried separately, in
the ball counts.

It also adds two things the 121 columns leave out: form over the last
RECENT_MATCHES matches (the aggregator always computed it, nothing read it) and
the IPL record, which is the cricket the buyers watch.

Everything is strictly before the auction date, like the aggregator it reads.
"""

from __future__ import annotations

import pandas as pd

from .player_features import (BAT_QUANTITIES, BOWL_QUANTITIES, PHASES,
                              _build_index)

SHRINK_BALLS = 120.0
RECENT_MATCHES = 20
LAST_SEASON_DAYS = 400      # reaches back over exactly one IPL season
IPL = "Indian Premier League"

GROUPS = ("career", "recent", "ipl")

# Plain totals.  They stay on the frame under the names the 121-column block
# uses, because the war model computes its own rates from them and the build
# checks that they never fall from one auction to the next.  They are not
# network inputs.
TOTALS = {
    "bat_runs": ("batting", "runs"), "bat_fours": ("batting", "fours"),
    "bat_sixes": ("batting", "sixes"), "bat_outs": ("batting", "outs"),
    "bowl_runs": ("bowling", "runs"), "bowl_wickets": ("bowling", "wickets"),
}


def _league_index(innings, quantities):
    """Running totals over everybody, by date."""
    f = innings.assign(everyone=0)
    return _build_index(f, "everyone", quantities)[0]


class CareerBlock:
    """
    aggregator     : PlayerStatsAggregator over every T20
    ipl_aggregator : the same over the IPL only (needed for the "ipl" group)
    groups         : which of GROUPS to emit
    """

    def __init__(self, aggregator, ipl_aggregator=None, groups=GROUPS,
                 shrink_balls=SHRINK_BALLS):
        unknown = set(groups) - set(GROUPS)
        if unknown:
            raise ValueError(f"unknown career block groups {sorted(unknown)}")
        if "ipl" in groups and ipl_aggregator is None:
            raise ValueError("the 'ipl' group needs an ipl_aggregator")
        self.groups = tuple(groups)
        self.k = float(shrink_balls)
        self.all = aggregator
        self.ipl = ipl_aggregator
        self._league = {}
        for name, agg in (("all", aggregator), ("ipl", ipl_aggregator)):
            if agg is not None:
                self._league[name] = (
                    _league_index(agg._bat_innings, BAT_QUANTITIES),
                    _league_index(agg._bowl_innings, BOWL_QUANTITIES))

    def _shrunk(self, own, own_n, league, league_n):
        rate = league / league_n if league_n else 0.0
        return (own + self.k * rate) / (own_n + self.k)

    def _batting(self, out, prefix, b, L):
        rpb = self._shrunk(b["runs"], b["balls"], L["runs"], L["balls"])
        opb = self._shrunk(b["outs"], b["balls"], L["outs"], L["balls"])
        out[f"{prefix}_strike_rate"] = 100.0 * rpb
        out[f"{prefix}_average"] = rpb / opb if opb else 0.0

    def _bowling(self, out, prefix, b, L):
        rpb = self._shrunk(b["runs"], b["balls"], L["runs"], L["balls"])
        wpb = self._shrunk(b["wickets"], b["balls"], L["wickets"], L["balls"])
        out[f"{prefix}_economy"] = 6.0 * rpb
        out[f"{prefix}_wickets_per_24"] = 24.0 * wpb

    def totals(self, person_id, as_of_date):
        """The TOTALS of one player, for the frame but not for the network."""
        s = self.all.get_player_stats(person_id, as_of_date, None)
        return {c: float(s[side]["raw"][k]) for c, (side, k) in TOTALS.items()}

    def row(self, person_id, as_of_date):
        ts = pd.Timestamp(as_of_date).to_datetime64()
        s = self.all.get_player_stats(person_id, as_of_date, RECENT_MATCHES)
        bat, bowl = s["batting"]["raw"], s["bowling"]["raw"]
        Lb, Lw = (i.upto(ts) for i in self._league["all"])
        out = {}

        if "career" in self.groups:
            out["has_history"] = float(s["has_history"])
            out["exp_matches"] = float(s["experience"]["matches"])

            out["bat_balls"] = float(bat["balls"])
            self._batting(out, "bat", bat, Lb)
            out["bat_boundary_percentage"] = 100.0 * self._shrunk(
                bat["fours"] + bat["sixes"], bat["balls"],
                Lb["fours"] + Lb["sixes"], Lb["balls"])
            for ph in PHASES:
                out[f"bat_strike_rate_{ph}"] = 100.0 * self._shrunk(
                    bat[f"runs_{ph}"], bat[f"balls_{ph}"],
                    Lb[f"runs_{ph}"], Lb[f"balls_{ph}"])
            for ph in ("powerplay", "death"):
                out[f"bat_balls_share_{ph}"] = self._shrunk(
                    bat[f"balls_{ph}"], bat["balls"],
                    Lb[f"balls_{ph}"], Lb["balls"])

            out["bowl_balls"] = float(bowl["balls"])
            self._bowling(out, "bowl", bowl, Lw)
            out["bowl_dot_ball_percentage"] = 100.0 * self._shrunk(
                bowl["dots"], bowl["balls"], Lw["dots"], Lw["balls"])
            for ph in PHASES:
                out[f"bowl_economy_{ph}"] = 6.0 * self._shrunk(
                    bowl[f"runs_{ph}"], bowl[f"balls_{ph}"],
                    Lw[f"runs_{ph}"], Lw[f"balls_{ph}"])
            for ph in ("powerplay", "death"):
                out[f"bowl_balls_share_{ph}"] = self._shrunk(
                    bowl[f"balls_{ph}"], bowl["balls"],
                    Lw[f"balls_{ph}"], Lw["balls"])

            out["field_catches"] = float(s["fielding"]["catches"])
            out["field_stumpings"] = float(s["fielding"]["stumpings"])

        if "recent" in self.groups:
            r = s["recent"]
            out["recent_bat_balls"] = float(r["batting"]["raw"]["balls"])
            self._batting(out, "recent_bat", r["batting"]["raw"], Lb)
            out["recent_bowl_balls"] = float(r["bowling"]["raw"]["balls"])
            self._bowling(out, "recent_bowl", r["bowling"]["raw"], Lw)

        if "ipl" in self.groups:
            i = self.ipl.get_player_stats(person_id, as_of_date, None)
            Ib, Iw = (x.upto(ts) for x in self._league["ipl"])
            ibat, ibowl = i["batting"]["raw"], i["bowling"]["raw"]
            out["ipl_matches"] = float(i["experience"]["matches"])
            out["ipl_bat_balls"] = float(ibat["balls"])
            self._batting(out, "ipl_bat", ibat, Ib)
            out["ipl_bowl_balls"] = float(ibowl["balls"])
            self._bowling(out, "ipl_bowl", ibowl, Iw)
            out["ipl_last_season_balls"] = self._last_season(person_id, ts)
        return out

    def _last_season(self, person_id, ts):
        code = self.ipl._code_of.get(person_id)
        start = (pd.Timestamp(ts) - pd.Timedelta(days=LAST_SEASON_DAYS)).to_datetime64()
        return float(sum(
            idx.since(ts, start)["balls"]
            for idx in (self.ipl._bat.get(code), self.ipl._bowl.get(code))
            if idx is not None))
