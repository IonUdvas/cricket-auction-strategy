"""
The career record of a player as inputs of the value network, one column per fact.

Every rate is pulled towards the average of all T20 cricket before the auction by SHRINK_BALLS
balls:

    rate = (own total + SHRINK_BALLS * league rate) / (own balls + SHRINK_BALLS)

so a player without a ball has the league average, a player with a few balls is close to it, and
no blanks are needed. How much he has played is told by the ball counts. The same is done for his
last RECENT_MATCHES matches and for the IPL alone, which is the cricket the buyers watch.

Everything is strictly before the auction date.
"""

import pandas as pd

from .player_features import BAT_QUANTITIES, BOWL_QUANTITIES, PHASES, _build_index

SHRINK_BALLS = 120.0
RECENT_MATCHES = 20
LAST_SEASON_DAYS = 400      # reaches back over exactly one IPL season
IPL = "Indian Premier League"

# Plain totals. They stay in the table, where the build checks that they never fall from one
# auction to the next, and are not inputs of the network.
TOTALS = {
    "bat_runs": ("batting", "runs"), "bat_fours": ("batting", "fours"),
    "bat_sixes": ("batting", "sixes"), "bat_outs": ("batting", "outs"),
    "bowl_runs": ("bowling", "runs"), "bowl_wickets": ("bowling", "wickets"),
}


def _league(aggregator):
    """The running totals of everybody together, batting and bowling."""
    one = lambda innings, quantities: _build_index(innings.assign(everyone=0), "everyone", quantities)[0]
    return one(aggregator._bat_innings, BAT_QUANTITIES), one(aggregator._bowl_innings, BOWL_QUANTITIES)


def _pulled(own, balls, league, league_balls, k=SHRINK_BALLS):
    return (own + k * (league / league_balls if league_balls else 0.0)) / (balls + k)


def _batting(out, prefix, b, L):
    runs = _pulled(b["runs"], b["balls"], L["runs"], L["balls"])
    outs = _pulled(b["outs"], b["balls"], L["outs"], L["balls"])
    out[f"{prefix}_strike_rate"] = 100.0 * runs
    out[f"{prefix}_average"] = runs / outs if outs else 0.0


def _bowling(out, prefix, b, L):
    out[f"{prefix}_economy"] = 6.0 * _pulled(b["runs"], b["balls"], L["runs"], L["balls"])
    out[f"{prefix}_wickets_per_24"] = 24.0 * _pulled(b["wickets"], b["balls"], L["wickets"], L["balls"])


class CareerBlock:
    """every: PlayerStatsAggregator over all T20 cricket. ipl: the same over the IPL only."""

    def __init__(self, every, ipl):
        self.every, self.ipl = every, ipl
        self._league = _league(every)
        self._ipl_league = _league(ipl)

    def totals(self, person_id, as_of_date):
        """The TOTALS of one player."""
        s = self.every.get_player_stats(person_id, as_of_date)
        return {c: float(s[side][k]) for c, (side, k) in TOTALS.items()}

    def row(self, person_id, as_of_date):
        """The network inputs of one player."""
        ts = pd.Timestamp(as_of_date).to_datetime64()
        s = self.every.get_player_stats(person_id, as_of_date, RECENT_MATCHES)
        bat, bowl = s["batting"], s["bowling"]
        Lb, Lw = (i.upto(ts) for i in self._league)
        out = {"has_history": float(s["matches"] > 0), "exp_matches": float(s["matches"])}

        out["bat_balls"] = float(bat["balls"])
        _batting(out, "bat", bat, Lb)
        out["bat_boundary_percentage"] = 100.0 * _pulled(
            bat["fours"] + bat["sixes"], bat["balls"], Lb["fours"] + Lb["sixes"], Lb["balls"])
        for ph in PHASES:
            out[f"bat_strike_rate_{ph}"] = 100.0 * _pulled(
                bat[f"runs_{ph}"], bat[f"balls_{ph}"], Lb[f"runs_{ph}"], Lb[f"balls_{ph}"])
        for ph in ("powerplay", "death"):
            out[f"bat_balls_share_{ph}"] = _pulled(bat[f"balls_{ph}"], bat["balls"], Lb[f"balls_{ph}"], Lb["balls"])

        out["bowl_balls"] = float(bowl["balls"])
        _bowling(out, "bowl", bowl, Lw)
        out["bowl_dot_ball_percentage"] = 100.0 * _pulled(bowl["dots"], bowl["balls"], Lw["dots"], Lw["balls"])
        for ph in PHASES:
            out[f"bowl_economy_{ph}"] = 6.0 * _pulled(
                bowl[f"runs_{ph}"], bowl[f"balls_{ph}"], Lw[f"runs_{ph}"], Lw[f"balls_{ph}"])
        for ph in ("powerplay", "death"):
            out[f"bowl_balls_share_{ph}"] = _pulled(bowl[f"balls_{ph}"], bowl["balls"], Lw[f"balls_{ph}"], Lw["balls"])

        out["field_catches"] = float(s["fielding"]["catches"])
        out["field_stumpings"] = float(s["fielding"]["stumpings"])

        recent = s["recent"]
        out["recent_bat_balls"] = float(recent["batting"]["balls"])
        _batting(out, "recent_bat", recent["batting"], Lb)
        out["recent_bowl_balls"] = float(recent["bowling"]["balls"])
        _bowling(out, "recent_bowl", recent["bowling"], Lw)

        i = self.ipl.get_player_stats(person_id, as_of_date)
        Ib, Iw = (x.upto(ts) for x in self._ipl_league)
        out["ipl_matches"] = float(i["matches"])
        out["ipl_bat_balls"] = float(i["batting"]["balls"])
        _batting(out, "ipl_bat", i["batting"], Ib)
        out["ipl_bowl_balls"] = float(i["bowling"]["balls"])
        _bowling(out, "ipl_bowl", i["bowling"], Iw)
        out["ipl_last_season_balls"] = self._last_season(person_id, ts)
        return out

    def _last_season(self, person_id, ts):
        """Balls faced and bowled in the last IPL season."""
        code = self.ipl._code_of.get(person_id)
        start = (pd.Timestamp(ts) - pd.Timedelta(days=LAST_SEASON_DAYS)).to_datetime64()
        return float(sum(index.since(ts, start)["balls"]
                         for index in (self.ipl._bat.get(code), self.ipl._bowl.get(code)) if index is not None))
