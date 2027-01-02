"""
What players really did in the season after an auction, from the ball-by-ball data. It is used to learn from seasons that are
over (`trust.py`) and to check squads (`season_result.py`), never as an input of the auction it belongs to.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from squad_rl.cape_impact import CUTOFF, IPL, one_name

FEWEST = 60         # balls from which an Impact per ball counts for something


def real_season(year, snapshots, balls, cape):
    """
    season: {role: (players x matches) balls and Impact} of IPL `year`, matches: of each match its two teams, team: of each player
    his team, elsewhere: {role: balls and Impact} in all other T20 between this auction and the next, and easier: {role: by how much
    the same players' Impact per ball was higher there than in the IPL}.
    """
    table = pd.read_parquet(Path(snapshots) / f"{year + 1}.parquet")
    d = balls.loc[table.index]
    ipl = table.index[(d["competition"] == IPL) & (d["match_date"].dt.year == year)]
    after = table.index[d["match_date"] >= pd.Timestamp(CUTOFF[year])]
    after = after.difference(ipl)
    out = {"season": {}, "elsewhere": {}, "easier": {}}
    for role, f in (("bat", cape.batting_values), ("bowl", cape.bowling_values)):
        x = f(balls, table, rows=ipl, by=["match_uid"])[["Balls", "Impact"]].reset_index()
        x.columns = ["player", "match", "Balls", "Impact"]
        x["player"] = one_name(x["player"].astype(str))
        x = x.astype({"match": str, "Balls": float, "Impact": float})
        out["season"][role] = {c: x.pivot_table(index="player", columns="match", values=c, aggfunc="sum", fill_value=0.0) for c in ("Balls", "Impact")}
        y = f(balls, table, rows=after)[["Balls", "Impact"]]
        y.index = one_name(pd.Series(y.index.astype(str))).to_numpy()
        y = out["elsewhere"][role] = y.groupby(level=0).sum()
        x = x.groupby("player")[["Balls", "Impact"]].sum()
        both = x.join(y, rsuffix="_other", how="inner").query(f"Balls >= {FEWEST} and Balls_other >= {FEWEST}")
        gain = both["Impact_other"] / both["Balls_other"] - both["Impact"] / both["Balls"]
        weight = 1 / (1 / both["Balls"] + 1 / both["Balls_other"])
        out["easier"][role] = float((gain * weight).sum() / weight.sum())
    s = d.loc[ipl]
    side = pd.concat([s[["batsman", "batting_team", "match_uid"]].set_axis(["player", "team", "match"], axis=1), s[["bowler", "bowling_team", "match_uid"]].set_axis(["player", "team", "match"], axis=1)])
    side = side.astype({"player": str, "team": str}).drop_duplicates()
    side["player"] = one_name(side["player"])
    out["team"] = side.groupby("player")["team"].agg(lambda t: t.mode().iat[0])
    side["match"] = side["match"].astype(str)
    out["matches"] = side.drop_duplicates(["team", "match"])[["team", "match"]]
    return out


def brought(players, real, weight):
    """
    (P, 4) bat rate, bat balls, bowl rate, bowl balls per match that each player brings. weight: a Series, how often each match counts
    (ones, or a resample of the season).
    """
    count = real["matches"].assign(w=real["matches"]["match"].map(weight)).groupby("team")["w"].sum()
    matches = players["player"].map(real["team"]).map(count).to_numpy(float)
    out = []
    for role in ("bat", "bowl"):
        t = real["season"][role]
        w = weight.reindex(t["Balls"].columns).to_numpy(float)
        balls, impact = (pd.Series(t[c].to_numpy() @ w, index=t[c].index) for c in ("Balls", "Impact"))
        level = impact.sum() / balls.sum()
        b, i = (x.reindex(players["player"]).fillna(0).to_numpy() for x in (balls, impact))
        out += [np.where(b > 0, i / np.maximum(b, 1e-9) - level, 0.0), np.where(matches > 0, b / np.maximum(matches, 1e-9), 0.0)]
    return np.column_stack(out)


def elsewhere(players, real, now, weak):
    """The same for players without an IPL season who were not signed: expected balls, at their rate in other T20 that year."""
    out = now.copy()
    unsigned = (players["status"] == "unsold").to_numpy() & ~players["player"].isin(real["team"].index).to_numpy()
    for k, role in ((0, "bat"), (2, "bowl")):
        t = real["elsewhere"][role].reindex(players["player"]).fillna(0)
        s = real["season"][role]
        level = s["Impact"].to_numpy().sum() / s["Balls"].to_numpy().sum()
        enough = t["Balls"].to_numpy() >= FEWEST
        rate = np.where(enough, t["Impact"] / t["Balls"].clip(lower=1) - level - real["easier"][role], weak[players["listed"].to_numpy(), k])
        out[:, k] = np.where(unsigned, rate, out[:, k])
        out[:, k + 1] = np.where(unsigned, players[f"{role}_balls"], out[:, k + 1])
    return out
