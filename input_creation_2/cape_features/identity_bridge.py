"""
Map CAPE player names onto Cricsheet person_ids.

The auction pipeline keys every player on the Cricsheet `person_id` (see
player_features/identity.py); the CAPE engine keys players on a canonical
NAME ("Bhuvneshwar Kumar", where Cricsheet says "B Kumar").  Names cannot be
matched reliably as strings, so they are matched by what the players DID.

For every (player, match date) both sources give a match line:

    (date, runs off the bat, balls faced,
           balls bowled, runs off the bat conceded, wickets on his balls)

Balls are counted the same way in both (wides excluded, no-balls included;
super overs dropped); conceded runs are off the bat only and wickets are
every dismissal on his deliveries, so the two sources agree by construction.
The bowling half matters: tail-enders who did not bat share the batting
half of their line with every other non-batting teammate.  Two people share such a line on
the same day only by coincidence, and coincidences do not repeat over a
career, so the CAPE name whose lines agree with a person's lines most often
is that person.  A match is accepted when it explains at least
`min_share` of the person's lines on dates the CAPE file covers, has at
least `min_lines` agreeing lines, and beats the runner-up by `margin` times.
Everything else is reported, not guessed.

Run once over all dates: identity is not outcome information, the same way
the existing roster resolution is built over every auction year at once.
"""

from __future__ import annotations

import pandas as pd


LINE = ["runs", "faced", "bowled", "conceded", "wkts"]


def _lines(player, date, runs=0, faced=0, bowled=0, conceded=0, wkts=0) -> pd.DataFrame:
    return pd.DataFrame({"player": player, "date": pd.to_datetime(date).dt.normalize(),
                         "runs": runs, "faced": faced, "bowled": bowled,
                         "conceded": conceded, "wkts": wkts})


def cape_match_lines(cape_df: pd.DataFrame) -> pd.DataFrame:
    d = cape_df[pd.to_numeric(cape_df["innings"], errors="coerce").fillna(1) <= 2]
    legal = d["is_legal_ball"].astype(bool).astype(int)
    runs = pd.to_numeric(d["runs_off_bat"], errors="coerce").fillna(0)
    wkt = d["is_wicket"].astype(bool).astype(int)
    bat = _lines(d["batsman"].astype(str), d["match_date"], runs=runs, faced=legal)
    bowl = _lines(d["bowler"].astype(str), d["match_date"], bowled=legal, conceded=runs, wkts=wkt)
    return pd.concat([bat, bowl]).groupby(["player", "date"], as_index=False)[LINE].sum()


def cricsheet_match_lines(deliveries: pd.DataFrame, person_ids=None) -> pd.DataFrame:
    d = deliveries
    if "is_super_over" in d.columns:
        d = d[~d["is_super_over"].fillna(False).astype(bool)]
    not_wide = (~d["is_wide"].fillna(False).astype(bool)).astype(int)
    runs = pd.to_numeric(d["runs_batter"], errors="coerce").fillna(0)
    wkt = d["is_wicket"].fillna(False).astype(bool).astype(int)
    bat = _lines(d["striker_id"], d["match_date"], runs=runs, faced=not_wide)
    bowl = _lines(d["bowler_id"], d["match_date"], bowled=not_wide, conceded=runs, wkts=wkt)
    f = pd.concat([bat, bowl]).dropna(subset=["player"])
    if person_ids is not None:
        f = f[f["player"].isin(set(person_ids))]
    return f.groupby(["player", "date"], as_index=False)[LINE].sum()


def bridge(cape_df: pd.DataFrame, cricsheet_deliveries: pd.DataFrame, person_ids=None,
           min_share: float = 0.5, min_lines: int = 2, margin: float = 2.0) -> pd.DataFrame:
    """One row per person_id: the CAPE name it maps to, with the evidence.

    Columns: person_id, cape_name (None when not accepted), agree, lines,
    share, runner_up, runner_up_agree, status (matched / no_overlap /
    weak / ambiguous)."""
    cl = cape_match_lines(cape_df)
    pl = cricsheet_match_lines(cricsheet_deliveries, person_ids)
    covered = set(cl["date"].unique())
    pl = pl[pl["date"].isin(covered)]
    lines = pl.groupby("player").size()

    keys = ["date"] + LINE
    hit = pl.merge(cl, on=keys, suffixes=("_cs", "_cape"))
    votes = (hit.groupby(["player_cs", "player_cape"]).size().rename("agree")
             .reset_index().sort_values(["player_cs", "agree"], ascending=[True, False]))

    rows = []
    wanted = list(person_ids) if person_ids is not None else list(lines.index)
    by_person = {p: g for p, g in votes.groupby("player_cs")}
    for pid in wanted:
        n = int(lines.get(pid, 0))
        g = by_person.get(pid)
        if n == 0 or g is None:
            rows.append({"person_id": pid, "cape_name": None, "agree": 0, "lines": n,
                         "share": 0.0, "runner_up": None, "runner_up_agree": 0,
                         "status": "no_overlap"})
            continue
        best, agree = g.iloc[0]["player_cape"], int(g.iloc[0]["agree"])
        ru = g.iloc[1] if len(g) > 1 else None
        ru_agree = int(ru["agree"]) if ru is not None else 0
        share = agree / n
        if agree < min_lines or share < min_share:
            status = "weak"
        elif ru_agree * margin > agree:
            status = "ambiguous"
        else:
            status = "matched"
        rows.append({"person_id": pid, "cape_name": best if status == "matched" else None,
                     "agree": agree, "lines": n, "share": round(share, 3),
                     "runner_up": ru["player_cape"] if ru is not None else None,
                     "runner_up_agree": ru_agree, "status": status,
                     "best_candidate": best})
    out = pd.DataFrame(rows)
    # One CAPE name may not serve two people.
    m = out["cape_name"].notna()
    dup = out.loc[m, "cape_name"].duplicated(keep=False)
    if dup.any():
        bad = out.loc[m].index[dup.to_numpy()]
        out.loc[bad, "status"] = "ambiguous"
        out.loc[bad, "cape_name"] = None
    return out
