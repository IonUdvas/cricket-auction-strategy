"""
Checks on the finished rows of every auction (src/table.py).

They look for a table that has the right shape and wrong numbers. `check_auction` returns the
special cases the replay had to deal with, which are normal and only counted, and the problems,
which stop the build: a row or a winner too many, an interval no bids can give, money or careers
that are missing, and an as-of number that shrinks over time.
"""

import numpy as np

# Career totals. They can only grow, so a fall from one auction to the next means that a later
# auction leaked into an earlier one or that a player was given another man's career.
TOTALS = ["bat_runs", "bat_balls", "bat_fours", "bat_sixes", "bat_outs", "bowl_balls", "bowl_runs", "bowl_wickets", "exp_matches"]


def check_auction(year, rows, report):
    """Problems of one auction, as sentences. report: AuctionReplayEngine.quality_report()."""
    out = [f"{team}: {what}" for team, what in report["problems"]]

    def expect(count, what):
        if count:
            out.append(f"{what}: {count}")

    expect(int(rows.duplicated(["playerId", "team"]).sum()), "rows written twice")
    winners, sold = int(rows["winner"].sum()), rows.loc[rows["auctionStatus"].isin(["SOLD", "RTM"]), "playerId"].nunique()
    expect(abs(winners - sold), "players sold without exactly one buyer")
    known = rows[rows["observation_type"] != "unknown"]
    width = np.log(known["upper"].astype(float) / known["lower"].astype(float))
    # The smallest real step, 25 lakh on 25 crore, is 0.01 on this scale.
    expect(int((~(width > 1e-3)).sum()), "bids that give no usable interval")
    expect(int((~(rows["remaining_purse"] >= 0)).sum()), "rows with a missing or negative purse")
    expect(rows.loc[rows["bat_balls"].isna(), "playerId"].nunique(), "players without a career row")
    return [f"{year}: {p}" for p in out]


def print_report(year, rows, report):
    kinds = ", ".join(f"{k} {n}" for k, n in rows["observation_type"].value_counts().items())
    cases = ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in report["special_cases"].items())
    print(f"{year}: {rows['playerId'].nunique()} players, {rows['team'].nunique()} teams, {len(rows)} rows ({kinds})")
    print(f"  special cases handled: {cases or 'none'}")


def check_careers(rows_of):
    """Problems across auctions: career totals that fell. rows_of: {year: rows}."""
    out, years = [], sorted(rows_of)
    one = {y: rows_of[y].drop_duplicates("playerId").set_index("playerId") for y in years}
    for a, b in zip(years, years[1:]):
        both = one[a].index.intersection(one[b].index)
        for c in TOTALS:
            fell = int((one[b].loc[both, c] < one[a].loc[both, c] - 1e-6).sum())
            if fell:
                out.append(f"{c} fell between {a} and {b} for {fell} players")
    return out
