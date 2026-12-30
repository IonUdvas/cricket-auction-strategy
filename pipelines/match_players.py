"""
Who is this player in the ball-by-ball data? For the players the names alone do not settle.

    python -m pipelines.match_players

Run it when an auction is added. It lists three kinds of player:

    not found    no person has a name like his (Cricsheet files Varun Chakravarthy as "CV Varun"),
                 or several do
    conflicting  the spellings of his name in different years point to different people
    shared       two players of the auctions are matched to the same person: the auction lists one
                 man twice, or one of them has been given another man's record

Next to each of the first two it shows who played for his team in his seasons and is not yet taken by another
player. Where that leaves one person, a row for cricinfo_resolution.csv is written to
match_proposals.csv. Nothing is applied: read them, and add the ones you believe to the table.
"""

import os

import pandas as pd

import data_sources as ds
from input_creation_2.player_features.career_block import IPL
from input_creation_2.player_features.identity import _is_subsequence, name_signature, normalize_name
from input_creation_2.player_features.squad_index import FRANCHISE_NAMES
from input_creation_2.player_inputs import Careers
from input_creation_2.seasons import AUCTION_DATES

SHOWN = 6


def squad(ipl, season, team):
    """Everyone who batted or bowled for `team` in `season`."""
    names = FRANCHISE_NAMES.get(str(team).strip().upper(), ())
    d = ipl[ipl["season"].str[:4] == str(season)]
    bat, bowl = d[d["batting_team"].isin(names)], d[d["bowling_team"].isin(names)]
    return set(pd.concat([bat["striker_id"], bat["non_striker_id"], bowl["bowler_id"]]).dropna())


def likeness(a, b):
    """
    2: the names share a word that is not the surname. 1: the same surname and initials that fit
    ("d" and "djm"). 0: neither; the same surname alone is not enough. It only ranks people the
    squads already put forward.
    """
    (last_a, first_a), (last_b, first_b) = name_signature(a)[:2], name_signature(b)[:2]
    if (set(normalize_name(a).split()) - {last_a}) & (set(normalize_name(b).split()) - {last_b}):
        return 2
    fits = first_a and first_b and (first_a.startswith(first_b) or first_b.startswith(first_a)
                                    or _is_subsequence(first_a, first_b) or _is_subsequence(first_b, first_a))
    return int(bool(last_a and last_a == last_b and fits))


def main():
    files = ds.locate()
    careers = Careers(files["bbb_dir"], files["resolution"], files["overrides"])
    rosters = {y: pd.read_csv(files["players"].format(year=y)) for y in AUCTION_DATES}
    careers.find_players(rosters)
    people = pd.read_parquet(os.path.join(files["bbb_dir"], "people.parquet")).set_index("person_id")
    name_of, ipl = people["canonical_name"], careers.deliveries[careers.deliveries["competition"] == IPL]
    every = pd.concat([r.assign(season=y) for y, r in rosters.items()], ignore_index=True)
    taken, squads, proposals = set(careers.person_by_player.values()), {}, []

    def propose(player, name, person, why):
        number = people["key_cricinfo"].get(person)
        proposals.append({"playerId": player, "playerName": name, "cricinfo_id": int(number) if pd.notna(number) else "",
                          "dob": "", "method": "squad", "note": f"{name_of.get(person)}; {why}"})
        print(f"    proposed: {name_of.get(person)}")

    conflicting = {player: (name, candidates) for player, name, candidates in careers.resolver.conflicts}
    for player, (name, candidates) in conflicting.items():
        print(f"\nconflicting: {name} ({player}), {', '.join(every.loc[every['playerId'] == player, 'playerName'].unique())}")
        balls = {c: int(((ipl["striker_id"] == c) | (ipl["non_striker_id"] == c) | (ipl["bowler_id"] == c)).sum()) for c in candidates}
        for c, n in balls.items():
            print(f"    {c}  {name_of.get(c, '?')}: {n} balls in the IPL")
        played = [c for c, n in balls.items() if n]
        if len(played) == 1:
            propose(player, name, played[0], "the only one of the candidates who played in the IPL")

    owners = {}
    for player, person in careers.person_by_player.items():
        owners.setdefault(person, []).append(player)
    first_name = every.drop_duplicates("playerId").set_index("playerId")["playerName"]
    for person, players in owners.items():
        if len(players) > 1:
            print(f"\nshared: {person}  {name_of.get(person, '?')} is matched to {', '.join(f'{first_name.get(p)} ({p})' for p in players)}")

    unknown = every[~every["playerId"].isin([*careers.person_by_player, *conflicting])]
    for player, rows in unknown.groupby("playerId", sort=False):
        names, seasons = rows["playerName"].unique(), rows.dropna(subset=["playsForTeam"])[["season", "playsForTeam"]].drop_duplicates()
        around = set()
        for key in seasons.itertuples(index=False, name=None):
            if key not in squads:
                squads[key] = squad(ipl, *key)
            around |= squads[key]
        ranked = sorted(((max(likeness(n, name_of.get(c, "")) for n in names), name_of.get(c, ""), c) for c in around - taken), key=lambda r: (-r[0], r[1]))
        if not ranked:
            continue                        # never in a squad: he most likely has no match in the data
        print(f"\nnot found: {names[0]} ({player}), {', '.join(f'{t} {y}' for y, t in seasons.itertuples(index=False))}")
        for score, label, c in ranked[:SHOWN]:
            print(f"    {c}  {label}{('', ', same surname and initials', ', shares a name')[score]}")
        if ranked[0][0] and (len(ranked) == 1 or ranked[1][0] < ranked[0][0]):
            propose(player, names[0], ranked[0][2], "the only free player of his teams with a name like his")
    path = os.path.join(ds.output_dir(), "match_proposals.csv")
    pd.DataFrame(proposals, columns=["playerId", "playerName", "cricinfo_id", "dob", "method", "note"]).to_csv(path, index=False)
    print(f"\n{len(proposals)} proposals in {path}")


if __name__ == "__main__":
    main()
