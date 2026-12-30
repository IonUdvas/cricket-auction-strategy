"""
The table of all auctions: one row per player and team, 2018 to the latest auction.

    files = kaggle_session.prepare()
    prepared = build(files)

Each auction is replayed player by player (auction_replay_engine.py), and every row gets what was
known at that moment about the player, the team and the auction, and what the team's bids say
about its value. Nothing that happened on or after the day of an auction enters its rows, except
the bids that are the labels. It takes about two minutes.
"""

import os

import pandas as pd

from input_creation_2.asof_tags import retag_table
from input_creation_2.auction_dataset_utils import build_encoders
from input_creation_2.auction_replay_engine import AuctionReplayEngine
from input_creation_2.bid_increments import increment_fn, load_increment_table
from input_creation_2.player_inputs import Careers, auction_facts, person_facts, roles
from input_creation_2.seasons import AUCTION_DATES, AUCTION_MAX_PURSES
from input_creation_2.venue_impact import home_venue_inputs
from input_creation_2.verification import check_auction, check_careers, print_report

HOME_GROUNDS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "home_grounds.yaml")

# Announced facts of the player that go to the network.
AUCTION_FACTS = ("basePrice", "isPlayerOverseas")
BALL_COLUMNS = ["match_date", "striker_id", "bowler_id", "runs_batter", "is_wide", "is_wicket", "is_super_over"]


def build(files, years=tuple(AUCTION_DATES), min_squad_size=18, home_grounds=HOME_GROUNDS):
    """
    files: the paths of kaggle_session.locate().

    Returns (rows of all auctions but the last, rows of the last, encoders, names of the roles).
    attrs["player_feature_columns"], ["team_state_columns"], ["auction_state_columns"] and
    ["role_columns"] of the rows name the inputs.
    """
    years = sorted(years)
    read = lambda key, y: pd.read_csv(files[key].format(year=y))
    archetypes, increments = pd.read_csv(files["archetypes"]), load_increment_table(files["bid_increments"])
    careers = Careers(files["bbb_dir"], files["resolution"], files["overrides"])
    rosters = {y: read("players", y) for y in years}
    careers.find_players(rosters)

    built, problems, blocks = {}, [], None
    for y in years:
        date = AUCTION_DATES[y]
        engine = AuctionReplayEngine(
            read("bids", y), rosters[y], y, AUCTION_MAX_PURSES[y],
            retag_table(archetypes, careers.tagger, careers.person_by_player, date), increment_fn(increments, y),
            min_squad_size=min_squad_size)
        rows = engine.replay()
        state = {k: rows.attrs[k] for k in ("team_state_columns", "auction_state_columns")}
        career, career_names = careers.inputs(rosters[y]["playerId"].drop_duplicates(), date)
        rows = rows.merge(career, on="playerId", how="left", validate="many_to_one")
        facts = auction_facts(rows, AUCTION_FACTS)
        rows = pd.concat([rows, facts], axis=1).assign(auction_year=y, auction_date=pd.Timestamp(date))
        names = {"player_feature_columns": career_names + list(facts), **state}
        if blocks not in (None, names):
            raise ValueError(f"{y} has other inputs than the auctions before it")
        blocks, built[y] = names, rows
        print_report(y, rows, engine.quality_report())
        problems += check_auction(y, rows, engine.quality_report())
    problems += check_careers(built)
    if problems:
        raise ValueError("the table is wrong:\n  " + "\n  ".join(problems))

    rows = pd.concat([built[y] for y in years], ignore_index=True)
    encoders = build_encoders(rows)
    role_block, role_names = roles(rows, archetypes, careers, AUCTION_DATES)
    person = person_facts(rows, archetypes, [read("earnings", y) for y in years], pd.read_csv(files["debuts"]))
    balls = pd.read_parquet(os.path.join(files["bbb_dir"], "deliveries.parquet"), columns=BALL_COLUMNS)
    venue, cape_names = home_venue_inputs(rows, files["venue"], balls, careers.person_by_player, AUCTION_DATES, home_grounds)
    rows = pd.concat([rows, role_block, person, venue], axis=1)
    blocks["player_feature_columns"] = blocks["player_feature_columns"] + list(person) + list(venue)

    last = rows["auction_year"] == years[-1]
    parts = []
    for part in (rows[~last], rows[last]):
        part = part.reset_index(drop=True)
        part.attrs = {**blocks, "role_columns": role_names, "cape_names": cape_names}
        parts.append(part)
    return (*parts, encoders, role_names)


def summary(prepared):
    """
    {input: [its sum over all auctions but the last, its sum over the last]}, and the number of rows. Two
    tables with the same summary were built from the same data: a missing folder of matches or an older
    register of players changes it, although the build itself has no reason to stop.
    """
    names = [*prepared[0].attrs["player_feature_columns"], *prepared[0].attrs["role_columns"], "lower", "upper", "remaining_purse", "remaining_slots"]
    out = {c: [float(rows[c].astype(float).sum()) for rows in prepared[:2]] for c in names}
    return {**out, "rows": [float(len(rows)) for rows in prepared[:2]]}


def differences(one, other, tolerance=1e-6):
    """The inputs in which two summaries are not the same."""
    same = lambda a, b: all(abs(x - y) <= tolerance * max(abs(x), abs(y), 1.0) for x, y in zip(a, b))
    return sorted(set(one) ^ set(other)) + [c for c in one if c in other and not same(one[c], other[c])]
