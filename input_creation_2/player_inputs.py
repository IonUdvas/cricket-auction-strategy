"""
What the value network sees of a player: his career, base price, nationality, age, last salary,
caps and roles, each as it stood on the day of the auction.
"""

import os

import numpy as np
import pandas as pd

from input_creation_2.asof_tags import AsOfTags, retag_role_block
from input_creation_2.player_features import demographics
from input_creation_2.player_features.career_block import IPL, TOTALS, CareerBlock
from input_creation_2.player_features.identity import PlayerIdentityResolver
from input_creation_2.player_features.player_features import PlayerStatsAggregator
from input_creation_2.player_features.squad_index import PlayerActivity, SquadIndex

BALL_FILES = ("deliveries.parquet", "fielding.parquet", "people.parquet", "player_crosswalk.parquet")

# Columns of the archetype table that are no roles: the player's names, how the table was made,
# and facts of today that an earlier auction could not know (how long his career would last).
NOT_ROLES = {
    "auction_name", "cricbuzz_name", "bbb_player", "date_of_birth", "archetypes", "performance_archetypes",
    "match_method", "first_auction", "last_auction", "n_auctions", "age_at_last_auction",
    "country", "capped_status", "is_overseas",      # these come from the auction files
}
MAX_KINDS = 24      # a text column with more kinds than this names players, not roles

YES, NO = {"TRUE", "T", "YES", "Y", "1", "1.0"}, {"FALSE", "F", "NO", "N", "0", "0.0"}


class Careers:
    """The ball-by-ball data, and who each player of the auction files is in it."""

    def __init__(self, bbb_dir, resolution, overrides):
        missing = [f for f in BALL_FILES if not os.path.exists(os.path.join(bbb_dir, f))]
        if missing:
            raise FileNotFoundError(f"{bbb_dir} is missing {missing}: run kaggle_session.prepare()")
        read = lambda name: pd.read_parquet(os.path.join(bbb_dir, name))
        self.deliveries, fielding = read("deliveries.parquet"), read("fielding.parquet")
        self.block = CareerBlock(PlayerStatsAggregator(self.deliveries, fielding=fielding),
                                 PlayerStatsAggregator(self.deliveries, competitions=[IPL]))
        self.tagger = AsOfTags(self.deliveries)
        self.resolver = PlayerIdentityResolver(
            read("people.parquet"), full_names=os.path.join(bbb_dir, "player_crosswalk.parquet"), overrides=overrides,
            resolution=resolution, squad_index=SquadIndex(self.deliveries), activity=PlayerActivity(self.deliveries))
        self.person_by_player = {}

    def find_players(self, rosters):
        """
        {playerId: person_id}, from the rosters of all auctions together ({year: roster}), so that
        a player is the same person in every year. A player whose spellings point to different
        people is left out and printed.
        """
        keep = ["playerId", "playerName", "playsForTeam", "country"]
        every = pd.concat([r[keep].assign(season_year=y) for y, r in rosters.items()], ignore_index=True)
        found = self.resolver.resolve(every).dropna(subset=["person_id"])
        one = found.groupby("playerId")["person_id"].nunique()
        if (one > 1).any():
            raise ValueError(f"players matched to two people: {sorted(one.index[one > 1])}")
        self.person_by_player = dict(zip(found["playerId"], found["person_id"]))
        n = every["playerId"].nunique()
        print(f"players found in the ball-by-ball data: {len(self.person_by_player)} of {n}")
        for player, name, people in self.resolver.conflicts:
            print(f"  left out, its spellings point to different people: {name} ({player}): {people}")
        return self.person_by_player

    def inputs(self, player_ids, auction_date):
        """(one row per player with the career inputs and TOTALS, the names of the inputs)."""
        people = [self.person_by_player.get(p) for p in player_ids]
        rows = pd.DataFrame([self.block.row(p, auction_date) for p in people])
        totals = pd.DataFrame([self.block.totals(p, auction_date) for p in people], columns=list(TOTALS))
        names = list(rows)
        return pd.concat([rows, totals], axis=1).assign(playerId=list(player_ids)), names


def _yes_no(values):
    """1, 0 or nan. Anything that is neither a yes nor a no stops the build."""
    text = values.astype("string").str.strip().str.upper()
    strange = sorted(set(text.dropna()) - YES - NO)
    if strange:
        raise ValueError(f"column {values.name}: cannot read {strange[:5]} as yes or no")
    return pd.Series(np.where(text.isna(), np.nan, text.isin(YES).fillna(False).astype(float)), index=values.index)


def auction_facts(rows, columns):
    """The announced facts `columns` of the player as numbers, each with a flag for blank."""
    out = {}
    for c in columns:
        text = pd.api.types.is_bool_dtype(rows[c]) or not pd.api.types.is_numeric_dtype(rows[c])
        value = _yes_no(rows[c]) if text else rows[c].astype(float)
        if value.nunique() < 2:
            raise ValueError(f"column {c} is the same for every player of an auction: the file was not filled in")
        out[f"ctx_{c}"], out[f"ctx_{c}_is_missing"] = value, value.isna().astype(float)
    return pd.DataFrame(out)


def person_facts(rows, archetypes, earnings, debuts):
    """Age, last salary and capped, each with its flag. rows: playerId, auction_year, auction_date."""
    birth = archetypes.drop_duplicates("player_id").set_index("player_id")["date_of_birth"]
    out = pd.DataFrame(index=rows.index)
    out["age"], out["age_is_missing"] = demographics.age(rows, birth)
    out["last_salary"], out["last_salary_is_missing"] = demographics.last_salary(rows, demographics.salary_history(earnings))
    out["capped"], out["capped_is_missing"] = demographics.capped(rows, debuts)
    one = rows["playerId"].drop_duplicates().index
    known = 1 - out.loc[one, [c for c in out if c.endswith("missing")]].mean()
    print("known for the players:", ", ".join(f"{c[:-11].replace('_', ' ')} {v:.0%}" for c, v in known.items()))
    return out.astype(float)


def roles(rows, archetypes, careers, auction_dates):
    """
    (one 0/1 column per role, the names). Hand, pace or spin and keeper come from the archetype
    table; opener, finisher, death bowler and so on are worked out from the balls played before
    each auction (asof_tags.py).
    """
    table = archetypes.rename(columns={"player_id": "playerId"}).drop(columns=NOT_ROLES, errors="ignore")
    if table["playerId"].duplicated().any():
        raise ValueError("the archetype table has a player twice")
    parts = {"playerId": pd.to_numeric(table["playerId"])}
    for c in table.columns.drop("playerId"):
        if pd.api.types.is_bool_dtype(table[c]) or pd.api.types.is_numeric_dtype(table[c]):
            parts[c] = table[c].astype(float)
        elif table[c].nunique() <= MAX_KINDS:
            parts.update(pd.get_dummies(table[c], prefix=c).astype(float))
        else:
            raise ValueError(f"column {c} of the archetype table has {table[c].nunique()} kinds, so it is no role: add it to NOT_ROLES")
    block = rows[["playerId"]].merge(pd.DataFrame(parts), on="playerId", how="left").drop(columns="playerId")
    # An empty row would read as "has no role", which is not the same as "is not in the table".
    block["role_is_missing"] = block.isna().all(axis=1).astype(float)
    return retag_role_block(block, list(block), rows, careers.tagger, careers.person_by_player, auction_dates)
