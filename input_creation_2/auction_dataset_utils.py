import os

import numpy as np
import pandas as pd
from input_creation_2.player_features.player_features import PlayerStatsAggregator, PlayerFeatureBuilder
from input_creation_2.player_features.career_block import CareerBlock, IPL, TOTALS
from input_creation_2.player_features.identity import PlayerIdentityResolver
from input_creation_2.player_features.squad_index import PlayerActivity, SquadIndex
from input_creation_2.player_features.delivery_loader import load_deliveries
from input_creation_2.player_features import demographics as demog
from input_creation_2.asof_tags import AsOfTags
from input_creation_2.auction_replay_engine import AuctionReplayEngine


class PlayerFeatureContext:
    """
    Owns everything that is shared across auction years: the ball-by-ball
    aggregator, the feature flattener, and the auction-roster -> person_id
    resolution map.

    Two things drive this design.

    First, the aggregator is as-of queryable, so it carries no year-specific
    state; building it once instead of once per year removes eight redundant
    passes over 2.4M deliveries.

    Second, identity has to be resolved ONCE for all years together.  Resolving
    per year lets the same auction playerId land on different people in
    different years -- the roster spells "Shivam Dubey" one year and "Shivam
    Dube" the next, and the name tiers answer differently.  A playerId is one
    human being; that has to be true by construction, not by luck.
    """

    def __init__(self, bbb_dir, competitions=None, overrides=None,
                 resolution=None, use_squads=True, verbose=True,
                 career_stats="raw", career_groups=None, asof_tags=False):
        """
        career_stats  : "raw" (121 totals and rates, undefined rates as 0) or
                        "shrunk" (player_features/career_block.py)
        career_groups : which groups of the shrunk block, None = all of them
        asof_tags     : keep what is needed to recompute the performance tags
                        at each auction (asof_tags.py), as `self.tagger`
        """
        if career_stats not in ("raw", "shrunk"):
            raise ValueError(f"data.career_stats must be raw or shrunk, "
                             f"not {career_stats!r}")
        need = ("deliveries.parquet", "fielding.parquet", "people.parquet")
        # The old pipeline took a path to one flat parquet, so this is the
        # first thing anyone upgrading gets wrong.  Say so, instead of listing
        # three files as "missing" from something that is not a directory.
        if os.path.isfile(bbb_dir) or str(bbb_dir).endswith(".parquet"):
            raise NotADirectoryError(
                f"{bbb_dir} is a single parquet file. This pipeline now needs "
                f"the DIRECTORY that data.build_bbb writes, holding "
                f"{', '.join(need)}. Leave bbb_dir=None to resolve it from "
                f"the Kaggle inputs dataset, or rebuild it into this session "
                f"with `python -m pipelines.build_bbb`."
            )
        missing = [f for f in need if not os.path.exists(os.path.join(bbb_dir, f))]
        if missing:
            raise FileNotFoundError(
                f"{bbb_dir} is missing {missing}. Attach the Kaggle dataset "
                f"udvasbasak2/ipl-auction-model-inputs, or rebuild with "
                f"`python -m pipelines.build_bbb`."
            )

        # load_deliveries, not read_parquet: it merges ball_attributes
        # (control / false shot / elevation) onto the frame when that file
        # can be found. Reading the parquet directly here is what kept the
        # shot-quality metrics at None all the way through training even
        # after the aggregator learned to compute them.
        deliveries = load_deliveries(bbb_dir)
        fielding = pd.read_parquet(os.path.join(bbb_dir, "fielding.parquet"))
        people = pd.read_parquet(os.path.join(bbb_dir, "people.parquet"))

        # `fielding=` is not optional in practice: without it every field_*
        # column is silently zero for every player, which the model reads as
        # "nobody ever took a catch" rather than "unknown".
        self.aggregator = PlayerStatsAggregator(
            deliveries, competitions=competitions, fielding=fielding
        )
        self.builder = PlayerFeatureBuilder(self.aggregator)
        self.career_block = None
        if career_stats == "shrunk":
            groups = {} if career_groups is None else {"groups": career_groups}
            self.career_block = CareerBlock(
                self.aggregator,
                PlayerStatsAggregator(deliveries, competitions=[IPL]), **groups)
        self.tagger = AsOfTags(deliveries) if asof_tags else None
        # Everyday full names, keyed on the Cricinfo id.  Without them "Harshal
        # Patel" can only be matched through initials, which hands him the
        # record of another H Patel.  Written by pipelines.build_shot_attributes.
        full_names = os.path.join(bbb_dir, "player_crosswalk.parquet")
        if not os.path.exists(full_names):
            print(f"  WARNING: {bbb_dir} has no player_crosswalk.parquet, so "
                  f"players filed under initials are matched less reliably. "
                  f"Run `python -m pipelines.build_shot_attributes` first.")
            full_names = None

        self.resolver = PlayerIdentityResolver(
            people,
            full_names=full_names,
            overrides=overrides,
            resolution=resolution,
            squad_index=SquadIndex(deliveries) if use_squads else None,
            activity=PlayerActivity(deliveries),
        )
        self.verbose = verbose
        self.person_by_player = {}
        self.identity_conflicts = []

    def register_rosters(self, rosters):
        """
        rosters : {auction_year: player_df}

        Resolve every roster row once, then collapse to one person_id per
        playerId.  A playerId that resolves two different ways across years is
        NOT silently majority-voted: the disagreement is itself evidence that
        at least one match is wrong, so it is recorded and left unresolved.
        """
        frames = []
        for year, df in rosters.items():
            keep = ["playerId", "playerName", "playsForTeam", "country"]
            f = df[[c for c in keep if c in df.columns]].copy()
            f["season_year"] = year
            frames.append(f)
        every = pd.concat(frames, ignore_index=True)

        resolved = self.resolver.resolve(every)
        got = resolved.dropna(subset=["person_id"])

        for pid_, grp in got.groupby("playerId"):
            people_hit = set(grp["person_id"])
            if len(people_hit) == 1:
                self.person_by_player[pid_] = next(iter(people_hit))
            else:
                self.identity_conflicts.append(
                    (pid_, grp["playerName"].iloc[0], sorted(people_hit))
                )

        if self.verbose:
            n_ids = every["playerId"].nunique()
            print(f"identity: {len(self.person_by_player)}/{n_ids} distinct "
                  f"playerIds resolved "
                  f"({len(self.person_by_player) / n_ids:.1%})")
            # The resolver now settles each playerId once, pooling every
            # spelling and every (season, franchise) it ever carried, so this
            # loop is a belt-and-braces check that should never fire.  The
            # disagreements it used to catch are caught one level down, in
            # `resolver.conflicts`, where the evidence still exists.
            if self.identity_conflicts:
                print(f"  {len(self.identity_conflicts)} playerIds resolved "
                      f"inconsistently across years and were left unresolved:")
                for pid_, name, hits in self.identity_conflicts[:10]:
                    print(f"    {name!r} (id {pid_}) -> {hits}")
            if self.resolver.conflicts:
                print(f"  {len(self.resolver.conflicts)} playerIds whose "
                      f"spellings disagreed and were left unresolved:")
                for pid_, name, hits in self.resolver.conflicts[:10]:
                    print(f"    {name!r} (id {pid_}) -> {hits}")
            if self.resolver.cache_misses:
                print(f"  {len(self.resolver.cache_misses)} cached cricinfo ids "
                      f"have no T20 ball data")
        return self.person_by_player

    def features_for(self, player_df, auction_date):
        """
        One feature row per auction `playerId`, as of `auction_date`.

        Deliberately not `build_feature_table`: that keys on and de-duplicates
        by person_id, and every unresolved player has person_id = None, so
        merging back onto playerId would collapse them into a single row and
        then match none of them, because null never equals null in a join.
        Flattening per roster row keeps the frame keyed on playerId, which is
        what the training rows actually carry.
        """
        roster = player_df[["playerId"]].drop_duplicates()
        people = [self.person_by_player.get(p) for p in roster["playerId"]]
        if self.career_block is not None:
            rows = [{**self.career_block.row(p, auction_date),
                     **self.career_block.totals(p, auction_date)} for p in people]
        else:
            rows = [
                self.builder.flatten(
                    self.aggregator.get_player_stats(p, auction_date))
                for p in people
            ]
        features = pd.DataFrame(rows)
        features.insert(0, "playerId", roster["playerId"].to_numpy())

        if self.career_block is not None:
            features.attrs["not_inputs"] = tuple(TOTALS)

        assert len(features) == len(roster), "feature table lost or gained rows"
        assert features["playerId"].is_unique, "duplicate playerId in features"
        return features

    @staticmethod
    def feature_column_names(features):
        """The numeric block only -- never the join keys, nor totals that are
        carried for the war model alone."""
        skip = ("playerId", "playerName", *features.attrs.get("not_inputs", ()))
        return [c for c in features.columns if c not in skip]

class LabelEncoder:

    def __init__(self):

        self.label_to_idx = {}
        self.idx_to_label = {}

    def fit(self, values):

        values = (
            pd.Series(values)
            .dropna()
            .unique()
        )

        values = sorted(values)

        self.label_to_idx = {
            label: idx
            for idx, label in enumerate(values)
        }

        self.idx_to_label = {
            idx: label
            for label, idx in self.label_to_idx.items()
        }

        return self

    def transform(self, values):

        return (
            pd.Series(values)
            .map(self.label_to_idx)
            .astype(int)
        )

    def fit_transform(self, values):

        self.fit(values)

        return self.transform(values)

    def inverse_transform(self, values):

        return (
            pd.Series(values)
            .map(self.idx_to_label)
        )

    @property
    def classes_(self):

        return list(self.label_to_idx.keys())
    
class EncoderManager:

    def __init__(self):

        self.encoders = {}

    def fit(self, df, columns):

        for column in columns:

            encoder = LabelEncoder()

            encoder.fit(df[column])

            self.encoders[column] = encoder

        return self

    def transform(self, df):

        df = df.copy()

        for column, encoder in self.encoders.items():

            df[column] = encoder.transform(df[column])

        return df

    def fit_transform(self, df, columns):

        self.fit(df, columns)

        return self.transform(df)

    def get_encoder(self, column):

        return self.encoders[column]
    

def build_encoders(training_df):

    manager = EncoderManager()

    manager.fit(
        training_df,
        [
            "team",
            # "role" is intentionally not label-encoded: it's a
            # numeric multi-hot block (see `role_columns` in
            # training_df.attrs), not a single mutually-exclusive
            # category. See build_training_samples / build_role_table.
            "observation_type",
        ],
    )

    return manager

####################################################################
# Columns in player_role_df that must never become model features.
#
# These are not roles. They are player identity (a name, a date of
# birth, the ball-by-ball name the matcher landed on) or bookkeeping
# about the archetype table itself. One-hot expanding them, which is
# what the `else` branch below used to do to any non-numeric column,
# produced 3,409 of 3,467 "role" features -- an ~800-way one-hot
# lookup on the player's own name, three more copies of it, and the
# raw semicolon-joined tag string as a 222-way category on top of the
# individual tags it is built from.
#
# That block is a memorisation channel, not a feature: a player with
# two or three auctions in the whole dataset gets a private column
# whose only job is to carry his training price. 65% of validation
# rows land on a name column the model saw in training, which is
# exactly the shape of a train loss that keeps falling (2.84 -> 2.28)
# while validation loss more than doubles (2.68 -> 6.25).
####################################################################

ROLE_IDENTITY_COLUMNS = {
    # Player identity, in four spellings.
    "auction_name",
    "cricbuzz_name",
    "bbb_player",
    "date_of_birth",
    # The tag strings the individual boolean tag columns are parsed
    # from. Keeping both double-counts every tag and adds a
    # high-cardinality category for each distinct combination.
    "archetypes",
    "performance_archetypes",
    # Bookkeeping about how the archetype table was built.
    "match_method",
}

####################################################################
# Columns computed ACROSS the whole archetype table, i.e. as of the
# most recent auction in it, and therefore leaking the future into
# every earlier auction's rows.
#
# `last_auction` and `n_auctions` say how long a player's IPL career
# will turn out to run -- in a 2018 row, that is information from
# 2026. `age_at_last_auction` is an age as of the wrong date.
# `first_auction` is safe backwards but combines with the others.
#
# age is genuinely useful and date_of_birth is available; the right
# fix is to compute it against each row's own auction date in
# PlayerFeatureBuilder rather than to recover it from here.
####################################################################

ROLE_LEAKY_COLUMNS = {
    "first_auction",
    "last_auction",
    "n_auctions",
    "age_at_last_auction",
}


def build_role_table(
    training_df,
    player_role_df=None,
    max_role_cardinality=24,
    drop_identity_columns=True,
    drop_leaky_columns=True,
    verbose=True,
):
    """
    Build the player-role feature block as a numeric multi-hot table,
    regardless of source. Returns (role_frame, role_columns):

        role_frame   : pd.DataFrame indexed like training_df, one
                        0/1 float column per role tag.
        role_columns : list of str, the names of those columns
                        (stash this in training_df.attrs["role_columns"]).

    Two sources, unified into the same contract:

    1. player_role_df given (the curated multi-label table): a
       player can be RHB *and* pace *and* death_overs_bowler *and*
       bowling_allrounder at once, so this is fundamentally a
       multi-hot block, not a single mutually-exclusive category.
       Matched on playerId when available (robust to name variants
       across auction years), falling back to playerName otherwise.

       Identity columns that duplicate what the auction-replay
       engine already provides on training_df (country, capped
       status, overseas status) are dropped from the merge rather
       than kept side-by-side under different names/encodings --
       keeping both would just double-count the same signal under
       two different columns.

    2. player_role_df is None (legacy path): training_df already has
       a single categorical "role" string from the auction dataset
       (BATTER / BOWLER / ALL-ROUNDER / WICKETKEEPER). This is
       one-hot encoded here so downstream code sees the exact same
       "numeric multi-hot block" shape either way -- no separate
       code path needed in the dataset or model for the legacy case.

    Parameters
    ----------
    max_role_cardinality : int or None
        A non-numeric column is one-hot expanded only if it has at
        most this many distinct values. Above it, the column is a
        near-unique key rather than a category and is dropped with a
        warning. This is the general guard behind the specific
        ROLE_IDENTITY_COLUMNS list: a new identity-like column added
        to the archetype table later cannot silently reintroduce the
        same failure. Set to None to disable (not recommended).
    drop_identity_columns : bool
        Drop ROLE_IDENTITY_COLUMNS -- player names and the raw tag
        strings.
    drop_leaky_columns : bool
        Drop ROLE_LEAKY_COLUMNS -- fields computed as of the most
        recent auction in the table rather than as of each row's own
        auction date.
    verbose : bool
        Print what was dropped and the final block width. Worth
        leaving on: the block silently going from ~50 to ~3,500
        columns is the single most expensive thing that can happen
        here and there is otherwise nothing that reports it.
    """

    ################################################################
    # Identity fields the auction-replay engine already attaches to
    # every row of training_df -- if player_role_df carries its own
    # versions of these, they're redundant (and often differently
    # encoded, e.g. "capped"/"uncapped" strings vs. a boolean), so
    # they're dropped from the merge rather than merged in under a
    # colliding or shadow name.
    ################################################################

    DUPLICATE_IDENTITY_COLUMNS = {
        "country": "country",
        "capped_status": "cappedStatus",
        "is_overseas": "isPlayerOverseas",
    }

    if player_role_df is not None:

        role_df = player_role_df.copy()

        ############################################################
        # Normalize the id column and pick a merge key. playerId is
        # preferred -- it's stable across auction years, unlike
        # playerName (spelling variants, retirements/comebacks under
        # slightly different listed names, etc).
        ############################################################

        if "player_id" in role_df.columns:
            role_df = role_df.rename(columns={"player_id": "playerId"})

        if "playerId" in role_df.columns:
            merge_key = "playerId"
            role_df["playerId"] = pd.to_numeric(
                role_df["playerId"], errors="coerce"
            )
        elif "playerName" in role_df.columns:
            merge_key = "playerName"
        else:
            raise ValueError(
                "player_role_df must contain a 'playerId' "
                "(or 'player_id') or 'playerName' column to merge on."
            )

        drop_cols = [
            col
            for col in DUPLICATE_IDENTITY_COLUMNS
            if col in role_df.columns
        ]

        if drop_cols:
            role_df = role_df.drop(columns=drop_cols)

        ############################################################
        # Drop identity and as-of-wrong-date columns before anything
        # decides how to encode them.
        ############################################################

        blocked = set()
        if drop_identity_columns:
            blocked |= ROLE_IDENTITY_COLUMNS
        if drop_leaky_columns:
            blocked |= ROLE_LEAKY_COLUMNS

        blocked_present = sorted(blocked & set(role_df.columns))

        if blocked_present:
            role_df = role_df.drop(columns=blocked_present)
            if verbose:
                print(
                    f"  build_role_table: dropped "
                    f"{len(blocked_present)} identity/leaky columns: "
                    f"{blocked_present}"
                )

        tag_columns = [
            c for c in role_df.columns if c not in (merge_key, "playerName")
        ]

        ############################################################
        # Coerce every tag column to 0/1 float. Booleans cast
        # directly; anything unexpectedly non-numeric (e.g. a
        # leftover string category) is one-hot expanded rather than
        # silently dropped or crashing on .astype(float).
        ############################################################

        numeric_frame = pd.DataFrame(index=role_df.index)
        role_columns = []
        skipped_high_cardinality = []

        for col in tag_columns:

            series = role_df[col]

            if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
                numeric_frame[col] = series.astype(float)
                role_columns.append(col)
            else:
                ####################################################
                # A category worth one-hot encoding is one many
                # players share (batting_style: 2 values,
                # bowling_style: 10). A column with hundreds of
                # distinct values across ~800 players is a key, and
                # one-hot encoding a key gives the model a private
                # column per player to memorise into. Refuse rather
                # than expand.
                ####################################################

                n_unique = series.nunique(dropna=True)

                if (
                    max_role_cardinality is not None
                    and n_unique > max_role_cardinality
                ):
                    skipped_high_cardinality.append((col, int(n_unique)))
                    continue

                dummies = pd.get_dummies(series, prefix=col, dummy_na=False)
                dummies = dummies.astype(float)
                numeric_frame = pd.concat([numeric_frame, dummies], axis=1)
                role_columns.extend(dummies.columns.tolist())

        if skipped_high_cardinality and verbose:
            detail = ", ".join(
                f"{c} ({n} distinct)" for c, n in skipped_high_cardinality
            )
            print(
                f"  build_role_table: skipped {len(skipped_high_cardinality)} "
                f"column(s) above max_role_cardinality="
                f"{max_role_cardinality}: {detail}"
            )

        role_df = pd.concat(
            [role_df[[merge_key]], numeric_frame], axis=1
        )

        merged = training_df[[merge_key]].merge(
            role_df,
            on=merge_key,
            how="left",
        )

        assert len(merged) == len(training_df), (
            f"player_role_df appears to have duplicate '{merge_key}' "
            f"values -- merging it produced {len(merged)} rows from "
            f"{len(training_df)} input rows. Dedupe player_role_df on "
            f"'{merge_key}' before passing it in."
        )

        role_frame = merged[role_columns].reset_index(drop=True)

        ############################################################
        # A player absent from the archetype table merges to all-NaN,
        # which the dataset fills with 0 -- and an all-zero multi-hot
        # is indistinguishable from "a player with no tags at all".
        # An explicit flag lets the model tell "role unknown" from
        # "role known to be nothing", the same way the player feature
        # block already carries its *_is_missing flags.
        ############################################################

        role_missing = role_frame.isna().all(axis=1).astype(float)
        role_frame = role_frame.copy()
        role_frame["role_is_missing"] = role_missing
        role_columns = role_columns + ["role_is_missing"]

        if verbose:
            print(
                f"  build_role_table: {len(role_columns)} role features; "
                f"{int(role_missing.sum())} of {len(role_frame)} rows "
                f"unmatched in player_role_df"
            )

        return role_frame, role_columns

    ################################################################
    # Legacy path: one-hot the existing single "role" column so the
    # rest of the pipeline never has to know which source it came
    # from.
    ################################################################

    dummies = pd.get_dummies(
        training_df["role"], prefix="role", dummy_na=False
    ).astype(float)

    return dummies.reset_index(drop=True), dummies.columns.tolist()


def build_training_samples(
    player_df_PATH,
    bid_df_PATH,
    feature_context,
    auction_date,
    auction_max_purse,
    player_context_columns=None,
    archetype_df=None,
    auction_season=None,
    bid_increments=None,
    ineligible_never_bidders="raise_bound",
    min_squad_size=None,
    winner_upper="max_bid",
    winner_upper_cap=None,
):
    """
    Build the complete training dataframe.

    Parameters
    ----------
    player_df_PATH : str

    bid_df_PATH : str

    bbb_data_parquet_PATH : str

    auction_date : str or datetime

    auction_max_purse : float

    Note: player-role handling (the curated multi-tag table, or the
    legacy single "role" column) is intentionally not done here --
    see build_role_table and the note further down. It's applied
    once, after all years are concatenated together, by
    build_training_df / run_training_pipeline_with_holdout.
    """

    ############################################################
    # Load auction data
    ############################################################

    bid_df = pd.read_csv(bid_df_PATH)

    player_df = pd.read_csv(player_df_PATH)

    ############################################################
    # Replay Auction
    ############################################################

    ####################################################################
    # archetype_df is what switches the engine from three coarse role
    # counters (batters/bowlers/allrounders bought) to the twelve
    # squad-construction archetypes, and it is what makes the
    # supply/demand/scarcity block exist at all. Without it the engine
    # silently falls back to the legacy counters -- which is how it ran
    # for the whole history of this pipeline, because no call site ever
    # passed the table.
    #
    # It must be the RAW archetype table, not the filtered role frame
    # handed to build_role_table as player_role_df. build_archetype_tags
    # needs `pace`, `RA` and `LA` to derive right_arm_pace/left_arm_pace,
    # and the filtered frame drops them. Passing the wrong one raises
    # rather than silently degrading, which is the intent.
    ####################################################################

    ####################################################################
    # bid_increments: the table from input_creation_2.bid_increments,
    # or None. It needs the SEASON to pick that edition's bands, so it
    # is only usable when auction_season is given.
    ####################################################################
    from input_creation_2.bid_increments import increment_fn

    step_fn = None
    if bid_increments is not None:
        if auction_season is None:
            raise ValueError("bid_increments needs auction_season")
        step_fn = increment_fn(bid_increments, auction_season)
        if step_fn is None:
            print(f"  bid increments: no rows for season {auction_season}; "
                  f"outbid bounds stay at the bid that won")

    engine = AuctionReplayEngine(
        bid_df=bid_df,
        player_df=player_df,
        auction_max_purse=auction_max_purse,
        archetype_df=archetype_df,
        bid_increment=step_fn,
        ineligible_never_bidders=ineligible_never_bidders,
        min_squad_size=min_squad_size,
        winner_upper=winner_upper,
        winner_upper_cap=winner_upper_cap,
    )

    outputs = engine.replay()

    training_df = outputs["training"]

    auction_state_df = outputs["auction_state"]

    team_state_df = outputs["team_state"]

    bid_summary_df = outputs["bid_summary"]

    ############################################################
    # Player Features
    ############################################################

    # The roster's Cricbuzz playerId is NOT the ball data's Cricsheet
    # person_id.  features_for() goes through the resolved identity map;
    # passing playerId straight to the aggregator (the old behaviour) gave
    # every single player an empty career.
    player_features = feature_context.features_for(
        player_df,
        auction_date,
    )

    print(
        "Player Features Done:",
        player_features.shape
    )

    before = len(training_df)
    training_df = training_df.merge(
        player_features,
        on="playerId",
        how="left",
        validate="many_to_one",     # <-- crashes instead of silently fanning out
    )

    ############################################################
    # Player Roles / Archetypes
    #
    # Deliberately left as the single raw "role" string column here.
    # Turning it into the final numeric role block (via
    # build_role_table) happens one level up, in build_training_df,
    # *after* every year's frame has been concatenated together --
    # not per-year here. If it were done per-year, each year could
    # independently discover a different set of role columns (e.g.
    # a role tag that happens not to appear in one year's slice, or
    # -- for the legacy one-hot fallback -- a "role" string value
    # missing from that year), and concatenating frames with
    # different columns afterwards would silently produce a
    # misaligned/inconsistent feature set. Building the role table
    # once, after concatenation, guarantees one shared vocabulary --
    # exactly the same reasoning that already applies to the
    # team/observation_type encoders (fit once on the full
    # concatenated frame, not per year).
    ############################################################

    ############################################################
    # Store Feature Groups
    ############################################################

    ############################################################
    # Which auction this row belongs to.
    #
    # The frame did not carry its own date. Every consumer either
    # took the date as a separate argument or was handed one year's
    # frame and told which year it was -- which works right up until
    # frames are concatenated, and then the year is unrecoverable
    # from the row. `last_salary` needs exactly that: "the most
    # recent price strictly before THIS row's auction" cannot be
    # expressed without a per-row year.
    #
    # These are metadata, not features. Nothing adds them to any
    # attrs[...] column list, and the three feature blocks are built
    # from explicit lists rather than from "every column not in
    # metadata_columns", so an extra column here cannot drift into
    # the model.
    ############################################################

    ################################################################
    # auction_year is the SEASON, not the calendar year the auction
    # was held in.
    #
    # This used to read int(pd.to_datetime(auction_date).year), and
    # the IPL auction is held in the calendar year BEFORE the season
    # it fills for six of the nine editions here:
    #
    #     season 2018 -> 2018-01-27 -> 2018
    #     season 2019 -> 2018-12-18 -> 2018   <-- collides with 2018
    #     season 2020 -> 2019-12-19 -> 2019
    #     season 2023 -> 2022-12-23 -> 2022   <-- collides with 2022
    #     season 2026 -> 2025-12-16 -> 2025
    #
    # Two pairs of editions therefore collapsed onto one label, and
    # build_demographic_features de-duplicates its price table on
    # (playerId, auction_year) -- so one price per colliding player
    # was silently discarded, 63 of them, always the LATER and
    # therefore more informative of the two. It also broke the
    # strictly-before join it feeds: a season-2019 row looking for a
    # price strictly before 2018 could not see the season-2018
    # auction, because both were stamped 2018. A whole edition was
    # unusable as history for the edition that immediately followed
    # it.
    #
    # The visible symptom was a build log reporting paid pairs across
    # [2018, 2019, 2021, 2022, 2023, 2024, 2025] -- no 2020, no 2026
    # -- which reads as missing data and is in fact mislabelling.
    #
    # The season is passed in explicitly rather than inferred from
    # the date, because there is no rule that infers it: the gap
    # between auction and season is not constant (2018 and 2021 were
    # in-year, the rest were not).
    ################################################################

    if auction_season is None:
        auction_season = int(pd.to_datetime(auction_date).year)
        print(
            "  WARNING: build_training_samples called without "
            "auction_season, falling back to the calendar year of "
            f"{auction_date}. For any edition auctioned in December "
            "this labels the frame with the wrong season and will "
            "collide with the preceding one. Pass the season."
        )

    training_df["auction_year"] = int(auction_season)
    training_df["auction_season"] = int(auction_season)
    training_df["auction_calendar_year"] = int(
        pd.to_datetime(auction_date).year
    )
    training_df["auction_date"] = pd.to_datetime(auction_date)

    # verify_year() reads this. Attached rather than returned so the
    # signature does not change for callers that do not verify.
    training_df.attrs["engine_report"] = engine.quality_report()

    metadata_columns = {

        "playerId",
        "playerName",
        "team",

        "auction_year",
        "auction_season",
        "auction_calendar_year",
        "auction_date",

        "country",
        "countryId",
        "cappedStatus",

        "isPlayerOverseas",

        "basePrice",
        "auctionPrice",

        "auctionStatus",

        "playsForTeam",

        "role",
    }

    # The id column must not leak into the feature block: this used to filter
    # out only "playerName", leaving the raw Cricbuzz playerId to be cast to
    # float32 and fed to the model as a numeric feature.
    training_df.attrs["player_feature_columns"] = (
        PlayerFeatureContext.feature_column_names(player_features)
    )

    training_df.attrs["auction_state_columns"] = [
        c
        for c in auction_state_df.columns
        if c not in metadata_columns
    ]

    training_df.attrs["team_state_columns"] = [
        c
        for c in team_state_df.columns
        if c not in metadata_columns
    ]

    training_df.attrs["bid_summary_columns"] = [
        c
        for c in bid_summary_df.columns
        if c not in metadata_columns
    ]

    training_df = add_player_context_features(
        training_df,
        columns=player_context_columns,
    )

    return training_df


####################################################################
# Pre-auction facts about the player that the replay engine carries
# on every row but that metadata_columns excluded from every feature
# block, so they reached the model through no path at all.
#
# basePrice is the one that matters. It is the player's own
# reservation price, announced before the auction opens, so it is
# legitimately available at prediction time -- this is not
# hindsight. On winners its Spearman correlation with the realised
# auction price is 0.733, against roughly 0.68 for the whole trained
# model, so it is the single strongest signal in the dataset and
# nothing was reading it.
#
# cappedStatus and isPlayerOverseas fell through a gap: they are in
# metadata_columns here, AND build_role_table drops the archetype
# table's capped_status / is_overseas as "duplicates of what the
# auction-replay engine already provides". Both sides deferred to
# the other and neither supplied them.
#
# THE CAVEAT ON basePrice, because it is real:
#
#   For a 'left' row the label interval is literally
#   (0.01, basePrice). Handing basePrice to the model as an input
#   means that on 88% of training rows the upper bound of the target
#   is readable straight off a feature. A model that just predicts
#   slightly under basePrice for everyone scores well on those rows
#   without learning anything about valuation.
#
#   That is a shortcut, not leakage -- the value is genuinely known
#   pre-auction -- but a shortcut that costs winner accuracy is
#   still a loss. So this is behind a config flag, defaults are set
#   from a measured comparison rather than from taste, and the
#   winner-subset metrics are what decide it. See the sweep in
#   CHANGES.md.
####################################################################

DEFAULT_PLAYER_CONTEXT_COLUMNS = (
    "basePrice",
    "cappedStatus",
    "isPlayerOverseas",
)


####################################################################
# The boolean-ish spellings these columns actually arrive in.
#
# The auction API returns cappedStatus as CAPPED/UNCAPPED and
# isPlayerOverseas as a JSON true/false, and the scraper writes both
# straight to CSV. Neither is guaranteed to survive the round trip:
# ONE blank cell anywhere in isPlayerOverseas makes pd.read_csv give
# back dtype object holding True/False/nan, which is neither
# is_bool_dtype nor is_numeric_dtype.
#
# That matters because the fallback branch below used to be a
# hardcoded `== "CAPPED"` comparison applied to ANY non-numeric
# column. So an object-dtype isPlayerOverseas became 0.0 for every
# player: present in player_feature_columns, present in the tensor,
# carrying nothing. Measured on a synthetic frame with a single blank
# cell -- 1 distinct value, std 0.000, correlation with the raw
# column undefined. Nothing else in the pipeline reports a constant
# input, so it would have trained that way indefinitely.
#
# Mapping through an explicit vocabulary instead means an
# unrecognised spelling becomes NaN -> flagged missing -> printed,
# rather than silently becoming False.
####################################################################

CONTEXT_TRUE_TOKENS = {
    "TRUE", "T", "YES", "Y", "1", "1.0",
    "CAPPED",
    "OVERSEAS",
}

CONTEXT_FALSE_TOKENS = {
    "FALSE", "F", "NO", "N", "0", "0.0",
    "UNCAPPED",
    "INDIAN", "DOMESTIC",
}


def _context_to_binary(series):
    """
    Map a boolean / boolean-spelled-as-text column to 0.0 / 1.0 / NaN.

    Everything non-numeric goes through here, real bool dtype
    included -- True stringifies to "TRUE" and hits the vocabulary --
    so there is one code path rather than one per dtype pandas might
    have inferred from the CSV.

    Returns (values, unmapped), where `unmapped` is the sorted list of
    non-null tokens the vocabulary did not recognise.
    """

    text = series.astype("string").str.strip().str.upper()

    values = pd.Series(np.nan, index=series.index, dtype=float)
    values[text.isin(CONTEXT_TRUE_TOKENS)] = 1.0
    values[text.isin(CONTEXT_FALSE_TOKENS)] = 0.0

    known = text.isin(CONTEXT_TRUE_TOKENS) | text.isin(CONTEXT_FALSE_TOKENS)
    unmapped = sorted(set(text[text.notna() & ~known].unique()))

    return values, unmapped


####################################################################
# Columns for which "one distinct value across the entire edition"
# means the scrape did not populate it, rather than meaning the
# auction really was uniform.
#
# basePrice is deliberately NOT here: a single distinct base price
# across a roster is implausible but representable, and basePrice is
# the strongest feature in the set (Spearman 0.733 against the
# realised price on winners), so demoting it on a heuristic would
# cost more than it protects.
####################################################################
DEGENERATE_CHECK_COLUMNS = frozenset({
    "cappedStatus",
    "isPlayerOverseas",
})


def add_player_context_features(training_df, columns=None, verbose=True,
                                degenerate_context_to_missing=True):
    """
    Promote pre-auction player context into the player feature block.

    Returns training_df with the numeric versions appended and
    attrs["player_feature_columns"] extended. Columns already present
    in the block, or absent from the frame, are skipped -- so calling
    this twice is a no-op, and an older frame missing one of these
    columns still builds.

    Every promoted column gets a `ctx_<name>_is_missing` companion
    UNCONDITIONALLY, even when nothing is missing.

    The flag used to be emitted only `if values.isna().any()`, which
    makes the WIDTH of player_feature_columns a function of the data.
    train_years and val_years are built by two separate
    build_training_df calls, so one unparseable base price in one
    split and not the other gives the two frames different feature
    blocks, and nothing compares them: with scalers on, the val
    frame's extra column is silently dropped (BlockScaler transforms
    the columns it was FIT on, i.e. train's); with scalers off it is
    a shape mismatch inside the first nn.Linear. Within a single
    split it is less dangerous only in that build_training_df's
    cross-year attrs check turns it into a hard build failure.

    A constant-zero flag costs three weights and makes the schema a
    property of the code instead of a property of the data.
    """

    if columns is None:
        columns = DEFAULT_PLAYER_CONTEXT_COLUMNS

    columns = list(columns or [])

    if not columns:
        return training_df

    existing = list(training_df.attrs.get("player_feature_columns", []))
    added = []
    summary = []

    for column in columns:

        if column not in training_df.columns:
            summary.append(f"{column}: NOT IN FRAME, skipped")
            continue

        target = f"ctx_{column}"

        if target in existing:
            continue

        series = training_df[column]
        unmapped = []

        if (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        ):
            values = pd.to_numeric(series, errors="coerce").astype(float)
        else:
            values, unmapped = _context_to_binary(series)

        ############################################################
        # A column that is CONSTANT across a whole edition is not a
        # fact about that edition -- it is a column the scrape did
        # not populate, and the two cases are indistinguishable from
        # inside a single value.
        #
        # cappedStatus is the live instance and it is not benign.
        # Measured on the shipped rosters:
        #
        #     2018   UNCAPPED 300 / 300
        #     2019   UNCAPPED 269, CAPPED 1
        #     2020   UNCAPPED 253 / 253
        #     2021   UNCAPPED 268 / 268
        #     2022   CAPPED 177, UNCAPPED 155
        #     2026   CAPPED 171, UNCAPPED 158
        #
        # Four of the nine editions say every player in the auction
        # was uncapped, which is false for every marquee
        # international in them. The old behaviour promoted that
        # straight through as ctx_cappedStatus = 0.0 and printed
        # "CONSTANT, carries no signal" -- but it is worse than no
        # signal. It is a confident wrong answer on 1,091 roster
        # rows, and the model trains on it as fact.
        #
        # There is no clean substitute in the shipped data. The
        # archetype table's `capped_status` is a snapshot AT THE
        # PLAYER'S LAST AUCTION, exactly like age_at_last_auction
        # which the config already drops as leaky -- and it is wrong
        # in the other direction anyway (Dhoni and Gayle read
        # "uncapped" there, correctly for 2021+ under the five-year
        # rule and incorrectly for 2018).
        #
        # So the honest encoding is MISSING. The *_is_missing flag
        # below already exists and the dataset already fills a
        # missing value to a learnable state, so "unknown for this
        # edition" is representable at zero schema cost. Degrading
        # to unknown is strictly better than asserting a falsehood.
        ############################################################

        degenerate = False
        if degenerate_context_to_missing and len(values):
            n_distinct_raw = int(values.nunique(dropna=True))
            if n_distinct_raw <= 1 and column in DEGENERATE_CHECK_COLUMNS:
                degenerate = True
                values = pd.Series(
                    np.nan, index=values.index, dtype=float
                )

        training_df[target] = values
        added.append(target)

        ############################################################
        # basePrice is never missing in the current data (0.000 NaN
        # rate across all nine auctions), but a '--' base price for a
        # traded or retained player is representable and parses to
        # NaN. The flag follows the same *_is_missing convention the
        # player feature block already uses, which BlockScaler and
        # the dataset both fill to 1 rather than 0.
        ############################################################

        flag = f"{target}_is_missing"
        training_df[flag] = values.isna().astype(float)
        added.append(flag)

        ############################################################
        # A promoted column that came out constant reached the model
        # in name only. Say so here, rather than leaving it to be
        # inferred from a validation metric that did not move.
        ############################################################

        n_distinct = int(values.nunique(dropna=True))
        n_missing = int(values.isna().sum())

        line = (
            f"{column} -> {target}: {n_distinct} distinct, "
            f"{n_missing} missing "
            f"({n_missing / max(len(values), 1):.1%})"
        )

        if unmapped:
            line += f" | UNRECOGNISED {unmapped[:5]} -> NaN"

        if degenerate:
            line += (
                "  <-- CONSTANT ACROSS THE WHOLE EDITION, demoted to "
                "missing. A single value for every player in an auction "
                "is an unpopulated scrape column, not a fact; feeding it "
                "through asserts that value for every player."
            )
        elif n_distinct <= 1:
            line += "  <-- CONSTANT, carries no signal"

        summary.append(line)

    if added:
        training_df.attrs["player_feature_columns"] = existing + added

    if verbose and summary:
        print("  add_player_context_features:")
        for line in summary:
            print(f"    {line}")

    return training_df

####################################################################
# Demographics: age and last salary, as of each row's own auction.
#
# These are the two features player_features/demographics.py was
# written to supply and that nothing ever called. The module has
# existed, correct and unreachable, since the leak note above
# ("age is genuinely useful and date_of_birth is available; the
# right fix is to compute it against each row's own auction date")
# was written. This is the call site that note asked for.
#
# WHY NOT IN build_training_samples, next to the other features:
#
#   `last_salary` is "the most recent price strictly before this
#   row's auction". A 2022 row needs the 2021 and 2020 auctions.
#   build_training_samples sees exactly one auction, so computed
#   there every player would be a debutant forever.
#
#   So this runs on the CONCATENATED frame -- the same position, and
#   for the same reason, as build_role_table. In the holdout pipeline
#   that concatenation is train + val together, which is deliberate:
#   a 2026 val row must be able to see the 2025 price. That is not
#   leakage in the direction that matters, because the join is
#   strictly backward (allow_exact_matches=False), so a train row can
#   never see a price from its own or any later auction, and no row
#   of either split can see its own label.
####################################################################

# The statuses that mean money actually changed hands. A player who
# went unsold has no salary that year -- not a salary of zero -- and
# folding him in as 0 would drag every later last_salary toward the
# floor. Spelt as a superset of the vocabularies seen across the nine
# auctions; PAID_STATUS_REPORT below prints what was actually matched
# so a new spelling shows up as a number rather than as silence.
PAID_AUCTION_STATUSES = (
    "SOLD",
    "RTM",
    "RETAINED",
    "TRADED",
)

# Statuses that mean no money changed hands, listed explicitly rather
# than left to fall through. Without this the "unrecognised status"
# warning below fires on UNSOLD on every single build -- and a warning
# that is always wrong is a warning nobody reads, which defeats the
# point of having it for the status that genuinely is new.
UNPAID_AUCTION_STATUSES = (
    "UNSOLD",
    "NOT SOLD",
    "NOTSOLD",
    "WITHDRAWN",
    "UNAVAILABLE",
)


def build_demographic_features(
    training_df,
    player_role_df=None,
    paid_statuses=PAID_AUCTION_STATUSES,
    verbose=True,
    earnings_frames=None,
    debut_df=None,
    reversion_years=demog.DEFAULT_REVERSION_YEARS,
):
    """
    Build the age / last-salary block for an already-concatenated frame.

    Returns (demo_frame, demo_columns) -- the same contract as
    build_role_table, so the caller splits and re-attaches it the same
    way. The columns belong in attrs["player_feature_columns"]: they are
    per-player facts known before the hammer falls, and last_salary in
    particular is in lakhs, so it needs BlockScaler's log compression
    that the player block already applies.

    The four columns are emitted UNCONDITIONALLY, even when the whole
    block is missing:

        age, age_is_missing, last_salary, last_salary_is_missing

    A block whose WIDTH depends on the data is the failure
    add_player_context_features documents at length -- train and val are
    checked against each other on column names, and a column present in
    one and absent in the other is either a silent drop (scalers on) or
    a shape mismatch inside the first nn.Linear (scalers off). Four
    constant columns cost twelve weights; a schema that is a property of
    the data costs an afternoon.

    player_role_df : the archetype table, for date_of_birth. Optional.
        Without it there is no DOB anywhere in the pipeline, so age is
        emitted all-missing and says so loudly rather than silently
        coming out as everyone being the same age.
    """

    required = {"playerId", "auction_year", "auction_date"}
    missing = required - set(training_df.columns)
    if missing:
        raise ValueError(
            f"build_demographic_features needs {sorted(missing)} on the "
            f"frame. auction_year/auction_date are stamped by "
            f"build_training_samples; a frame built before that change "
            f"does not carry them and must be rebuilt."
        )

    keys = training_df[["playerId", "auction_year", "auction_date"]].copy()
    demo_frame = pd.DataFrame(index=training_df.index)
    summary = []

    ################################################################
    # Age, against each row's own auction date.
    ################################################################

    dob_source = None
    if player_role_df is not None:
        role_df = player_role_df.copy()
        if "player_id" in role_df.columns:
            role_df = role_df.rename(columns={"player_id": "playerId"})
        if {"playerId", "date_of_birth"} <= set(role_df.columns):
            role_df["playerId"] = pd.to_numeric(
                role_df["playerId"], errors="coerce"
            )
            # build_demographics wants country alongside DOB; it is not
            # used here (country reaches the model as isPlayerOverseas)
            # but is required by that function's contract, so supply it
            # empty rather than fork the function.
            if "country" not in role_df.columns:
                role_df["country"] = pd.NA
            dob_source = demog.build_demographics(
                role_df, id_column="playerId"
            )

    if dob_source is not None:
        with_age = demog.add_age_feature(
            keys,
            dob_source,
            id_column="playerId",
            date_column="auction_date",
            out_column="age",
        )
        demo_frame["age"] = with_age["age"].to_numpy()
        demo_frame["age_is_missing"] = with_age["age_is_missing"].to_numpy()

        known = demo_frame["age_is_missing"] == 0
        if known.any():
            summary.append(
                f"age: {int(known.sum())}/{len(demo_frame)} rows resolved, "
                f"range {demo_frame.loc[known, 'age'].min():.1f}-"
                f"{demo_frame.loc[known, 'age'].max():.1f} years"
            )
        else:
            summary.append(
                "age: NO row resolved -- date_of_birth present but never "
                "matched a playerId. Check the archetype table's id column."
            )
    else:
        demo_frame["age"] = 0.0
        demo_frame["age_is_missing"] = 1.0
        summary.append(
            "age: NOT AVAILABLE -- no player_role_df with date_of_birth was "
            "passed, so the column is constant and carries no signal. Pass "
            "the archetype table to enable it."
        )

    ################################################################
    # Last salary, strictly before this row's auction.
    ################################################################

    if {"auctionPrice", "auctionStatus"} <= set(training_df.columns):

        # One row per (player, auction), not one per (player, team):
        # the frame carries a row per team per player, so the raw frame
        # would repeat each price ~10 times. merge_asof would still pick
        # a correct value, but every count and every diagnostic below
        # would be off by the number of teams.
        ############################################################
        # Keyed on auction_date, not on a year label.
        #
        # The date is the only column that is both unique per edition
        # and correctly ordered. A year label is neither when two
        # auctions fall in one calendar year, and merge_asof with
        # allow_exact_matches=False then hides the earlier edition
        # from the later one instead of feeding it forward. Dates are
        # 2018-01-27 and 2018-12-18, and strictly-before on those is
        # exactly the intended rule.
        ############################################################

        paid = training_df[["playerId", "auction_date", "auction_year",
                            "auctionPrice", "auctionStatus"]].copy()
        paid = paid.drop_duplicates(["playerId", "auction_date"])

        observed = sorted(
            str(s).upper()
            for s in paid["auctionStatus"].dropna().unique()
        )
        known = ({s.upper() for s in paid_statuses}
                 | {s.upper() for s in UNPAID_AUCTION_STATUSES})
        unrecognised = [s for s in observed if s not in known]

        ########################################################
        # Prefer the earnings tables when they are available.
        #
        # The auction trail can only report players who went under
        # the hammer, so a retained player's money is invisible to it
        # and he re-enters a later auction as a debutant. The
        # earnings files carry the retention seasons and roughly
        # three times as many (player, season) salaries overall.
        #
        # Both sources are keyed on the SEASON, which is what
        # auction_year now holds -- see the note in
        # build_training_samples. Season ordering is what the
        # strictly-before rule needs, and unlike the calendar year it
        # never collides.
        ########################################################

        salary_source = "auction trail"
        if earnings_frames is not None:
            salary_history = demog.build_salary_history_from_earnings(
                earnings_frames
            )
            salary_source = "earnings tables"
        else:
            salary_history = demog.build_salary_history(
                paid,
                id_column="playerId",
                year_column="auction_year",
                price_column="auctionPrice",
                sold_statuses=paid_statuses,
            )

        with_salary = demog.add_last_salary_feature(
            keys,
            salary_history,
            id_column="playerId",
            year_column="auction_year",
            out_column="last_salary",
        )
        demo_frame["last_salary"] = with_salary["last_salary"].to_numpy()
        demo_frame["last_salary_is_missing"] = (
            with_salary["last_salary_is_missing"].to_numpy()
        )

        # edition date -> season label, for human-readable reporting
        season_of_date = (
            paid.drop_duplicates("auction_date")
            .set_index("auction_date")["auction_year"]
            .to_dict()
        )

        has = demo_frame["last_salary_is_missing"] == 0
        line = (
            f"last_salary: {int(has.sum())}/{len(demo_frame)} rows have a "
            f"prior price ({has.mean():.1%}); "
            f"{len(salary_history)} paid (player, auction) pairs across "
            f"{sorted(int(y) for y in salary_history['year'].unique())}"
            f" [source: {salary_source}]"
        )

        ############################################################
        # Per-edition breakdown, and a warning for any edition in the
        # frame that contributed NOTHING.
        #
        # The summary line above reports which years produced paid
        # pairs, and a reader naturally skims it. A year silently
        # absent from that list is the expensive failure: every
        # player priced in it becomes a debutant in every later
        # auction, which suppresses last_salary -- the single most
        # predictive feature in the block -- for a whole cohort, and
        # shows up downstream as marquee players the model cannot
        # price rather than as an error.
        #
        # A zero here is a data problem (an auctionStatus spelling,
        # a null price column), not a modelling one, and it needs to
        # be visible at build time rather than inferred from a
        # residual plot.
        ############################################################

        # Label editions by season for the reader, but identify them
        # by date, since that is what the join uses.
        seasons_in_frame = {
            int(y) for y in paid["auction_year"].dropna().unique()
        }
        priced = (
            salary_history.groupby("year").size().to_dict()
            if len(salary_history) else {}
        )
        seasons_with_prices = {int(y) for y in priced}

        line += (
            "\n      priced players by season: "
            + ", ".join(
                f"{s}:{priced.get(s, 0)}"
                for s in sorted(seasons_in_frame)
            )
        )

        silent = sorted(seasons_in_frame - seasons_with_prices)
        if silent:
            line += (
                f"\n      WARNING: edition(s) {silent} are in the frame but "
                f"contributed ZERO paid (player, auction) pairs. Every "
                f"player whose most recent price came from one of them is "
                f"now treated as having no prior price at all. Check "
                f"auctionStatus spellings and auctionPrice nulls for those "
                f"years before trusting last_salary."
            )

        ############################################################
        # Retentions are invisible to this table by construction.
        #
        # salary_history is built from the training frame, and the
        # training frame is one row per (auctioned player, team). A
        # player retained rather than re-auctioned never appears, so
        # his retention money is not a price this function can see --
        # and when he next goes under the hammer he arrives as a
        # debutant. That is why established internationals turn up
        # with last_salary_is_missing = 1.
        #
        # Fixing it needs a retention source outside the auction
        # trail, so this is a statement of a known limit rather than
        # a check that can pass.
        ############################################################
        if unrecognised:
            ############################################################
            # A status this list does not know is a player treated as
            # never paid. That is the silent-wrong-number failure this
            # whole module is guarding against, so it is a warning, not
            # a debug line.
            ############################################################
            line += (
                f"\n      WARNING: auctionStatus values in neither the paid "
                f"nor the unpaid list: {unrecognised}. They are being treated "
                f"as unpaid. If any of them means money changed hands, add it "
                f"to PAID_AUCTION_STATUSES -- until then every affected "
                f"player is a debutant forever."
            )
        summary.append(line)

    else:
        demo_frame["last_salary"] = 0.0
        demo_frame["last_salary_is_missing"] = 1.0
        summary.append(
            "last_salary: NOT AVAILABLE -- auctionPrice/auctionStatus absent "
            "from the frame."
        )

    ################################################################
    # Capped status, as of each row's own auction date.
    #
    # Emitted UNCONDITIONALLY, like age and last_salary, so the block
    # width is a property of the code rather than of the data -- see
    # the note at the top of this function for why that matters when
    # train and val are built by two separate calls.
    ################################################################

    if debut_df is not None and len(debut_df):
        debut_table = demog.build_debut_table(debut_df)
        with_capped = demog.add_capped_feature(
            keys, debut_table, id_column="playerId",
            date_column="auction_date", out_column="capped",
            reversion_years=reversion_years,
        )
        demo_frame["capped"] = with_capped["capped"].to_numpy()
        demo_frame["capped_is_missing"] = (
            with_capped["capped_is_missing"].to_numpy()
        )

        known = demo_frame["capped_is_missing"] == 0
        summary.append(
            f"capped: {int(known.sum())}/{len(demo_frame)} rows were reached "
            f"by the debut scrape ({known.mean():.1%}); "
            f"{int(demo_frame.loc[known, 'capped'].sum())} of those are capped "
            f"as of their own auction date "
            f"[source: cricbuzz profiles, reversion_years={reversion_years}]"
        )
        if not known.any():
            summary.append(
                "      WARNING: not one row matched the debut table. Check "
                "that its playerId column holds auction playerIds."
            )
    else:
        demo_frame["capped"] = 0.0
        demo_frame["capped_is_missing"] = 1.0
        summary.append(
            "capped: NOT AVAILABLE -- no debut_df passed, so the column is "
            "constant and carries no signal. Build one with "
            "pipelines/scrape_cricbuzz_profiles.py; it recovers the four "
            "editions (2018-2021) whose cappedStatus is unpopulated, at 98.3% "
            "agreement with the editions that do have it."
        )

    demo_columns = ["age", "age_is_missing",
                    "last_salary", "last_salary_is_missing",
                    "capped", "capped_is_missing"]

    demo_frame = demo_frame[demo_columns].astype(float)

    if verbose:
        print("  build_demographic_features:")
        for line in summary:
            print(f"    {line}")

    return demo_frame, demo_columns
