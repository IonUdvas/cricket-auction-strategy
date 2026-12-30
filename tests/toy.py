"""Small made-up auctions for the tests."""

import numpy as np
import pandas as pd

from input_creation_2 import archetypes as A
from input_creation_2.auction_dataset_utils import build_encoders
from input_creation_2.auction_replay_engine import AuctionReplayEngine
from input_creation_2.bid_increments import increment_fn, validate_increment_table

INCREMENTS = validate_increment_table(pd.DataFrame({
    "season": [2025] * 4, "from_lakh": [0, 100, 200, 500], "to_lakh": [100, 200, 500, np.nan], "increment_lakh": [5, 10, 20, 25]}))


def players(*rows):
    """The roster, called in this order, a minute apart."""
    base = {"country": "X", "countryId": 1, "cappedStatus": "Uncapped", "role": "BATTER", "isPlayerOverseas": False,
            "auctionStatus": "SOLD", "playsForTeam": None, "auctionPrice": None}
    return pd.DataFrame([{**base, "playerName": f"P{r['playerId']}", "updatedTime": 1_732_440_000 + 60 * i, **r} for i, r in enumerate(rows)])


def bids(*rows):
    return pd.DataFrame(rows, columns=["playerId", "Team", "BidAmount", "BidNumber"])


def tag_table(tags):
    """The archetype table: {player: roles}."""
    columns = list(A._DIRECT.values()) + ["pace", "RA", "LA"]
    return pd.DataFrame([{"player_id": p, **{c: c in names for c in columns}} for p, names in tags.items()])


def replay(roster, ladder, purse=1000, tags=None, **settings):
    """(engine, rows) of the real replay engine."""
    table = tag_table(tags or {p: () for p in roster["playerId"]})
    engine = AuctionReplayEngine(ladder, roster, 2025, purse, table, increment_fn(INCREMENTS, 2025), **{"min_squad_size": 0, **settings})
    return engine, engine.replay()


def row(rows, player, team):
    hit = rows[(rows["playerId"] == player) & (rows["team"] == team)]
    assert len(hit) == 1, f"one row wanted for {player} and {team}, got {len(hit)}"
    return hit.iloc[0]


def two_sales():
    """
    Player 1: MI 20, CSK 25, MI 30, sold to CSK for 35: the last bid was never written down.
    Player 2: MI 50, RCB 60, sold to RCB for 60.
    """
    return (players({"playerId": 1, "basePrice": "20 Lakh", "auctionPrice": "35 Lakh", "playsForTeam": "CSK"},
                    {"playerId": 2, "basePrice": "50 Lakh", "auctionPrice": "60 Lakh", "playsForTeam": "RCB"}),
            bids((1, "MI", "20 Lakh", 1), (1, "CSK", "25 Lakh", 2), (1, "MI", "30 Lakh", 3),
                 (2, "MI", "50 Lakh", 1), (2, "RCB", "60 Lakh", 2)))


def tight_purses():
    """With purses of 100 and at least three players: MI buys player 1 for 80, and nobody wants player 2 at 70."""
    return (players({"playerId": 1, "basePrice": "20 Lakh", "auctionPrice": "80 Lakh", "playsForTeam": "MI"},
                    {"playerId": 2, "basePrice": "70 Lakh", "auctionStatus": "UNSOLD"}),
            bids((1, "CSK", "20 Lakh", 1), (1, "MI", "80 Lakh", 2)))


def table(years=(2021, 2022, 2023, 2024), lots=20, teams=("CSK", "GT", "MI", "RCB"), seed=0):
    """What src.table.build returns, for made-up auctions played through the real replay engine."""
    rng, built, roles = np.random.default_rng(seed), [], ["opener", "pace"]
    steps = pd.concat([INCREMENTS.assign(season=y) for y in years], ignore_index=True)
    for y in years:
        skill, kind = rng.normal(size=lots), rng.integers(0, 2, lots)
        base = rng.choice([50.0, 100.0, 200.0], lots)
        roster, ladder, left = [], [], dict.fromkeys(teams, 3000.0)
        for i in range(lots):
            step = increment_fn(steps, y)
            value = {t: min(left[t], 150 * np.exp(0.9 * skill[i] + 0.5 * rng.normal())) for t in teams}
            order, price, n = sorted(teams, key=value.get), base[i], 0
            keen = [t for t in order if value[t] >= base[i]]
            while keen and (n == 0 or len(keen) > 1):
                for t in keen:
                    ladder.append((1000 * y + i, t, price, n := n + 1))
                    price += step(price)
                keen = [t for t in keen if value[t] >= price]
            buyer = ladder[-1][1] if n else None
            paid = ladder[-1][2] if n else None
            if buyer:
                left[buyer] -= paid
            roster.append({"playerId": 1000 * y + i, "basePrice": base[i], "auctionPrice": paid, "playsForTeam": buyer,
                           "auctionStatus": "SOLD" if buyer else "UNSOLD", "role": ("BATTER", "BOWLER")[kind[i]]})
        tags = tag_table({1000 * y + i: ("opener",) if kind[i] == 0 else ("pace", "RA") for i in range(lots)})
        rows = AuctionReplayEngine(bids(*ladder), players(*roster), y, 3000, tags, increment_fn(steps, y), min_squad_size=0).replay()
        state, i = rows.attrs, rows["playerId"].to_numpy() - 1000 * y
        venue = {f"venue_{r}_{k}_home": rng.normal(size=len(rows)) for r in ("bat", "bowl") for k in ("impact", "fit")}
        rows = pd.concat([rows, pd.DataFrame({
            "auction_year": y, "skill": skill[i] + 0.2 * rng.normal(size=lots)[i], "ctx_basePrice": base[i], "opener": kind[i] == 0, "pace": kind[i] == 1, **venue,
            "venue_bat_is_missing": 0.0, "venue_bowl_is_missing": 0.0}).astype({"opener": float, "pace": float})], axis=1)
        rows.attrs = dict(state, player_feature_columns=["skill", "ctx_basePrice", *venue], role_columns=roles)
        built.append(rows)
    last, notes = built[-1], built[-1].attrs
    before = pd.concat(built[:-1], ignore_index=True)
    before.attrs = notes
    return before, last, build_encoders(pd.concat([before, last], ignore_index=True)), roles
