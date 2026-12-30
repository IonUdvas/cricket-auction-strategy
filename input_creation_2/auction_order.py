"""
The order in which the players were called.

The rosters carry the time each record was last changed. For most players that is the moment of
sale, but some records were edited later, so sorting by it puts a few players (Rishabh Pant in
2025, the dearest sale of all) at the end of the auction. The check is that every recorded bid can
be paid for: a team that bids X must still hold X at that moment. Players whose time cannot be
right are put back at the latest place where all bids can be paid.
"""

import numpy as np
import pandas as pd

TIME = "updatedTime"
PREAUCTION_STATUSES = ("RETAINED", "TRADED", "DRAFTED")
AUCTION_PAID_STATUSES = ("SOLD", "RTM")
DEFAULT_MAX_REPAIRS = 20


def _times(frame):
    """The time column as numbers (seconds or nanoseconds since 1970)."""
    if TIME not in frame:
        raise ValueError(f"the roster has no {TIME!r} column, so the order of the players is unknown")
    number = pd.to_numeric(frame[TIME], errors="coerce")
    if number.notna().mean() > 0.9:
        return number
    date = pd.to_datetime(frame[TIME], errors="coerce", format="mixed")
    if date.notna().mean() > 0.9:
        return date.astype("int64")
    raise ValueError(f"the roster's {TIME!r} column cannot be read as times")


def uncalled_players(player_df, bid_df, key, lead_hours=1.0):
    """
    Which rows are players on the list who were never put up for bidding: no bid, unsold, and
    stamped hours before the first player who drew a bid, when the list was loaded. 2025 has 72 of
    them (James Anderson and Shakib Al Hasan are two). By their times they would open the auction
    and every real player would look 72 places later than he was. No team was asked about them, so
    they are left out. key: the times; numbers that are no times mark nobody.
    """
    key = pd.Series(np.asarray(key, dtype="float64"))
    none = np.zeros(len(key), dtype=bool)
    if not len(bid_df) or not key.median() > 1e8:
        return none
    hour = 3600.0 * (1e9 if key.median() > 1e17 else 1.0)
    sound = ~_stale_timestamp_mask(key)
    drew = player_df["playerId"].isin(set(bid_df["playerId"])).to_numpy()
    if not (sound & drew).any():
        return none
    opened = key[sound & drew].min()
    unsold = player_df["auctionStatus"].astype(str).str.upper().eq("UNSOLD").to_numpy()
    return sound & unsold & ~drew & (key < opened - lead_hours * hour).to_numpy()


def resolve_auction_order(player_df, max_purse, bid_df, as_recorded=False, max_repairs=DEFAULT_MAX_REPAIRS, verbose=True):
    """
    (rows in the order they were called, {"method", "warning", "bid_infeasibility", "moved"}).
    as_recorded: the times are known to be right (seasons.CALLED_IN_TIME_ORDER), so nothing is
    left out or moved.
    """
    key = _times(player_df)
    if not as_recorded:
        uncalled = uncalled_players(player_df, bid_df, key)
        if uncalled.any() and verbose:
            print(f"  {uncalled.sum()} listed player(s) never put up for bidding left out")
        player_df, key = player_df[~uncalled].reset_index(drop=True), key[~uncalled].reset_index(drop=True)
    if key.nunique() < 0.9 * len(player_df):
        raise ValueError(f"too many players share a time in {TIME!r} to say who was called first")
    out = player_df.iloc[np.argsort(key.to_numpy(), kind="stable")].reset_index(drop=True)
    left, method, moved, key = _bid_infeasibility(out, bid_df, max_purse), "recorded times", [], np.sort(key.to_numpy())
    if not as_recorded and (left > 0 or _late_edits(key).any()):
        repaired, moved = repair_stale_order(out, bid_df, max_purse, key, max_repairs=max_repairs, verbose=verbose)
        after = _bid_infeasibility(repaired, bid_df, max_purse)
        if after <= left:
            out, left, method = repaired, after, "recorded times, late edits put back"
    warning = (f"{left:.0f} lakh of bids still cannot be paid for in this order, so the squads around those "
               f"players are approximate") if left > 0 else None
    if verbose:
        print(f"  auction order: {method}" + (f" | {warning}" if warning else ""))
    return out, {"method": method, "warning": warning, "bid_infeasibility": left, "moved": moved}


def _purse_walk(frame, bid_df, max_purse, team_col="playsForTeam",
                price_col="auctionPrice", status_col="auctionStatus"):
    """
    Replay `frame` top to bottom and yield, per row, the total shortfall
    of the bids placed on that lot: sum over bidding teams of
    max(0, highest bid - purse held at that point).

    Pre-auction spend (RETAINED, TRADED, DRAFTED) comes off every purse
    BEFORE the first lot, wherever those rows sit in the file.
    """
    need = _bid_requirements(bid_df)

    purse = {}
    for t in set(frame[team_col].dropna()) | {
            t for v in need.values() for t, _ in v}:
        purse[t] = float(max_purse)

    status = frame[status_col].astype(str).str.upper().to_numpy()
    prices = pd.to_numeric(frame[price_col], errors="coerce").to_numpy()
    teams = frame[team_col].to_numpy()
    pids = (frame["playerId"].to_numpy() if "playerId" in frame.columns
            else np.full(len(frame), None))

    pre = np.isin(status, PREAUCTION_STATUSES)
    for i in np.flatnonzero(pre):
        if teams[i] in purse and prices[i] == prices[i]:
            purse[teams[i]] -= float(prices[i])

    paid = np.isin(status, AUCTION_PAID_STATUSES)
    for i in range(len(frame)):
        short = 0.0
        if not pre[i]:
            for team, amount in need.get(pids[i], ()):
                if team in purse and purse[team] < amount - 1e-9:
                    short += amount - purse[team]
            if paid[i] and teams[i] in purse and prices[i] == prices[i]:
                purse[teams[i]] -= float(prices[i])
        yield short


def _bid_infeasibility(frame, bid_df, max_purse, team_col="playsForTeam",
                       price_col="auctionPrice", status_col="auctionStatus"):
    """
    Total shortfall, in lakh, over every bid a team could not have afforded
    when `frame` is replayed top to bottom.

    When a team bids X it must hold at least X at that moment. Moving a dear player to the end
    makes the teams that lost him bid money they had already spent.

    Returns 0.0 when nothing in the ordering is impossible.
    """
    if not len(bid_df):
        return 0.0
    return float(sum(_purse_walk(frame, bid_df, max_purse, team_col,
                                 price_col, status_col)))


def _stale_timestamp_mask(key, window_days=4.0):
    """
    Which timestamp values sit outside the auction's own window.

    An IPL auction runs over one to three days, so the honest timestamps
    form a tight cluster. `updatedTime` is a record-modified time, though,
    so any row touched afterwards -- a profile edit, a later re-scrape --
    carries a timestamp days or years away and sorts to the end of the
    auction. Rishabh Pant's 2025 record reads 2025-11-27 against an auction
    held on 2024-11-24, which placed the most expensive lot in IPL history
    dead last, after LSG had spent its purse.

    Measured against the MEDIAN rather than the mean or the range: the
    stale rows are exactly the outliers, so any statistic they can drag is
    the wrong one to compare them against.
    """
    v = pd.to_numeric(pd.Series(np.asarray(key, dtype="float64")),
                       errors="coerce")
    if v.notna().sum() < 3:
        return np.zeros(len(v), dtype=bool)

    # Seconds or nanoseconds since 1970.
    scale = 1e9 if v.median() > 1e17 else 1.0
    window = window_days * 86400.0 * scale

    med = float(v.median())
    return (v - med).abs().to_numpy() > window


def _late_edits(key, gap_hours=6.0, max_share=0.05):
    """
    Sound-looking timestamps that are record edits made after the auction:
    the last few rows, cut off from everything before them by a long gap.

    Four 2025 rows are stamped 08:04 the morning after the auction, 15 hours
    after its last lot (Bhuvneshwar Kumar and Deepak Chahar among them).
    The nights between auction days separate far more rows than `max_share`.
    """
    v = np.asarray(key, dtype="float64")
    out = np.zeros(len(v), dtype=bool)
    if len(v) < 3 or not np.nanmedian(v) > 1e8:
        return out
    gap = gap_hours * 3600.0 * (1e9 if np.nanmedian(v) > 1e17 else 1.0)
    sound = np.flatnonzero(np.isfinite(v) & ~_stale_timestamp_mask(v))
    order = sound[np.argsort(v[sound], kind="mergesort")]
    cuts = np.flatnonzero(np.diff(v[order]) > gap)
    if len(cuts) and len(order) - cuts[-1] - 1 <= max_share * len(order):
        out[order[cuts[-1] + 1:]] = True
    return out


def _place(out, row, bid_df, max_purse):
    """
    (`out` with `row` inserted, position, infeasibility there): the LATEST
    position with the least infeasibility.

    Coarse-to-fine: every position is an O(n) test, so a stride pass is
    followed by a refinement around its winner. The infeasibility of the
    row's own bids only grows with position; other lots' shortfalls can
    only shrink when a purchase moves later.
    """
    def score(pos):
        cand = pd.concat([out.iloc[:pos], row.to_frame().T, out.iloc[pos:]],
                         ignore_index=True)
        return _bid_infeasibility(cand, bid_df, max_purse)

    n = len(out)
    stride = max(1, n // 24)
    best_pos, best_bad = 0, np.inf
    for pos in sorted({*range(0, n + 1, stride), n}):
        bad = score(pos)
        if bad <= best_bad + 1e-9:
            best_bad, best_pos = min(bad, best_bad), pos
    for pos in range(max(0, best_pos - stride), min(n, best_pos + stride) + 1):
        bad = score(pos)
        if bad < best_bad - 1e-9 or (bad <= best_bad + 1e-9 and pos > best_pos):
            best_bad, best_pos = min(bad, best_bad), pos
    placed = pd.concat([out.iloc[:best_pos], row.to_frame().T, out.iloc[best_pos:]],
                       ignore_index=True)
    return placed, best_pos, best_bad


def repair_stale_order(frame, bid_df, max_purse, key, window_days=4.0,
                       verbose=True, max_repairs=DEFAULT_MAX_REPAIRS):
    """
    Re-place rows whose ordering timestamp is not the moment of sale.

    First the rows whose stamp says so: outside the auction window, or
    edited after it ended (_late_edits). They are taken out together and put
    back most expensive first, because an expensive lot constrains the
    trajectory of every cheaper one, each at the LATEST position where every
    recorded bid can still be paid for. Latest is the weakest claim the data
    supports: "no later than this", not an assumption that edited records
    were marquee lots.

    Then, while some bid still cannot be paid for, the lots it fell on are
    re-placed the same way: a stamp inside the window can be wrong too. This
    runs after the first step, because one misplaced star makes other lots
    look impossible, and those were right where they were.
    """
    stale = _stale_timestamp_mask(key, window_days) | _late_edits(key)
    ids = "_row"
    out = frame.reset_index(drop=True).assign(**{ids: np.arange(len(frame))})
    moved = {}

    def by_price(mask):
        rows = out.loc[mask]
        rank = pd.to_numeric(rows["auctionPrice"], errors="coerce")
        return rows.loc[rank.sort_values(ascending=False, na_position="last",
                                         kind="mergesort").index]

    if stale.any():
        dirty = by_price(stale)
        out = out.loc[~stale].reset_index(drop=True)
        for _, row in dirty.iterrows():
            out, pos, bad = _place(out, row, bid_df, max_purse)
            moved[row[ids]] = (row.get("playerName"), pos, bad)

    bad = _bid_infeasibility(out, bid_df, max_purse)
    moves = 0
    while bad > 0 and moves < max_repairs:
        # every lot with an impossible bid is a candidate, and so is every
        # row placed above: whichever single move helps most is made
        short = _infeasible_player_mask(out, bid_df, max_purse)
        options = []
        for _, row in by_price(short | out[ids].isin(moved).to_numpy()).iterrows():
            rest = out[out[ids] != row[ids]].reset_index(drop=True)
            options.append((*_place(rest, row, bid_df, max_purse), row))
        best = min(options, key=lambda o: o[2])
        if best[2] >= bad - 1e-9:
            break
        out, pos, bad, row = best
        moved[row[ids]] = (row.get("playerName"), pos, bad)
        moves += 1

    moved = list(moved.values())
    if verbose and moved:
        print(f"    stale-timestamp repair: {len(moved)} row(s) re-placed")
        for name, pos, left in moved:
            print(f"      {name!r} -> position {pos} "
                  f"(residual infeasibility {left:.0f})")
    return out.drop(columns=ids), moved


def _infeasible_player_mask(frame, bid_df, max_purse,
                            team_col="playsForTeam",
                            price_col="auctionPrice",
                            status_col="auctionStatus"):
    """
    Which rows carry a bid the bidding team could not have afforded.

    Same walk as `_bid_infeasibility`, but it attributes the shortfall to
    the lot rather than summing it, so the repair knows which rows to move.
    """
    if not len(bid_df):
        return np.zeros(len(frame), dtype=bool)
    return np.fromiter(
        (s > 0 for s in _purse_walk(frame, bid_df, max_purse, team_col,
                                    price_col, status_col)),
        dtype=bool, count=len(frame),
    )


_BID_REQ_CACHE = {}


def _bid_requirements(bid_df):
    """
    playerId -> [(team, highest bid that team placed on him)].

    Cached on the identity of the bid frame. Both feasibility walks call
    this once per candidate position, and rebuilding it is a groupby over
    every bid in the auction -- which made the repair search quadratic in
    the wrong variable.
    """
    key = id(bid_df)
    hit = _BID_REQ_CACHE.get(key)
    if hit is not None and hit[0] is bid_df:
        return hit[1]

    need = {}
    for pid_, grp in bid_df.groupby("playerId"):
        by_team = grp.groupby("Team")["BidAmount"].max()
        need[pid_] = [(t, float(v)) for t, v in by_team.items() if v == v]

    _BID_REQ_CACHE.clear()
    _BID_REQ_CACHE[key] = (bid_df, need)
    return need
