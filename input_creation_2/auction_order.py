"""
Establish the order players went under the hammer.

The engine used to do this:

    self.player_df = self.player_df.iloc[::-1].reset_index(drop=True)

i.e. assume the roster CSV arrives newest-first and reverse it.  That
assumption is load-bearing -- `auction_order`, `players_remaining` and
every team's purse trajectory are derived from it, and the auction
adjustment head reads all of them -- and nothing checked it.  A file
that arrived in forward order produced a perfectly well-formed frame
describing an auction that ran backwards.

This module replaces the assumption with a search.  Candidate orderings
are scored against a fact that only holds for the real one: replayed in
true auction order, no team's cumulative spend ever exceeds its purse.
Replayed backwards, the expensive marquee lots settle last, after the
purse has already been drained by the cheap ones, and teams overdraw.

Order of preference:

  1. an explicit ordering column (lot number, timestamp), read in
     whichever direction leaves fewer unaffordable bids; ascending on
     a tie. Listed players who were never called are left out first,
     and rows whose timestamp is stale are then re-placed.
  2. without one, file order or its reverse, by the same test; the
     reverse (the historical assumption) on a tie, with a warning.

The test that decides is `_bid_infeasibility`: every recorded bid must
be affordable from what the bidding team still holds at that lot. The
cumulative purse test (`_overdraft`) described above turned out never to
discriminate -- see resolve_auction_order -- and is kept only as a check
that the prices themselves fit the purse.
"""

import numpy as np
import pandas as pd


# Columns that plausibly carry auction sequence, most explicit first.
# Matched case-insensitively on substrings, so "auctionTimestamp",
# "auction_ts" and "AUCTION TIME" all land on the same rule.
_ORDER_HINTS = [
    "lotnumber", "lot_no", "lotno", "lot",
    "auctionorder", "auction_order", "auctionindex",
    "serial", "srno", "sr_no", "slno",
    "auctiontimestamp", "auctiontime", "auctiondatetime",
    "timestamp", "unixtime", "epoch", "time", "date",
    "setnumber", "setno", "set",
]


def _candidate_order_columns(frame):
    """Columns that could plausibly order the auction, best guess first."""

    found = []

    for hint in _ORDER_HINTS:
        for col in frame.columns:
            key = col.lower().replace(" ", "").replace("-", "")
            if hint in key and col not in found:
                found.append(col)

    # Only keep ones that are actually usable as a sort key: numeric, or
    # parseable as a datetime, and with enough distinct values to order
    # most of the field rather than bucket it.
    usable = []

    for col in found:
        series = frame[col]

        as_num = pd.to_numeric(series, errors="coerce")
        if as_num.notna().mean() > 0.9:
            usable.append((col, as_num))
            continue

        as_dt = pd.to_datetime(series, errors="coerce", format="mixed")
        if as_dt.notna().mean() > 0.9:
            usable.append((col, as_dt.astype("int64")))

    return usable


def _overdraft(frame, max_purse, price_col="auctionPrice",
               team_col="playsForTeam", status_col="auctionStatus"):
    """
    Worst amount by which any team's running spend exceeds its purse,
    replaying `frame` top to bottom.  Zero for a plausible ordering.
    """

    bought = frame[
        frame[status_col].astype(str).str.upper().isin(
            ["SOLD", "RTM", "RETAINED"]
        )
    ]

    if bought.empty:
        return 0.0

    worst = 0.0

    for _, grp in bought.groupby(team_col):
        spend = pd.to_numeric(grp[price_col], errors="coerce").fillna(0).cumsum()
        worst = max(worst, float((spend - max_purse).max()))

    return max(worst, 0.0)


def _monotone_fraction(values):
    """How much of a candidate key is already sorted ascending."""
    arr = np.asarray(values, dtype="float64")
    if len(arr) < 2:
        return 1.0
    return float(np.mean(np.diff(arr) >= 0))


# Statuses settled before the first lot: their spend comes off the purse up
# front, wherever the row happens to sit in the file.
PREAUCTION_STATUSES = ("RETAINED", "TRADED", "DRAFTED")
AUCTION_PAID_STATUSES = ("SOLD", "RTM")

# Stale-timestamp repairs per auction. Was 6, which left known
# mis-placed lots (Deepak Chahar, Akash Deep) in place on the last run.
DEFAULT_MAX_REPAIRS = 20


def _sorted_by(player_df, key):
    return (
        player_df.assign(_k=np.asarray(key))
        .sort_values("_k", kind="mergesort")
        .drop(columns="_k")
        .reset_index(drop=True)
    )


def uncalled_players(player_df, bid_df, key, lead_hours=1.0,
                     status_col="auctionStatus"):
    """
    Which rows are players on the list who were never put up for bidding.

    2025 has 72 of them (James Anderson and Shakib Al Hasan are two): no
    bid, and stamped hours before the first lot that drew one, when the list
    was loaded. No other season's file carries such players. Sorted by their
    stamp they become the first 72 lots, ahead of the marquee set, so every
    real lot looks 72 lots later than it was. No team was ever asked about
    them, so they are not lots, and resolve_auction_order leaves them out.

    `key` is the timestamp column. Keys that are not epoch times (lot
    numbers, sets) mark nobody.
    """
    key = pd.Series(np.asarray(key, dtype="float64"))
    none = np.zeros(len(key), dtype=bool)
    if (bid_df is None or not len(bid_df) or "playerId" not in player_df
            or not key.median() > 1e8):
        return none
    hour = 3600.0 * (1e9 if key.median() > 1e17 else 1.0)
    sound = ~_stale_timestamp_mask(key)
    drew = player_df["playerId"].isin(set(bid_df["playerId"])).to_numpy()
    if not (sound & drew).any():
        return none
    opened = key[sound & drew].min()
    unsold = player_df[status_col].astype(str).str.upper().eq("UNSOLD").to_numpy()
    return sound & unsold & ~drew & (key < opened - lead_hours * hour).to_numpy()


def resolve_auction_order(player_df, max_purse, verbose=True, bid_df=None,
                          max_repairs=DEFAULT_MAX_REPAIRS):
    """
    Return (ordered_frame, decision_dict).

    `decision_dict` records what was chosen and why, so the choice
    shows up in the build log rather than being a silent assumption.

    The direction test is `_bid_infeasibility` whenever the bid ladder
    is given: the shortfall, summed over every bid, between what a team
    bid and what it still held at that point. It is order-sensitive.
    `_overdraft` (cumulative spend against the purse) is not -- no
    team's TOTAL spend exceeds its purse in any order, so it is 0 for
    every permutation and used to decide nothing (review finding M1).
    It is still computed and reported, as a check on the PRICES.

    Without a bid ladder the old purse-overdraft rules apply unchanged.
    """

    forward = player_df.reset_index(drop=True)
    reverse = player_df.iloc[::-1].reset_index(drop=True)

    decision = {
        "overdraft_file_order": _overdraft(forward, max_purse),
        "overdraft_reversed": _overdraft(reverse, max_purse),
        "candidate_columns": [],
        "method": None,
        "column": None,
        "warning": None,
    }

    have_bids = bid_df is not None and len(bid_df) > 0

    def _report(chosen):
        worst = min(decision["overdraft_file_order"], decision["overdraft_reversed"])
        if worst > 0 and not decision["warning"]:
            decision["warning"] = (
                f"total spend overdraws the purse of {max_purse} in BOTH "
                f"directions (best {worst:.0f}); the prices or the purse "
                f"constant are wrong, whatever the order."
            )
        if verbose:
            print(f"  auction order: {decision['method']}", end="")
            if decision["column"]:
                print(f" (column {decision['column']!r})", end="")
            if "bid_infeasibility" in decision:
                print(f" | bid infeasibility {decision['bid_infeasibility']:.0f}",
                      end="")
            print()
            if decision["warning"]:
                print(f"    WARNING: {decision['warning']}")
        return chosen, decision

    # ------------------------------------------------------------------
    # 1. An explicit ordering column, if the file has one.
    # ------------------------------------------------------------------

    for col, key in _candidate_order_columns(player_df):

        uncalled = uncalled_players(player_df, bid_df, key)
        if uncalled.any():
            if verbose:
                print(f"  {uncalled.sum()} listed player(s) never put up for "
                      f"bidding left out")
            player_df = player_df[~uncalled].reset_index(drop=True)
            key = key[~uncalled].reset_index(drop=True)
        n_distinct = int(pd.Series(key).nunique())
        asc = _sorted_by(player_df, key.to_numpy())
        desc = asc.iloc[::-1].reset_index(drop=True)

        entry = {
            "column": col,
            "distinct": n_distinct,
            "never_called": int(uncalled.sum()),
            "already_sorted": round(_monotone_fraction(key), 3),
            "overdraft_ascending": _overdraft(asc, max_purse),
            "overdraft_descending": _overdraft(desc, max_purse),
        }
        if have_bids:
            entry["infeasibility_ascending"] = _bid_infeasibility(
                asc, bid_df, max_purse)
            entry["infeasibility_descending"] = _bid_infeasibility(
                desc, bid_df, max_purse)
        decision["candidate_columns"].append(entry)

        # A usable key must order nearly every player distinctly --
        # a "set number" with 12 values groups lots, it does not
        # sequence them, and sorting by it shuffles within each set.
        if n_distinct < 0.9 * len(player_df):
            continue

        decision["column"] = col

        if not have_bids:
            # Legacy rule: the purse test, which can only reject a
            # direction when the prices themselves overdraw.
            if entry["overdraft_ascending"] == 0 or (
                    entry["overdraft_ascending"] <= entry["overdraft_descending"]):
                decision["method"] = "column_ascending"
                return _report(asc)
            decision["method"] = "column_descending"
            return _report(desc)

        # Ascending wins ties: a timestamp or lot number read forwards
        # is the natural reading of the column.
        if entry["infeasibility_descending"] < entry["infeasibility_ascending"]:
            chosen, direction = desc, "descending"
            before = entry["infeasibility_descending"]
            sorted_key = np.sort(key.to_numpy())[::-1]
        else:
            chosen, direction = asc, "ascending"
            before = entry["infeasibility_ascending"]
            sorted_key = np.sort(key.to_numpy())
        decision["method"] = f"column_{direction}"
        decision["bid_infeasibility"] = before

        if before > 0 or _late_edits(sorted_key).any():
            repaired, info = repair_stale_order(
                chosen, bid_df, max_purse, sorted_key,
                verbose=verbose, max_repairs=max_repairs,
            )
            after = _bid_infeasibility(repaired, bid_df, max_purse)
            decision["stale_repair"] = info
            decision["bid_infeasibility_after"] = after
            if after <= before:
                decision["method"] = f"column_{direction}_repaired"
                decision["bid_infeasibility"] = after
                chosen = repaired
            if after > 0:
                decision["warning"] = (
                    f"{after:.0f} lakh of bids remain unaffordable after "
                    f"repair; team_state around those lots is approximate."
                )
        return _report(chosen)

    # ------------------------------------------------------------------
    # 2. No usable column: pick a direction of the file itself.
    # ------------------------------------------------------------------

    if have_bids:
        inf_fwd = _bid_infeasibility(forward, bid_df, max_purse)
        inf_rev = _bid_infeasibility(reverse, bid_df, max_purse)
        decision.update(infeasibility_file_order=inf_fwd,
                        infeasibility_reversed=inf_rev)
        if inf_fwd < inf_rev:
            decision["method"] = "file_order"
            decision["bid_infeasibility"] = inf_fwd
            chosen = forward
        else:
            decision["method"] = "reversed_file_order"
            decision["bid_infeasibility"] = inf_rev
            chosen = reverse
            if inf_fwd == inf_rev:
                decision["warning"] = (
                    "both directions are equally feasible against the bid "
                    "ladder; keeping the historical reversal. Add an explicit "
                    "lot-number or timestamp column to settle this."
                )
        return _report(chosen)

    over_forward = decision["overdraft_file_order"]
    over_reverse = decision["overdraft_reversed"]

    if over_reverse == 0 and over_forward > 0:
        decision["method"] = "reversed_file_order"
        chosen = reverse
    elif over_forward == 0 and over_reverse > 0:
        decision["method"] = "file_order"
        chosen = forward
    elif over_forward == 0 and over_reverse == 0:
        decision["method"] = "reversed_file_order"
        decision["warning"] = (
            "no bid ladder given and the purse test cannot distinguish the "
            "two directions; keeping the historical reversal."
        )
        chosen = reverse
    else:
        decision["method"] = "reversed_file_order"
        decision["warning"] = (
            f"NEITHER direction satisfies the purse constraint "
            f"(file {over_forward:.0f}, reversed {over_reverse:.0f} over "
            f"a purse of {max_purse}). The prices, the purse or the "
            f"roster is wrong -- team_state features from this year are "
            f"not trustworthy."
        )
        chosen = reverse if over_reverse <= over_forward else forward

    return _report(chosen)


def describe_order_candidates(player_df, max_purse):
    """
    Inspect what ordering evidence a roster file actually contains.

    Run this once per year's CSV when adding a new season, before
    trusting the automatic choice.
    """

    _, decision = resolve_auction_order(player_df, max_purse, verbose=False)

    print(f"file order overdraft : {decision['overdraft_file_order']:.0f}")
    print(f"reversed   overdraft : {decision['overdraft_reversed']:.0f}")
    print(f"chosen               : {decision['method']} {decision['column'] or ''}")

    if decision["candidate_columns"]:
        print("\ncandidate ordering columns:")
        print(pd.DataFrame(decision["candidate_columns"]).to_string(index=False))
    else:
        print(
            "\nno candidate ordering column found. Columns available:\n  "
            + ", ".join(map(str, player_df.columns))
        )

    return decision


# ---------------------------------------------------------------------------
# Order-sensitive validity: can every recorded bid actually be paid for?
# ---------------------------------------------------------------------------

def _purse_walk(frame, bid_df, max_purse, team_col="playsForTeam",
                price_col="auctionPrice", status_col="auctionStatus"):
    """
    Replay `frame` top to bottom and yield, per row, the total shortfall
    of the bids placed on that lot: sum over bidding teams of
    max(0, highest bid - purse held at that point).

    Pre-auction spend (RETAINED, TRADED, DRAFTED) comes off every purse
    BEFORE the first lot, wherever those rows sit in the file. They are
    settled before the auction starts; charging them at their file
    position (and DRAFTED never, as before) left teams holding money
    they had already committed.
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

    This is the test `_overdraft` was meant to be and is not. `_overdraft`
    compares each team's CUMULATIVE spend against its purse; because no
    team's total spend ever exceeds its purse, that quantity is zero for
    every permutation of the roster, so it can never reject an ordering.

    A bid is different. When a team bids X on a lot, it must hold at least
    X at that instant. Move an expensive lot from the start of the auction
    to the end and its underbidders are suddenly bidding crores they have
    already spent -- which is exactly what a stale `updatedTime` does. That
    is order-sensitive, so it discriminates.

    Returns 0.0 when nothing in the ordering is impossible.
    """
    if bid_df is None or not len(bid_df):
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
    import numpy as _np
    import pandas as _pd

    v = _pd.to_numeric(_pd.Series(_np.asarray(key, dtype="float64")),
                       errors="coerce")
    if v.notna().sum() < 3:
        return _np.zeros(len(v), dtype=bool)

    # Heuristic unit detection: seconds since epoch vs nanoseconds.
    span = float(v.max() - v.min())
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
    return out.drop(columns=ids), {"stale_rows": int(stale.sum()), "moved": moved}


def _infeasible_player_mask(frame, bid_df, max_purse,
                            team_col="playsForTeam",
                            price_col="auctionPrice",
                            status_col="auctionStatus"):
    """
    Which rows carry a bid the bidding team could not have afforded.

    Same walk as `_bid_infeasibility`, but it attributes the shortfall to
    the lot rather than summing it, so the repair knows which rows to move.
    """
    if bid_df is None or not len(bid_df):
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
