"""
As-of-date T20 player statistics, computed from Cricsheet-derived ball-by-ball
data (pipelines/build_bbb.py).

Design notes
------------
1. **Everything is keyed on `person_id`, never on a name.**  Names are carried
   only as display labels.  This is what makes "KL Rahul" / "Lokesh Rahul" one
   player and the two "Amit Mishra"s two players.

2. **Deliveries are folded to player-innings once, up front.**  A T20 innings
   has ~11 batters and ~6 bowlers, so the delivery table (millions of rows)
   collapses to a few hundred thousand.  Every later query runs against that.

3. **As-of queries are cumulative-sum lookups, not dataframe slices.**  For each
   player we hold their innings in date order together with the running totals,
   so "career to date D" is one `searchsorted` plus an array index -- O(log n),
   no copying, and provably identical to filtering-then-summing.

4. **Strictly `< as_of_date`.**  A match played *on* the auction date is not
   included.  This is the leakage boundary and it is tested.
"""

import numpy as np
import pandas as pd

PHASES = ("powerplay", "middle", "death")


# ---------------------------------------------------------------------------
# Per-player cumulative store
# ---------------------------------------------------------------------------

class _AsOfIndex:
    """
    Cumulative totals for one player, in date order.

    `dates` is sorted ascending.  `cum[q][k]` is the total of quantity `q` over
    the player's first `k` innings.  `cum[q][0]` is 0, so an empty career and a
    date before the player's debut both fall out naturally.
    """

    __slots__ = ("dates", "cum")

    def __init__(self, dates, cum):
        self.dates = dates
        self.cum = cum

    def upto(self, ts):
        k = int(np.searchsorted(self.dates, ts, side="left"))
        return {q: float(arr[k]) for q, arr in self.cum.items()}

    def window(self, ts, n_matches, match_key="new_match"):
        """
        Totals over the player's most recent `n_matches` matches before `ts`.

        Recent form is a trailing window, not a career total, and the window
        has to be counted in *matches* rather than innings: a bowler who did
        not bat in three of his last twenty games has seventeen batting
        innings in those twenty matches, and counting innings would silently
        reach back an extra three games for him and not for an opener.

        `cum[match_key]` is the running distinct-match count, so the start of
        the window is the first innings whose running count exceeds
        (matches_so_far - n_matches).  That is one searchsorted on an array
        that is monotone by construction, and the subtraction of two prefix
        sums is exact -- no re-summing, no slicing.
        """
        k = int(np.searchsorted(self.dates, ts, side="left"))
        if k == 0:
            return {q: 0.0 for q in self.cum}
        counts = self.cum[match_key]
        target = counts[k] - n_matches
        if target <= 0:
            return {q: float(arr[k]) for q, arr in self.cum.items()}
        # counts is non-decreasing; the window opens at the first innings
        # belonging to the (target+1)-th match.
        start = int(np.searchsorted(counts[: k + 1], target, side="right")) - 1
        start = max(start, 0)
        return {q: float(arr[k] - arr[start]) for q, arr in self.cum.items()}

    def since(self, ts, from_ts):
        """Totals over [from_ts, ts) -- e.g. one named season."""
        k = int(np.searchsorted(self.dates, ts, side="left"))
        j = int(np.searchsorted(self.dates, from_ts, side="left"))
        j = min(j, k)
        return {q: float(arr[k] - arr[j]) for q, arr in self.cum.items()}

def _build_index(frame, key_col, quantity_cols):
    """
    frame          : player-innings rows, already sorted by (date, match, innings)
    key_col        : the player id column
    quantity_cols  : columns to accumulate

    Returns dict: person_id -> _AsOfIndex
    """
    if len(frame) == 0:
        return {}

    order = np.argsort(frame[key_col].to_numpy(), kind="stable")
    ids = frame[key_col].to_numpy()[order]
    dates = frame["match_date"].to_numpy()[order]

    values = {
        q: frame[q].to_numpy(dtype=np.float64)[order] for q in quantity_cols
    }

    # Group boundaries in the id-sorted array.
    boundaries = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    starts = boundaries
    ends = np.r_[boundaries[1:], len(ids)]

    out = {}
    for s, e in zip(starts, ends):
        d = dates[s:e]
        # Stable-sorting by id preserved the original date ordering, but assert
        # it rather than trust it: every as-of query depends on this.
        if not np.all(d[:-1] <= d[1:]):
            sub = np.argsort(d, kind="stable")
            d = d[sub]
            cum = {
                q: np.r_[0.0, np.cumsum(v[s:e][sub])] for q, v in values.items()
            }
        else:
            cum = {q: np.r_[0.0, np.cumsum(v[s:e])] for q, v in values.items()}
        out[ids[s]] = _AsOfIndex(d, cum)
    return out


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------

BAT_QUANTITIES = (
    "runs", "balls", "fours", "sixes", "outs", "innings", "new_match",
    *(f"{q}_{ph}" for ph in PHASES for q in ("runs", "balls")),
)
BOWL_QUANTITIES = (
    "balls", "runs", "wickets", "dots", "innings", "new_match",
    *(f"{q}_{ph}" for ph in PHASES for q in ("balls", "runs")),
)
FIELD_QUANTITIES = ("catches", "stumpings")


class PlayerStatsAggregator:
    """
    Parameters
    ----------
    deliveries : DataFrame
        Output of pipelines.build_bbb (deliveries.parquet).
    competitions : iterable of str, optional
        Restrict to these `competition` values.  `None` uses everything.
    fielding : DataFrame, optional
        fielding.parquet, for the catches and stumpings.
    """

    def __init__(self, deliveries, competitions=None, fielding=None):
        required = {
            "match_id", "match_date", "competition", "innings",
            "striker_id", "non_striker_id", "bowler_id", "player_out_id",
            "player_out_counts", "runs_batter", "runs_conceded_bowler",
            "ball_faced", "legal_ball", "is_four", "is_six", "byes", "legbyes",
            "bowler_credited", "phase",
        }
        missing = required - set(deliveries.columns)
        if missing:
            raise ValueError(
                f"deliveries frame is missing required columns: {sorted(missing)}"
            )

        d = deliveries
        if competitions is not None:
            d = d[d["competition"].isin(list(competitions))]
            if len(d) == 0:
                raise ValueError(f"no deliveries for competitions={competitions!r}")

        dates = pd.to_datetime(d["match_date"]).to_numpy()
        if pd.isna(dates).any():
            n = int(pd.isna(dates).sum())
            raise ValueError(
                f"{n} deliveries have a null match_date; fix the build step "
                f"rather than silently dropping them here"
            )

        # One global vocabulary for person ids.  Every fold below works on
        # int32 codes rather than Python strings: at a few million deliveries
        # the string columns alone are the difference between fitting in memory
        # and not, and factorising once means each fold is a bincount rather
        # than a hash join.
        cols = ("striker_id", "non_striker_id", "bowler_id", "player_out_id")
        stacked = pd.concat([d[c] for c in cols], ignore_index=True)
        codes, vocab = pd.factorize(stacked, use_na_sentinel=True)
        n = len(d)
        self._vocab = list(vocab)
        self._code_of = {pid_: i for i, pid_ in enumerate(self._vocab)}
        ids = {c: codes[i * n:(i + 1) * n].astype(np.int32)
               for i, c in enumerate(cols)}
        del stacked, codes

        # Match ids likewise; only their grouping matters, never their value.
        match_codes = pd.factorize(d["match_id"], use_na_sentinel=False)[0].astype(np.int32)

        cooked = {
            "dates": dates,
            "match": match_codes,
            "innings": d["innings"].to_numpy().astype(np.int16),
            "phase": d["phase"].to_numpy(),
            **ids,
        }

        self._bat_innings = self._fold_batting(d, cooked)
        self._bowl_innings = self._fold_bowling(d, cooked)

        self._bat = _build_index(self._bat_innings, "player_code", BAT_QUANTITIES)
        self._bowl = _build_index(self._bowl_innings, "player_code", BOWL_QUANTITIES)

        # Distinct matches/innings across both roles, counted exactly rather
        # than inferred from the two role counts (a player who both bats and
        # bowls in a match must count once).
        self._appear_innings = self._fold_appearances(
            self._bat_innings, self._bowl_innings
        )
        self._appear = _build_index(
            self._appear_innings, "player_code", ("new_match", "innings")
        )

        self._field_innings = self._fold_fielding(d, fielding, cooked)
        self._field = (
            _build_index(self._field_innings, "player_code", FIELD_QUANTITIES)
            if self._field_innings is not None else {}
        )

    # -- folding -----------------------------------------------------------
    #
    # Every fold collapses delivery-level arrays to one row per
    # (player, match, innings) using integer group codes and np.bincount.
    # pandas groupby on a few million rows with a dozen derived columns costs
    # several gigabytes of intermediates; this costs one float array per
    # quantity and runs in seconds.

    @staticmethod
    def _codes(player_codes, match_codes, innings_nos):
        """Dense group code for (player, match, innings)."""
        if len(player_codes) == 0:
            return np.empty(0, dtype=np.int64), 0
        key = (
            player_codes.astype(np.int64) * (int(match_codes.max()) + 1)
            + match_codes
        ) * 8 + innings_nos.astype(np.int64)
        codes, _ = pd.factorize(key, use_na_sentinel=False)
        return codes.astype(np.int64), int(codes.max()) + 1

    @staticmethod
    def _first_index(codes, ngroups):
        """Index of the first row belonging to each group."""
        first = np.full(ngroups, -1, dtype=np.int64)
        order = np.arange(len(codes) - 1, -1, -1)
        first[codes[order]] = order
        return first

    @classmethod
    def _fold(cls, player_codes, match_codes, innings_nos, dates, quantities):
        codes, ng = cls._codes(player_codes, match_codes, innings_nos)
        if ng == 0:
            return pd.DataFrame(
                {c: np.empty(0) for c in
                 ["player_code", "match_code", "innings_no", "match_date",
                  *quantities]}
            )
        first = cls._first_index(codes, ng)
        out = {
            "player_code": player_codes[first],
            "match_code": match_codes[first],
            "innings_no": innings_nos[first],
            "match_date": dates[first],
        }
        for name, values in quantities.items():
            out[name] = np.bincount(codes, weights=values, minlength=ng)
        return pd.DataFrame(out)

    @classmethod
    def _fold_batting(cls, d, c):
        phase = c["phase"]
        runs = d["runs_batter"].to_numpy(dtype=np.float64)
        balls = d["ball_faced"].to_numpy().astype(np.float64)
        fours = d["is_four"].to_numpy().astype(np.float64)
        sixes = d["is_six"].to_numpy().astype(np.float64)

        q = {
            "runs": runs,
            "balls": balls,
            "fours": fours,
            "sixes": sixes,
        }
        for ph in PHASES:
            m = (phase == ph).astype(np.float64)
            q[f"runs_{ph}"] = runs * m
            q[f"balls_{ph}"] = balls * m

        striker = c["striker_id"]
        valid = striker >= 0
        scored = cls._fold(
            striker[valid], c["match"][valid], c["innings"][valid],
            c["dates"][valid], {k: v[valid] for k, v in q.items()},
        )

        # Dismissals come from `player_out_id`, not from "was on strike": a
        # batter run out at the non-striker's end is dismissed on a delivery
        # they never faced, and must still be counted.
        out_mask = (
            (c["player_out_id"] >= 0)
            & d["player_out_counts"].to_numpy().astype(bool)
        )
        outs = cls._fold(
            c["player_out_id"][out_mask], c["match"][out_mask],
            c["innings"][out_mask], c["dates"][out_mask],
            {"outs": np.ones(int(out_mask.sum()), dtype=np.float64)},
        )

        # A batting innings is any innings the player came to the crease in --
        # as striker, as non-striker, or by being dismissed there.
        ap_player = np.concatenate([striker, c["non_striker_id"]])
        keep = ap_player >= 0
        appear = cls._fold(
            ap_player[keep],
            np.tile(c["match"], 2)[keep],
            np.tile(c["innings"], 2)[keep],
            np.tile(c["dates"], 2)[keep],
            {"innings": np.ones(int(keep.sum()), dtype=np.float64)},
        )
        appear["innings"] = 1.0
        del ap_player, keep

        keys = ["player_code", "match_code", "innings_no"]
        merged = (
            appear.merge(scored.drop(columns="match_date"), on=keys, how="left")
                  .merge(outs.drop(columns="match_date"), on=keys, how="left")
        )
        num = [x for x in merged.columns if x not in (*keys, "match_date")]
        merged[num] = merged[num].fillna(0.0)
        return _finalise(merged)

    @classmethod
    def _fold_bowling(cls, d, c):
        phase = c["phase"]
        legal = d["legal_ball"].to_numpy().astype(np.float64)
        runs = d["runs_conceded_bowler"].to_numpy(dtype=np.float64)
        wkts = d["bowler_credited"].to_numpy().astype(np.float64)

        # A bowler's dot ball: a legal delivery from which nothing is charged
        # to the bowler.  Byes and leg-byes are never charged, so they leave
        # the ball a dot for the bowler even though the batting side scored.
        dots = (
            legal.astype(bool)
            & (d["runs_batter"].to_numpy() == 0)
            & ((d["byes"].to_numpy() + d["legbyes"].to_numpy()) == 0)
        ).astype(np.float64)

        q = {
            "balls": legal,
            "runs": runs,
            "wickets": wkts,
            "dots": dots,
        }
        for ph in PHASES:
            m = (phase == ph).astype(np.float64)
            q[f"balls_{ph}"] = legal * m
            q[f"runs_{ph}"] = runs * m

        bowler = c["bowler_id"]
        valid = bowler >= 0
        folded = cls._fold(
            bowler[valid], c["match"][valid], c["innings"][valid],
            c["dates"][valid], {k: v[valid] for k, v in q.items()},
        )

        folded["innings"] = 1.0
        return _finalise(folded)

    @classmethod
    def _fold_appearances(cls, bat_innings, bowl_innings):
        cols = ["player_code", "match_code", "innings_no", "match_date"]
        both = pd.concat(
            [bat_innings[cols], bowl_innings[cols]], ignore_index=True
        ).drop_duplicates(["player_code", "match_code", "innings_no"])
        both["innings"] = 1.0
        return _finalise(both)

    def _fold_fielding(self, d, fielding, c):
        if fielding is None or len(fielding) == 0:
            return None
        f = fielding.dropna(subset=["fielder_id"])
        if len(f) == 0:
            return None

        # A pure fielder (a specialist keeper who neither batted nor bowled in
        # a match) never appears in the delivery columns, so extend the
        # vocabulary rather than dropping them.
        for pid_ in f["fielder_id"].unique():
            if pid_ not in self._code_of:
                self._code_of[pid_] = len(self._vocab)
                self._vocab.append(pid_)

        # Restricting to `competitions` filters deliveries but not the fielding
        # frame the caller handed us, so drop whole matches this view excludes.
        # That is intended narrowing, not a data fault. It must happen before
        # the codes below are built: every array from here on is positional.
        f = f[f["match_id"].isin(set(d["match_id"].unique()))]
        if len(f) == 0:
            return None

        match_lookup = pd.DataFrame({
            "match_id": d["match_id"].to_numpy(),
            "innings": c["innings"],
            "match_code": c["match"],
            "match_date": c["dates"],
        }).drop_duplicates(["match_id", "innings"])
        f = f.merge(match_lookup, on=["match_id", "innings"], how="left")

        # What is left is a fielding row in a match we kept but an innings with
        # no deliveries. It merges to null, and astype(np.int32) on a null
        # match_code yields INT_MIN rather than raising -- the catches survive,
        # attached to a nonexistent match on a NaT date. Refuse rather than
        # guess; the usual cause is super-overs dropped from deliveries but not
        # from fielding.
        unmatched = int(f["match_code"].isna().sum())
        if unmatched:
            sample = (f.loc[f["match_code"].isna(), ["match_id", "innings"]]
                      .drop_duplicates().head(5).to_dict("records"))
            raise ValueError(
                f"{unmatched} fielding rows sit in a kept match but an innings "
                f"with no deliveries, e.g. {sample}. deliveries and fielding "
                f"were filtered inconsistently at build time; rebuild with "
                f"pipelines/build_bbb.py rather than dropping them here."
            )

        player_code = f["fielder_id"].map(self._code_of).to_numpy().astype(np.int32)

        kind = f["kind"].astype(str).str.lower().to_numpy()
        folded = self._fold(
            player_code,
            f["match_code"].to_numpy().astype(np.int32),
            f["innings"].to_numpy().astype(np.int16),
            f["match_date"].to_numpy(),
            {
                # A caught-and-bowled carries no separate fielder, so it never
                # reaches this table -- it is the bowler's own catch.
                "catches": (kind == "caught").astype(np.float64),
                "stumpings": (kind == "stumped").astype(np.float64),
            },
        )
        return _finalise(folded)

    # -- queries -----------------------------------------------------------

    def get_player_stats(self, player_id, as_of_date, recent_matches=None):
        """
        The totals of `player_id` strictly before `as_of_date`:

            {"matches", "batting": {...}, "bowling": {...}, "fielding": {...}}

        and, when `recent_matches` is given, "recent": the batting and bowling totals of that many
        last matches.  A player without a record gets zeros.
        """
        ts = pd.Timestamp(as_of_date).to_datetime64()
        code = self._code_of.get(player_id)

        def totals(store, quantities, window=None):
            index = store.get(code)
            if index is None:
                return dict.fromkeys(quantities, 0)
            found = index.upto(ts) if window is None else index.window(ts, window)
            return {q: int(v) for q, v in found.items()}

        out = {
            "matches": totals(self._appear, ("new_match",))["new_match"],
            "batting": totals(self._bat, BAT_QUANTITIES),
            "bowling": totals(self._bowl, BOWL_QUANTITIES),
            "fielding": totals(self._field, FIELD_QUANTITIES),
        }
        if recent_matches:
            out["recent"] = {"batting": totals(self._bat, BAT_QUANTITIES, recent_matches),
                             "bowling": totals(self._bowl, BOWL_QUANTITIES, recent_matches)}
        return out


def _finalise(frame):
    """Sort a player-innings frame by date and mark first-innings-of-a-match."""
    frame = frame.sort_values(
        ["match_date", "match_code", "innings_no"], kind="mergesort"
    ).reset_index(drop=True)
    # `new_match` is 1 on a player's first innings in a given match, so its
    # cumulative sum is a distinct match count.
    frame["new_match"] = (
        ~frame.duplicated(["player_code", "match_code"])
    ).astype(np.int32)
    return frame
