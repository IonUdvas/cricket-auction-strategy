# Input data schema

The engine takes one pandas DataFrame, **one row per delivery** (legal or not), covering
**complete innings**. The reference input is the Regulus men's file `t20-men.parquet`
(2,819,700 deliveries, 12,492 matches, 19 competitions, Feb 2005 – May 2026). The paper was
fitted on exactly this file.

## Required columns

| column | type | meaning / convention |
|---|---|---|
| `match_uid` | str | unique match id |
| `innings` | int | 1, 2 (3, 4 = super-over innings; kept, treated like a 2nd innings) |
| `over` | int | **1-indexed** over number (1–20) |
| `ball` | int | delivery sequence within the over, **including extras** (wides make it run past 6) |
| `match_date` | datetime | match date (used for the era factor and for cutoffs) |
| `batsman` | str | striker |
| `bowler` | str | bowler |
| `dismissed_player` | str / NaN | player out on this row; **NaN allowed** → the striker is assumed |
| `runs_off_bat` | int | runs off the bat on this delivery |
| `is_legal_ball` | bool | **False only for wides** (see caveat below) |
| `is_wicket` | bool | any dismissal on this row, run-outs included |
| `wickets_fallen` | int | wickets fallen **before** this delivery in the innings (0 on the row of the first wicket) |
| `phase` | str | exactly `"Powerplay"` (overs 1–6), `"Middle Overs"` (7–15), `"Death Overs"` (16–20) |
| `bowler_type_grp` | str | `Right-arm Pace`, `Left-arm Pace`, `Off-spin`, `Leg-spin`, `Left-arm Spin`, `Other`, `Unknown` |
| `ground` | str | venue name (canonicalised by `cape.prepare`, raw kept in `ground_raw`) |

Optional but used if present: `year` (int; otherwise taken from `match_date`), `competition`
(for slicing, e.g. IPL only), `country` (venue canonicalisation safety check),
`batting_team` / `bowling_team` (for your own slicing).

## Conventions you must keep

- **Row order**: the engine sorts by `match_uid, innings, over, ball` itself; it needs every
  delivery of an innings to know how many balls were left (the wicket cost depends on it).
  When fitting with a date cutoff, whole matches are kept or dropped, never partial innings.
- **`is_legal_ball` includes no-balls.** In this dataset only wides are non-legal (overs with a
  no-ball show 7 "legal" balls). The paper's "2,727,420 legal deliveries" follow the same
  convention, and every RAE/Impact number is defined on it. Keep it as is for consistency.
- **Dismissals**: every `is_wicket` row counts in realDAR (run-outs included), and the league
  hazard h̄ in xDAR counts the same event, so the two are comparable (Proposition 2). A
  bowler's realDAR therefore includes run-outs that happen on their deliveries.
- **Player names** must be canonical before fitting: `cape.prepare()` applies the heuristic
  canonicaliser plus the reviewed alias list `cape/data/aliases_men.csv` (391 variants → 372
  players, e.g. `B Kumar → Bhuvneshwar Kumar`, `SL Malinga → Lasith Malinga`) and the date rule
  "Shehan Jayasuriya" rows up to 2012 → Sanath Jayasuriya.
- **Venue names**: `cape.prepare(canonical_venues=True)` merges spellings of the same ground
  using `cape/data/venues_men.csv` (105 spellings merged, e.g. `Eden Gardens` +
  `Eden Gardens, Kolkata`). Renamed grounds (Feroz Shah Kotla → Arun Jaitley Stadium; Sardar
  Patel → Narendra Modi Stadium) are deliberately NOT merged. Add confirmed ones to
  `MANUAL_VENUES` in `cape/venues.py`.
- **`competition`** is blank for part of the ball-tracking source; the IPL subset used in the
  paper is `competition == "Indian Premier League"` (295,629 deliveries).

## Using a different dataset

If you have another ball-by-ball source (e.g. raw Cricsheet), derive: `phase` from `over`;
`wickets_fallen` as the cumulative count of earlier `is_wicket` rows in the innings;
`is_legal_ball = not wide`; `bowler_type_grp` from the bowler's style. Numbers will then
differ from the paper because the corpus differs.
