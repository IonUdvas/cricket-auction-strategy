# cape-engine-code

The production engine behind **RAE** (Runs Above Expected) and **Impact** from the paper
*Context-adjusted Player Evaluation for T20* (cape-t20, arXiv v2), packaged so another
project can compute them, including leakage-free refits with a date cutoff (one per
auction). It is the same code that powers the Regulus website's Impact Analysis section,
with the website-only parts removed.

```
cape-engine-code/
├── README.md                     this file
├── requirements.txt              pandas, numpy, pyarrow
├── cape/
│   ├── engine.py                 fit / score / batting_values / bowling_values   ← main API
│   ├── rae_model.py              expected-runs factor model + EB shrinkage    (paper §3)
│   ├── dar_model.py              value function, wicket cost c(s), hazard h̄  (paper §4)
│   ├── prepare.py                load + type coercion + name/venue canonicalisation
│   ├── names.py                  player-name canonicaliser
│   ├── venues.py                 venue (ground) canonicaliser
│   └── data/
│       ├── aliases_men.csv       reviewed player-name merges (391 variants → 372 players)
│       └── venues_men.csv        venue-spelling merges (105 spellings of the same grounds)
├── docs/DATA_SCHEMA.md           required input columns and conventions
└── examples/
    ├── verify_against_paper.py   reproduces paper Tables S4, S9, 11, 12, 13
    └── auction_snapshots.py      one leakage-free fit per auction date → CSVs
```

## Quick start

```bash
pip install -r requirements.txt
python examples/verify_against_paper.py /path/to/t20-men.parquet     # ~2 min, should say ALL CHECKS PASSED
```

```python
import sys; sys.path.insert(0, "cape-engine-code")
import cape

df = cape.load_parquet("t20-men.parquet")          # types + canonical player and venue names
model, T = cape.fit(df, cutoff="2025-11-30")       # only matches BEFORE the cutoff are used

bat  = cape.batting_values(df, T)                   # one row per batter (all T20 cricket)
bowl = cape.bowling_values(df, T, by=["ground"])    # one row per (bowler, venue)
ipl  = T.index[df.loc[T.index, "competition"] == "Indian Premier League"]
bat_ipl = cape.batting_values(df, T, rows=ipl)      # IPL-only totals, same fitted model
season = df["match_date"].dt.year.rename("season")
bowl_by_season = cape.bowling_values(df, T, by=[season])
```

## How it works (one paragraph)

`fit` estimates the model once on the chosen deliveries and returns a **per-ball table**
`T`: each delivery's RAE (batter view and bowler view), its wicket cost c(s), the league
dismissal hazard h̄ and the expected-DAR term h̄·c(s). Every player figure is a **sum over
deliveries**, so any slice (career, season, venue, phase, innings, opponent) is read off with
`rows=` and `by=` without refitting (paper §3.4). Fit once per snapshot, then slice freely.

## Outputs

`batting_values` / `bowling_values` return, per player (and per `by` group):

| column | batting | bowling |
|---|---|---|
| `Balls` | legal balls faced | legal balls bowled |
| `RAE` | runs above an average batter in the same situations, summed | runs **conceded** above expected, summed (**lower is better**) |
| `RAE/Ball` | per-ball rate (quality) | per-ball rate (negative = good) |
| `realDAR`, `xDAR` | components of Impact (not meant to be read alone) | components of Impact |
| `Impact` | `RAE − (realDAR − xDAR)`: total runs contributed above average | `−RAE + (realDAR − xDAR)` |
| `Impact/Ball` | Impact per ball | Impact per ball |

Batting and bowling Impact are on **one runs scale**: +300 means 300 runs of net contribution
whichever role produced it. Totals reward volume; per-ball rates isolate quality (paper Remark 5).
No minimum-balls filter is applied; choose one downstream, because thin samples are noisy
(the paper uses ≥500 balls for career batting and ≥300 for bowling).

## Leakage-free snapshots (one fit per auction)

`fit(df, cutoff="YYYY-MM-DD")` keeps only matches **strictly before** the cutoff, fits every
component on them (multipliers, shrinkage strengths, quality tiers, hazards, value function)
and scores the same deliveries. Nothing after the cutoff is seen.

- **Time**: ~90 seconds per fit on the full men's corpus (Apple-silicon laptop);
  9 auctions ≈ 15 minutes. `examples/auction_snapshots.py` runs the loop and writes CSVs.
- The fitted `CapeModel` pickles (~2 MB). `score(df_other, model)` applies it to other
  deliveries (complete innings required); unseen venues/players get the neutral multiplier
  / middle quality tier.

## Versions: `paper_compat`

While packaging this engine a bug was found in the wicket-cost state used by the code that
produced the arXiv v2 numbers. `wickets_fallen` counts wickets **before** the ball, but the
old code computed wickets in hand as `10 − wickets_fallen + 1`. Every state after the first
wicket therefore had one wicket too many in hand, and the 10th wicket was never priced as
all out. The value function itself was correct.

| | `paper_compat=False` (**default, corrected**) | `paper_compat=True` (published arXiv v2) |
|---|---|---|
| mean wicket cost | 3.42 runs (rises as wickets fall: 2nd 3.02 → 8th 4.11) | 2.68 runs |
| IPL Impact ranking | Spearman 0.993 (bat) / 0.992 (bowl) vs published | exactly the published tables |
| realDAR, xDAR | ≈ 20–30 % larger | as published |

RAE is identical in both. Rankings barely move, but Impact magnitudes do (tens of runs for
long careers). Use the default for modelling, and `paper_compat=True` only to reproduce the
paper. The Regulus website currently still uses the published version.

## Conventions and caveats

- **Names and venues must be canonical before fitting** (`cape.prepare` does both). Two
  sources are merged in the data, so the same player or ground appears under several names;
  unmerged, one player's record is split in two. See `docs/DATA_SCHEMA.md`.
- **No-balls count as legal balls** in this dataset (only wides are excluded). RAE and the
  paper follow that convention.
- **Dismissals**: realDAR counts every dismissal (run-outs included), matching the hazard
  h̄ used in xDAR. A missing `dismissed_player` is taken as the striker.
- **One model across all competitions.** There is no league-strength adjustment, so players
  who feast on weak leagues can look strong. Slice to strong competitions (`rows=`) or apply
  your own adjustment when that matters.
- **Venue-level samples are thin.** A player's Impact at one ground is a small-sample
  quantity, so shrink it (e.g. towards the player's overall rate) before using it in a
  similarity or clustering model.
- **Venue factor**: with `canonical_venues=True` (default) the RAE venue factor is fitted on
  merged venues, which is more accurate than the paper's raw-name venues. Use `False`
  together with `paper_compat=True` to reproduce the paper exactly.

## Data and confidentiality

The data file is **not** included. It merges public Cricsheet data with a private ball-tracking
collection (Dr Himanish Ganjoo) used with authorisation, and **must not be committed to a
public repository**. The paper describes this engine as the author's own code, so check with
the author before publishing the `cape/` folder in a public repo.
