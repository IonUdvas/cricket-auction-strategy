# Known issues and review fixes

The code review of December 2026 listed 23 findings (H = can change headline
numbers, M = biases a comparison or loses rows, L = hygiene). This file records
what was done about each, and describes in full the ones left open on purpose.

## Open on purpose

### H5: archetype tags are judged with hindsight

`player_archetypes.csv` is one present-day table. Its performance tags
(opener, top_order, middle_order, finisher, aggressive, anchor,
spin_hitting_specialist, pace_hitting_specialist, powerplay_bowler,
middle_overs_bowler, death_overs_bowler, batting_allrounder,
bowling_allrounder) describe each player's whole career, including seasons
after the auction being scored. They reach the model twice:

- the role block, through `build_role_table`;
- the replay engine's squad-need state, through
  `input_creation_2/archetypes.py::build_archetype_tags`. Nine tags drive the
  counters there: opener, top_order, middle_order, finisher, finger_spin,
  wrist_spin, batting_allrounder, bowling_allrounder, wicketkeeper.

Membership is itself hindsight: a player absent from the table is treated as
`untagged`, and who is in the table depends on later careers.

Example: an uncapped batter in 2019 who is tagged `finisher` because of his
2023 season is valued as a finisher in 2019, and teams short of finishers in
2019 are shown as needing him.

**Decision:** not changed for now. The number of players whose tag would differ
as of their auction date is expected to be small, and computing time-aware tags
for every edition is a large piece of work. The fix, when it is done: derive
each tag from ball-by-ball statistics strictly before each auction date, the
way `PlayerFeatureContext` builds career features. Until then the experiment
notebook measures the effect with two ablations: tags removed from the role
block only, and tags removed from the role block and zeroed in the engine.

### M9: identity resolution uses post-auction squads (not a leak)

`input_creation_2/player_features/squad_index.py` narrows name-matched
candidates by who actually played for the buying franchise in the auction's
season, which is played after the auction. This only decides WHICH Cricsheet
person an auction name is; it changes no feature value, and every feature is
still computed strictly before the auction date. The cost is a false negative
for a player bought but never fielded (left unresolved rather than guessed).
No change needed.

## Fixed

| ID | Finding | Fix | Where |
| --- | --- | --- | --- |
| H1 | Never-bidders that could not bid were labelled "valued below base" | Ineligible teams (no slot, overseas cap, purse below base) get no label, sold or unsold: their silence says nothing about value, and `(0.01, price)`, the rule until 24 Dec 2026, is false for a team that would have outbid the buyer. Teams that could bid and stayed silent are H1b. Every row carries `could_bid`, and `EditionArrays` adds a team's last purchase to its state when it has no later rows. `data.ineligible_never_bidders` (`drop`; `raise_bound` and `base_price` are the older rules) | `auction_replay_engine.py::_never_bidder` |
| H1b | Teams that could bid but stayed silent were labelled "valued below base", even on a lot sold for 20 times base | A third team joins only when one of the two bidding stops, so silence shows only that a team did not value the player above the sale price: 402 teams made their first bid as the third team or later, at a median 3.4 times base. On a lot sold above base they get `(0.01, price + one bid step)`, where an outbid team's interval ends too; unsold lots and lots sold at base keep `(0.01, basePrice)`. Applied to training and held-out labels, after the build. `data.silent_teams` (`sale_price`; `base_price` is the older rule) | `silent_teams.py`, `training.py::train_from_prepared` |
| H2 | `capped_is_missing` separated future internationals from never-capped players | Missing only when the debut scrape never reached the player | `demographics.py` |
| H3 | Epoch budget chosen on the reported editions | `select_budget_nested`: chosen on the edition(s) before each report year, never on it | `src/protocol.py` |
| E1 | Winners scored inside an artificial `[price, 2 x price)` window | English auction: the runner-up sets the price, so a winner may value the player far above it. A right-censored row (winner, RTM-displaced, matched at the top, outbid past its means) is now `[price, max bid)`, where max bid is the most the team could have bid on that lot (purse less the L5 reserve): finite, so training stays bounded, and team-specific. `data.winner_upper: max_bid` (`multiple` = old 2P), `data.winner_upper_cap` (optional `min(max bid, cap x price)`, for ablation). The runner-up's `[last bid, price + increment)` row ties the price to the second-best valuation; price is scored by the `clearing_*` metrics. An unbounded `training.open_right_censoring` exists only as an ablation, off by default | `auction_replay_engine.py::_winner_upper_bound` |
| H4 | Winner-row price metrics biased upward | `clearing_*` (second-highest valuation) and `buyer_*` metrics beside the unchanged `winner_*` | `src/experiments.py::clearing_price_metrics` |
| M1 | Lot-order direction test could not discriminate | Direction chosen by bid feasibility; pre-auction spend charged up front (DRAFTED included); repair limit 6 -> 20; rows edited after the auction (four 2025 stars stamped the next morning) and lots with impossible bids are re-placed until every recorded bid is affordable (it was 580 lakh short in 2022, 1,320 in 2025, with five lots moved to first place by mistake); 72 players on the 2025 list who were never called (no bid, stamped hours before the first one) are left out; they used to be its first 72 lots | `auction_order.py` |
| M2 | Stale `next_bid` dropped outbid rows | `next_bid` from the team's last bid only | `auction_replay_engine.py::_extract_team_bid_history` |
| M3 | Unseen teams kept random embeddings | Set to the mean of the trained teams; reported in the result | `src/training.py` |
| M4 | One epoch count meant different training per fold | Budget in optimizer steps (`training.budget_steps`, `run_fold(fixed_steps=)`) | `src/training.py`, `src/protocol.py` |
| M5 | Budget selection ignored price bias | `clearing_abs_log_bias` is one of the selection metrics | `src/protocol.py::BUDGET_METRICS` |
| M6 | Build cache reused stale builds | Key includes table contents, input file fingerprints, the new data keys and the code version; `make_cached_run` keys on base_kwargs too | `src/sweep.py`, `src/protocol.py` |
| M7 | `no_hindsight` ablation changed two things | Two separate ablations, in the experiment notebook | notebook |
| M8 | No price-level context | Two options, ablated against each other: `data.edition_context` (purse, mega flag) and `data.price_normalisation: purse`, the default since the 2023-24 ablations | `src/training.py` |
| M10 | Outbid upper bound one increment too low | `[last_bid, next_bid + increment)` from `bid_increments.csv` (per season, derived from the trail; the steps differ by edition) | `auction_replay_engine.py`, `bid_increments.py` |
| M11 | An Indian player listed by country of birth counted as overseas | Jhathavedh Subramanyan (born in Hong Kong, plays for Hyderabad) is Indian: he was the Sunrisers' ninth overseas player of 2024 | `auction_replay_engine.py::NOT_OVERSEAS` |
| L1 | Retained players produce no rows | Correct as is (retention prices are not bids); documented, and covered by a test | `auction_replay_engine.py` |
| L2 | Money float noise | Rounded to 2 decimals of a lakh | `money.py` |
| L3 | Blank overseas flag counted as overseas | Blank is not overseas, and is counted in the diagnostics | `auction_replay_engine.py::_apply_sale` |
| L5 | Teams treated as able to spend their whole purse | Maximum bid = purse less the minimum-squad reserve (`data.min_squad_size: 18`, lowest base price per slot). It decides who could bid (H1) and right-censors an outbid team that could not afford the next bid. Real data: 16 outbid rows changed over 2018-2026, no sale above a maximum bid | `auction_replay_engine.py::max_bid` |
| L4 | Scalers fit on dropped rows; partial last batch | Scalers fit on kept rows; `training.drop_last` | `src/training.py` |
| L6 | Evaluation errors silent | In the experiment notebook's evaluation suite | notebook |
| L7 | Permutation importance shuffled within a player | Player-level shuffling, in the experiment notebook | notebook |
| L8 | Class-balanced weights up to ~27x | `training.max_weight_ratio` cap, off by default, for ablation | `auction_dataset.py` |

## Choosing the training budget

The budget swings results more than most model changes: too few steps leaves
predictions near the 50-lakh prior, too many overfits, and the best epoch on a
single edition and seed is noise inside a flat region. The protocol is now:

1. Express the budget in optimizer steps, so it means the same amount of
   training on a 6-season and an 8-season training set.
2. For each report year Y, choose the budget on Y-1 (optionally Y-2 as well),
   each trained on the seasons before it, over at least 3 seeds:
   `src.protocol.select_budget_nested`. Y is never seen.
3. Rank budgets per (edition, seed) on held-out loss, clearing-price bias,
   spread and rank correlation, and buyer top-3; take the smallest budget whose
   mean rank is within one standard error of the best (`select_budget`).
4. Train Y with that budget over several seeds and report both the per-seed
   spread and the seed ensemble (`seed_ensemble`), which averages log
   valuations and is less sensitive to the budget than any single seed.
