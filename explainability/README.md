# Explainability results of the paper and front end, ready to run

These are the scripts behind every explainability number, with all paths taken from the environment (`lib.py` lists them).

```
export XAI_REPO=<repository checkout> XAI_RUN=<run folder with cache/ and checkpoints/> XAI_WORK=<scratch> XAI_OUT=<results>
export XAI_BUILD_2025=<build id> XAI_BUILD_2026=<build id>   # only if cache/ has more than one build for a year
./run_all.sh <player_war_tables.parquet> 4
```

It needs `checkpoints/M{2025,2026}_seed{0,1,2}.pt` and the pickled builds. Three seeds are required.

## 1. What each result feeds

| Result | Script | Output in XAI_OUT | Paper | Front end ("What drives it") |
|---|---|---|---|---|
| Shares of a valuation and of the gaps between teams | `shapley.py`, `figures.py shares sharesfig` | `tables/shares_grouped.csv`, `shares_by_seed.csv`, `figs/fig_explain_shares` | fig:explain-shares and its text | `xv7_shares` |
| Does each input push the right way | `directions.py`, `directions_record.py`, `figures.py directions` | `tables/directions.csv`, `figs/fig_explain_directions` | fig:explain-directions and its text | `xv7_directions` |
| All direction tests, also role scarcity, overseas and the CAPE rating | `summary_tables.py` | `tables/directions_all.csv` | numbers in the text only | - |
| What each team's name adds, all ten teams | `directions.py`, `summary_tables.py` | `tables/team_names.csv` | paragraph "The franchise's name" | `explain_team_names_2025`, `_2026` (seed 0 only today) |
| How often each team bids, purse and open slots held equal | `team_bid_habits.py` | `tables/team_bid_habits.csv` | "The franchise's name" and "A team's name has to earn its effect" | - |
| Bowling economy, step by step | `directions.py`, `directions_record.py`, `summary_tables.py` | `tables/economy.csv` | "Bowling economy is not a fault" | `xv7_economy` |
| Economy and the CAPE rating move together | `directions_record.py` | `tables/record_and_cape_correlation.csv` | same paragraph (-0.71, -0.63) | caption of the economy table |
| Economy in networks trained without the CAPE columns | `refit_networks.py`, `economy_without_cape.py` | `tables/economy_without_cape.csv` (+2%, +7%: the "type and overs" rows) | same paragraph | - |
| Economy and the CAPE rating against real prices | `summary_tables.py` | `tables/economy_and_real_prices.csv` | same paragraph, see care 10 | caption, in words |
| Does suiting the home grounds move a valuation | `directions_record.py` | `tables/directions.csv`, `directions_all.csv` (kind `venue`) | "Suiting the home grounds is not priced", "What the lookahead inherits" | `xv7_directions` |
| Do real teams buy or bid more when the grounds suit | `ground_fit_and_real_bids.py` | `tables/ground_fit_and_real_bids.csv` | same paragraph | caption, in words |
| Refits without a group, 48 networks | `refit_networks.py`, `refit_table.py` | `tables/refits_three_seeds.csv`, `refits_full_network.csv` | tab:explain-refits and its text | `xv7_refits` and its caption |
| War model: shares, all 16 combinations, effects | `war_model.py`, `figures.py war` | `war/war_explain_*.csv`, `figs/fig_explain_war` | tab:warshap, tab:wareffects, fig:explain-war | `xv7_war_*` |
| Which teams the network treats as alike, and whether that holds | `team_similarity.py` | `tables/team_pairs.csv`, `team_distance_{year}.csv`, `team_similarity_agreement.csv`, `team_taste.csv`, `team_similarity_and_real_bids.csv`, `figs/fig_team_similarity` | - | - |
| What the home grounds are like and what they change | `venues.py` | `tables/venue_*.csv` | - | - |

`team_similarity.py` and `venues.py` are not in `run_all.sh`. Run them after it. `venues.py` needs `XAI_FEED` and `XAI_BBB`; `team_similarity.py`
also compares networks trained without one past auction when `XAI_HELD` names their folder. The notebook runs all of them (§12b to §12d).

Not from here: permutation importance (tab:perm) and log phi (fig:phi) are the notebook's own.

## 2. Read with care

The numbers quoted here are the 23 December run's, before the labels of silent teams and the auction order were corrected.

1. **Which teams could bid is read from `could_bid`**, never from the label: a silent team's upper bound is above base on every lot sold above
   base. `lib.able` stops if the column is missing and the old rule would drop more than 5% of rows.
2. **Did not hold across random starts (v7).** Batting average in 2025 (-2.6%, +1.0%, -2.3%), how well a bowler suits the home grounds in 2025
   (-0.4% to +0.5%) and role scarcity in 2026 (-1.1% to +2.6%). Everything else keeps one sign in all three seeds of a year. The column
   `same_sign_all_seeds` in `directions_all.csv` checks this for the new run.
3. **Overseas** changes sign between the auctions (+13%, -20%), and role scarcity is about zero. Neither has an expected sign to pass or fail.
4. **2025 against 2026.** The 2026 networks trained about three times longer, which alone makes effects larger. If the new budgets differ
   too, say so again.
5. **Refits.** Only these intervals leave out zero in v7: record, record and CAPE, role tags and auction state in 2025, market labels in 2026,
   and the team name in 2025, which is tiny (+0.001). The interval is over lots, not over random starts. Without the auction and squad
   state, the 2025 price error gets worse but the likelihood gets better. New labels change the likelihood itself, so never compare its
   level with v7.
6. **KKR.** With teams that could not bid removed, KKR bid less than its purse and open slots predict in seven of the eight auctions from
   2018 to 2025, not in all eight: 2020 is +0.7 points. The mean is -5.3 points (t = -3.6), and 2026 is +6.8 [-1.5, 15.0]. This replaces -5.6, t = -4.0 and +4.7,
   which counted teams that could not bid. CSK is the clearest team the other way (+3.8, t = 4.2). KKR was singled out after looking at all ten teams, so t = -3.6 is weaker evidence than it looks.
   KKR's old -34% and -37% came from the 22 December networks and can't be recomputed from the new ones. The nearest check is the `free_team_name` ablation.
7. **How alike the teams look.** Don't compare raw embedding vectors: only their effect through the network means anything. Set every row's
   team to each franchise in turn (the `teams` part of `directions.py`), keep the ten values per row, take out each row's mean, and compare teams on those
   profiles. The ten average name effects agree between seeds (r = 0.98 to 1.00), but that proves little. The embeddings all start at zero and see the same bids, so
   seeds can agree on a pattern that is chance in the data. Check it against different auctions too, for example networks trained without one auction. 2025's networks against 2026's
   (r = 0.89, or 0.74 without KKR) is a weak check, because they share the 2018 to 2024 auctions. The name is only about 1% of a valuation, and refitting without it changes the price error by 0.001.
8. **Economy without the CAPE columns.** Quote the "type and overs" rows as such (+2%, +7%). With only the number of balls held equal, 2025 is still
   -3%, so the claim needs the words "among bowlers alike in type and overs".
9. **Ground fit** is specific to the team. `venue_*_impact_home` is the CAPE rating plus the ground part, so moving it alone tests the rating, not
   the grounds. The test for the grounds moves both columns by the same amount (`directions_record.py`). With teams that could not bid removed, the t values for real teams
   are -0.5 and -0.8 for buying and 0.1 and 0.3 for bidding (the paper has -0.4, -0.7 and 0.5 twice). The conclusion is the same.
10. **The paper's t = 4.0 and 7.4** (economy and the CAPE rating against real prices, about 800 bowler-auctions) are not from my scripts. My version, on the 447
   sold lots, gives 5.5 and 6.4, in the same direction. Use one of them and its script.
11. **War model.** Use tables that count right-to-match sales as sold. `has_rich2` is negative only next to the money of the second-richest team. No
    group predicts the size of a war.
