#!/bin/bash
# Every explainability result of the paper and the front end. Set the XAI_* variables first (see lib.py), then:
#   run_all.sh player_war_tables.parquet [processes]
# Times on 3 processes with the v7 networks: refits about 30 minutes, Shapley about 15, everything else about 2.
set -euo pipefail
cd "$(dirname "$0")"; WAR=$1; N=${2:-4}; PY=${PYTHON:-python}; export OMP_NUM_THREADS=1
$PY directions.py; $PY directions_record.py; $PY summary_tables.py; $PY team_bid_habits.py; $PY ground_fit_and_real_bids.py
$PY war_model.py "$WAR" "$XAI_OUT/war"
for y in 2025 2026; do for s in 0 1 2; do echo $y $s; done; done | xargs -P "$N" -L1 sh -c "$PY shapley.py \$0 \$1 150 150"
J=(); for g in "nothing" "career record" "record and CAPE" "Home-venue fit" "market labels" "Role and style tags" "auction and squad state" "Which team"; do J+=("$g:2025,2026:0,1,2"); done
$PY refit_networks.py "$N" "${J[@]}"; $PY refit_table.py; $PY economy_without_cape.py
$PY figures.py directions shares sharesfig war
