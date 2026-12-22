#!/usr/bin/env bash
# =============================================================================
# run_rest.sh — rest-window campaign launcher (rest protocol port of
# nd_sim_claude/REST_GAMMA_SPEC.md). One process per COM set (5), each a
# single shard by default. Stays well under the 14-core cap.
#
#   ./run_rest.sh                 # full: 5 COMs x 41 plan entries re-simulated
#   NSH=2 NPROC=10 ./run_rest.sh  # 2 shards per COM, 10 concurrent processes
#   SMOKE=1 ./run_rest.sh         # first entry per family, c0 only if NPROC=1
# =============================================================================
set -u
cd "$(dirname "$0")"
NDROOT="$(cd ../.. && pwd)"
NSH="${NSH:-1}"; NPROC="${NPROC:-5}"
SMOKE="${SMOKE:-0}"
export OPENBLAS_NUM_THREADS=1
JULIA="julia --project=$NDROOT -t 1"
SCRIPT="$NDROOT/nd_sim/campaign/rest_campaign.jl"
RES="$NDROOT/results/m_series/rest"
mkdir -p "$RES"
for com in c0 w1 w2 w3 w4; do for ((k=0;k<NSH;k++)); do echo "$com $k"; done; done |
  xargs -P "$NPROC" -L1 bash -c '
    com=$0; k=$1; mkdir -p "'$RES'/$com/logs"
    extra=""; [ "'$SMOKE'" = "1" ] && extra="--smoke"
    '$JULIA' "'$SCRIPT'" --com $com --shard $k --nshards '$NSH' $extra \
      > "'$RES'/$com/logs/shard$k.log" 2>&1'
echo "run_rest.sh: all shards finished: $(date)"
if [ "$SMOKE" != "1" ]; then
    AGGPY="/home/robolab/VishveshVsk/mecanum-pinn-code-insights/_tmp/aggenv/bin/python"
    if [ -x "$AGGPY" ]; then
        (cd "$NDROOT" && "$AGGPY" nd_sim/campaign/m_aggregate.py) || \
            echo "run_rest.sh: aggregation failed (run m_aggregate.py manually)"
    else
        echo "run_rest.sh: agg venv missing at $AGGPY — run m_aggregate.py manually"
    fi
fi
