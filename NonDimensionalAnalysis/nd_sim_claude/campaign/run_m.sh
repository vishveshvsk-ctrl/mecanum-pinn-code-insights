#!/usr/bin/env bash
# M-series launcher: 5 COM sets x NSH shards, at most NPROC concurrent single-threaded processes.
# Usage: nd_sim_claude/campaign/run_m.sh            full campaign
#        SMOKE=1 nd_sim_claude/campaign/run_m.sh    5 runs (one per family) on c0
# Env: NSH (default 5), NPROC (default 14), OUT (default v2, a folder under results/m_series_claude).
# Rest windows are scored in this run with the rest protocol; run_rest.sh is not needed for new runs.
set -u
cd "$(dirname "$0")/../.."          # NonDimensionalAnalysis/
NSH=${NSH:-5}; NPROC=${NPROC:-14}
JL=${JULIA:-$HOME/.juliaup/bin/julia}
SCRIPT=$PWD/nd_sim_claude/campaign/run_campaign.jl
BASE=$PWD/results/m_series_claude; OUT=${OUT:-v2}; RES=$BASE/$OUT; mkdir -p "$RES"
[ -f "$BASE/m_plan.json" ] || { echo "missing $BASE/m_plan.json (run calibrate.jl first)"; exit 1; }
avail=$(df --output=avail -BG "$RES" | tail -1 | tr -dc 0-9)
[ "$avail" -ge 5 ] || { echo "only ${avail} GB free (< 5 GB); aborting"; exit 1; }
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
jobs=()
if [ "${SMOKE:-0}" = "1" ]; then
  IDS="oct_u20_M,crc_M,tge_p_M,cvo_d045_n15_H,spc_v050_H"
  for k in 0 1 2 3 4; do jobs+=("c0 $k 5 --smoke --ids $IDS"); done
else
  for com in c0 w1 w2 w3 w4; do for ((k=0;k<NSH;k++)); do jobs+=("$com $k $NSH"); done; done
fi
printf '%s\n' "${jobs[@]}" | xargs -P "$NPROC" -I{} bash -c '
  set -- {}; com=$1; k=$2; n=$3; shift 3
  mkdir -p "'$RES'/$com/logs"
  '$JL' --project="'$PWD'" -t 1 "'$SCRIPT'" --com $com --shard $k --nshards $n --out '$OUT' "$@" > "'$RES'/$com/logs/shard${k}$( [[ " $* " == *--smoke* ]] && echo _smoke ).log" 2>&1'
echo "all shards finished: $(date)"
[ "${SMOKE:-0}" = "1" ] || python3 "$PWD/nd_sim_claude/campaign/m_aggregate.py" --res "$RES"
