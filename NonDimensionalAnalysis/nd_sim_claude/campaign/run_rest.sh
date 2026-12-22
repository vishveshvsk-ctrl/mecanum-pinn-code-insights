#!/usr/bin/env bash
# Rest-window campaign launcher: one process per COM set (5), each a single shard.
# Usage: nd_sim_claude/campaign/run_rest.sh      Env: NSH (shards per COM, default 1), NPROC (default 5)
set -u
cd "$(dirname "$0")/../.."
NSH=${NSH:-1}; NPROC=${NPROC:-5}
JL=${JULIA:-$HOME/.juliaup/bin/julia}; SCRIPT=$PWD/nd_sim_claude/campaign/rest_campaign.jl
RES=$PWD/results/m_series_claude/rest
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
mkdir -p "$RES"
for com in c0 w1 w2 w3 w4; do for ((k=0;k<NSH;k++)); do echo "$com $k"; done; done | xargs -P "$NPROC" -L1 bash -c '
  com=$0; k=$1; mkdir -p "'$RES'/$com/logs"
  '$JL' --project="'$PWD'" -t 1 "'$SCRIPT'" --com $com --shard $k --nshards '$NSH' > "'$RES'/$com/logs/shard$k.log" 2>&1'
echo "rest shards finished: $(date)"
python3 "$PWD/nd_sim_claude/campaign/m_aggregate.py" > /dev/null
