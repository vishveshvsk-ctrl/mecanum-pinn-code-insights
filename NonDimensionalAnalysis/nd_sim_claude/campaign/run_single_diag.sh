#!/usr/bin/env bash
# 20 single diagonal legs (4 headings x 5 COM sets) plus 5 octagon re-runs. Env: NPROC (default 10).
set -u
cd "$(dirname "$0")/../.."
NPROC=${NPROC:-10}; JL=${JULIA:-$HOME/.juliaup/bin/julia}
RES=$PWD/results/m_series_claude/single_diag; mkdir -p "$RES/logs"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
jobs=()
for com in c0 w1 w2 w3 w4; do
  for h in 45 135 225 315; do jobs+=("$com single $h"); done
  jobs+=("$com octagon 0")
done
printf '%s\n' "${jobs[@]}" | xargs -P "$NPROC" -I{} bash -c '
  set -- {}; '"$JL"' --project="'"$PWD"'" -t 1 "'"$PWD"'/nd_sim_claude/campaign/single_diag.jl" --com $1 --mode $2 --heading $3 > "'"$RES"'/logs/$2_$1_$3.log" 2>&1'
echo "all done: $(date)  failed: $(grep -L '^done' "$RES"/logs/*.log | wc -l)"
