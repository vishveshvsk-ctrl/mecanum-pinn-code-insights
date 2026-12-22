#!/usr/bin/env bash
# Run after the family sweep (pid $1) exits: circle runs, then the reachable fixed-cruise octagon runs.
cd "$(dirname "$0")/../.." || exit 1
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
tail --pid="$1" -f /dev/null
{ sed 's/^/circle /' results/m_series_claude/etaf_circle/jobs.txt; cat results/m_series_claude/etaf_octf/jobs_ok.txt; } |
xargs -P 28 -L 1 bash -c '
  if [ "$0" = circle ]; then d=results/m_series_claude/etaf_circle; s=etaf_circle.jl; a=("$@")
  else d=results/m_series_claude/etaf_octf; s=etaf_octf.jl; a=("$0" "$@"); fi
  $HOME/.juliaup/bin/julia --project=. -t 1 nd_sim_claude/campaign/$s "${a[@]}" > "$d/logs/$(echo "${a[@]}" | tr " " "_").log" 2>&1'
echo "circle done $(grep -l '^done' results/m_series_claude/etaf_circle/logs/*.log | wc -l)/25"
echo "octf done $(grep -l '^done' results/m_series_claude/etaf_octf/logs/*.log | wc -l)/$(wc -l < results/m_series_claude/etaf_octf/jobs_ok.txt)"
