#!/usr/bin/env bash
# Recompute every replay-based result with the aligned feedforward (gamma.jl, ff_align=true). Old folders are untouched.
cd "$(dirname "$0")/../.." || exit 1
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 ND_SUFFIX=_aligned
R=results/m_series_claude
for d in etaf_circle etaf_family etaf_octf etaf_sweep bla_points; do mkdir -p $R/${d}_aligned/logs; done
{ sed 's/^/etaf_circle /' $R/etaf_circle/jobs.txt
  sed 's/^/etaf_family /' $R/etaf_family/jobs.txt
  sed 's/^/etaf_octf /'   $R/etaf_octf/jobs_ok.txt
  sed 's/^/etaf_sweep /'  $R/etaf_sweep/jobs.txt
  grep '^gamma' $R/bla_points/jobs.txt | sed 's/^/bla_points /'; } > $R/replay_rerun_jobs.txt
xargs -P 28 -L 1 bash -c '$HOME/.juliaup/bin/julia --project=. -t 1 nd_sim_claude/campaign/$0.jl "$@" > "results/m_series_claude/${0}_aligned/logs/$(echo "$@" | tr " " "_").log" 2>&1' < $R/replay_rerun_jobs.txt
echo "sweeps finished: $(date)"
for d in etaf_circle etaf_family etaf_octf etaf_sweep bla_points; do
  echo "$d: $(ls $R/${d}_aligned/*.csv 2>/dev/null | wc -l) csv (old $(ls $R/$d/*.csv | grep -v map | wc -l)); logs with ERROR: $(grep -l ERROR $R/${d}_aligned/logs/*.log 2>/dev/null | wc -l)"
done
NPROC=28 NSH=6 OUT=v3 nd_sim_claude/campaign/run_m.sh
