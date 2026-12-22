#!/usr/bin/env bash
# =============================================================================
# run_bla.sh — BLA pilot driver: open-loop biased odd-multisine BLA + closed-
# loop gamma-hat at the same cruise operating point (c0, u = 0.45).
# Job grid mirrors nd_sim_claude bla_pilot/jobs.txt:
#   bla   h in {0,45}, ax in {1,2,3}, amp in {0, 0.025, 0.05, 0.1, 0.2}   (30)
#   gamma h in {0,45}, theta in {0, 0.131, 0.262, 0.393}                  (8)
# NPROC concurrent single-threaded processes (default 14 — leave half the
# cores free, user direction 2026-12-02).
# =============================================================================
set -u
cd "$(dirname "$0")"
NDROOT="$(cd ../.. && pwd)"
NPROC="${NPROC:-14}"
export OPENBLAS_NUM_THREADS=1
JULIA="julia --project=$NDROOT -t 1"
SCRIPT="$NDROOT/nd_sim/campaign/bla_pilot.jl"
RES="$NDROOT/results/m_series/bla_pilot"
mkdir -p "$RES/logs"

jobs() {
  for h in 0 45; do
    for ax in 1 2 3; do
      for a in 0.0 0.025 0.05 0.1 0.2; do echo "bla $h $ax $a"; done
    done
    for th in 0.0 0.131 0.262 0.393; do echo "gamma $h $th"; done
  done
}

jobs | xargs -P "$NPROC" -L1 bash -c '
  mode=$0; h=$1; shift
  log="'$RES'/logs/${mode}_h${h}_$1.log"
  '$JULIA' "'$SCRIPT'" $mode $h "$@" > "$log" 2>&1'
echo "run_bla.sh: all jobs finished: $(date)"
