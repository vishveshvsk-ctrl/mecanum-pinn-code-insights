#!/usr/bin/env bash
# =============================================================================
# run_m.sh — M-series launcher: 5 COM sets x NSH shards, ordered by estimated
# cost in a snake pattern. User direction (2026-12-02): leave half the cores
# free — MAXPAR=14 concurrent single-threaded Julia processes (not 28).
#
#   SMOKE=1 ./run_m.sh      # 6 ids (one per family) on c0
#   NSH=5 ./run_m.sh        # full 205-run campaign (5 COM x 41)
#
# Aborts if fewer than 5 GB of disk are free. Logs to results/m_series/<com>/logs/.
# =============================================================================
set -u
cd "$(dirname "$0")"
NDROOT="$(cd ../.. && pwd)"
# User direction (2026-12-02): leave half the cores free — MAXPAR=14
# concurrent single-threaded Julia processes (14 cores total). The gamma
# replay hot loops are now allocation-free with save_idxs=[1,2,3], so
# per-process throughput no longer needs intra-window threading.
THREADS="${THREADS:-1}"
export OPENBLAS_NUM_THREADS=1
JULIA="julia --project=$NDROOT -t $THREADS"
RUNNER="$NDROOT/nd_sim/campaign/run_campaign.jl"
NSH="${NSH:-5}"
MAXPAR="${MAXPAR:-14}"
SMOKE="${SMOKE:-0}"
OUT="${OUT:-v2}"

free_gb=$(df -BG --output=avail "$NDROOT" | tail -1 | tr -dc '0-9')
if [ "${free_gb:-0}" -lt 5 ]; then
    echo "run_m.sh: only ${free_gb} GB free (< 5 GB) — aborting."
    exit 1
fi

# Snake order over (com, shard): alternate shard direction per com so the
# expensive shards of neighbouring coms do not align.
pids=()
run_one() {
    local com="$1" shard="$2"
    if [ "$SMOKE" = "1" ]; then
        $JULIA "$RUNNER" --com "$com" --shard "$shard" --nshards "$NSH" --out "$OUT" --smoke &
    else
        $JULIA "$RUNNER" --com "$com" --shard "$shard" --nshards "$NSH" --out "$OUT" &
    fi
    pids+=($!)
}
COMS=(c0 w1 w2 w3 w4)
for ci in "${!COMS[@]}"; do
    com="${COMS[$ci]}"
    if [ $((ci % 2)) -eq 0 ]; then shards=$(seq 0 $((NSH-1))); else shards=$(seq $((NSH-1)) -1 0); fi
    for sh in $shards; do
        while [ "$(jobs -rp | wc -l)" -ge "$MAXPAR" ]; do sleep 2; done
        run_one "$com" "$sh"
    done
done
wait
echo "run_m.sh: all shards complete (SMOKE=$SMOKE)."
if [ "$SMOKE" != "1" ]; then
    # aggregate (bins incl. rest/motion rule, gamma stats, gamma_hat/gamma_lin
    # tables). Uses the scratch venv with pandas+tabulate.
    AGGPY="/home/robolab/VishveshVsk/mecanum-pinn-code-insights/_tmp/aggenv/bin/python"
    if [ -x "$AGGPY" ]; then
        (cd "$NDROOT" && "$AGGPY" nd_sim/campaign/m_aggregate.py) || \
            echo "run_m.sh: aggregation failed (run m_aggregate.py manually)"
    else
        echo "run_m.sh: agg venv missing at $AGGPY — run m_aggregate.py manually"
    fi
fi
