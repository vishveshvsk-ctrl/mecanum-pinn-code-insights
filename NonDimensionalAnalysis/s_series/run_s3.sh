#!/usr/bin/env bash
# Launch the S3 sweep for one plant set as independent single-threaded processes
# (the closed-loop stack keeps global reference state, so shards are processes).
# Usage: s_series/run_s3.sh <mu> <case> [n_transient n_reversal n_creep]
set -u
cd "$(dirname "$0")/.."
MU=$1; CASE=$2; NT=${3:-14}; NR=${4:-8}; NC=${5:-2}
TAG=$(printf "mu%.2f_case%d_com1.0" "$MU" "$CASE")
LOGDIR=results/s_series/s3/$TAG/logs; mkdir -p "$LOGDIR"
export MECANUM_JULIA_PROJECT=$PWD
JL=~/.juliaup/bin/julia; S=$PWD/s_series/s3_closed_loop.jl
for spec in "transient $NT" "reversal $NR" "creep $NC"; do
  set -- $spec; CL=$1; N=$2
  for ((k=0; k<N; k++)); do
    $JL --project=. -t 1 "$S" --mu "$MU" --case "$CASE" --class "$CL" --shard $k --nshards $N \
        > "$LOGDIR/${CL}_shard$k.log" 2>&1 &
  done
done
wait
echo "S3 all shards finished: $(date)"
