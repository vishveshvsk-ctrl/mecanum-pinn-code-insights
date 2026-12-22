#!/usr/bin/env bash
# ASMC and PID-CT tuning campaign, same methodology as the hybrid_ctrl_v2 v3 campaign:
#
#   clean  seeds 1-5, cold start: global search, then BOBYQA refinement
#   noisy  seeds 1-4, warm-started from the SAME seed's clean optimum: BOBYQA only
#
# run for two code versions on this machine:
#   corrected  contact spin-rate sign (hybrid_ctrl/plant.jl) and roller-drag sign
#              (hybrid_ctrl_v3/controllers_v2.jl)
#   old        both signs as before (run_stage_old.jl)
# Each version warm-starts from its own clean results, never from the other's or from v2's.
#
# Flags are those of run_stage_*_v3.bat. A finished or running stage is not restarted.
#   bash hybrid_ctrl_v3/run_tuning_v3.sh          (at most 20 single-threaded processes)
cd "$(dirname "$0")/.." || exit 1
V3=hybrid_ctrl_v3
mkdir -p $V3/logs
export OPENBLAS_NUM_THREADS=1

chain() {   # $1 = corrected|old, $2 = asmc|pid, $3 = seed
    local script out flags label
    if [ "$1" = old ]; then script=$V3/run_stage_old.jl; out=$V3/runs_old_$2
    else script=$V3/controller_tuning/run_stage.jl; out=$V3/runs_$2; fi
    if [ "$2" = asmc ]; then
        label=asmc_v2
        flags="--stage 1 --controller asmc --asmc-v2 --eps-floor-xy 0.02 --eps-floor-psi 0.08 --lam-psi-hi 60.0"
    else
        label=pid_v2_ct
        flags="--stage 2 --controller pid --pid-v2 --pid-variant ct"
    fi
    flags="$flags --trajset-screen train14_v3 --trajset-full train14_v3 --metric v3 --lambda-chatter 0.36 --p1-cap 250 --p2-cap 60"
    local clean=$out/seed$3/${label}_clean

    if [ ! -d $clean ]; then
        julia --project=. -t 1 $script $flags --out $out --seed $3 --noise clean \
            > $V3/logs/$1_$2_clean_seed$3.log 2>&1
    fi
    # a clean run started elsewhere: wait while its process is alive
    while [ ! -f $clean/best_config.json ] && pgrep -f -- "--out $out .*--seed $3 --noise clean" > /dev/null; do
        sleep 60
    done
    if [ ! -f $clean/best_config.json ]; then
        echo "FAILED $1 $2 clean seed$3" >> $V3/logs/failures.txt; return
    fi
    [ $3 -le 4 ] || return 0
    [ -d $out/seed$3/${label}_noisy ] && return 0
    julia --project=. -t 1 $script $flags --out $out --seed $3 --noise noisy \
        --warm-from $clean/best_config.json > $V3/logs/$1_$2_noisy_seed$3.log 2>&1 \
        || echo "FAILED $1 $2 noisy seed$3" >> $V3/logs/failures.txt
}

for v in corrected old; do for c in asmc pid; do for s in 1 2 3 4 5; do
    chain $v $c $s &
done; done; done
wait
echo "campaign finished $(date)" > $V3/logs/done.txt
