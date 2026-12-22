# H-infinity lambda tuning with the campaign's own optimiser (StageOptimizerMod): dxNES global search,
# then BOBYQA refinement in a box around its optimum, per optimiser seed.
#
#   julia --project=. -t 1 -p 7 hybrid_ctrl_v3/hinf/tune_hinf_stage.jl <optimiser_seed 1-4>
#   (HINF_WEIGHTS=weights_nt.json selects the noisy-oracle W_U)
#
# Same protocol as PID-CT / ASMC noisy stage: feedback = OracleEstimator(:noisy) (raw noisy sensor
# state, no ESKF); noise realisation = 200 + optimiser seed (201-204, none of the 101-105 evaluation
# seeds); the 14 train14_v3 trajectories; v3 score (tracking + 0.05 ce/V_MAX + 0.36 chatter/ref).
# x = log(lambda / lambda_PI-FF) per axis in [log 0.3, log 3], PI-FF = corrected noisy-tuned seed 4.
# Caps and gates as the campaign: p1 250, p2 60, rel_tol 1e-3, window 20, halfwidth 0.25.
using Distributed, JSON, Random, LinearAlgebra, Statistics, Printf
using BlackBoxOptim

const SEED = parse(Int, ARGS[1])
const NOISE_SEED = 200 + SEED
const OUT = abspath(joinpath(@__DIR__, "..", get(ENV, "HINF_OUT", "runs_hinf_nt"), "seed$SEED"))

@everywhere include(joinpath($(@__DIR__), "common.jl"))
@everywhere include(joinpath($(@__DIR__), "controller.jl"))
@everywhere include(joinpath(HREPO, "hybrid_ctrl_v3", "controller_tuning", "stage_objective.jl"))
@everywhere using .StageObjectiveMod
@everywhere begin
    const TRAJS = collect(trajset(:train14_v3, "trajectory_files_run_0p5_main"))
    const GN = JSON.parsefile(joinpath(HREPO, "hybrid_ctrl_v3", "runs_pid", "seed4", "pid_v2_ct_noisy", "best_config.json"))["best_gains"]
    const KW0 = (lam_inner_x=GN["lam_inner_x"], lam_inner_y=GN["lam_inner_y"], lam_inner_psi=GN["lam_inner_psi"],
                 N=GN["N"], feedforward=GN["feedforward"])
    const LIM = build_controller_v2(:pid, KW0)[3].lim
    const LAM0 = (KW0.lam_inner_x, KW0.lam_inner_y, KW0.lam_inner_psi)
    lam_of(x) = ntuple(i -> LAM0[i] * exp(x[i]), 3)
    function run_task(lam, ti, seed)
        d = try design_hinf(LIM, lam) catch e; return (NaN, false) end
        try
            po = build_controller_v2(:pid, hinf_kw(d))[3]
            probe, ref, mode, bus = run_controller_v2(:pid, :noisy, TRAJS[ti]; pid_o=po, seed=seed)
            m2 = controller_metrics(probe, ref, mode)
            m3 = StageObjectiveMod.controller_metrics_v3(probe, ref, mode)
            Main.SchedulerMod.clear_probe_log!(bus)
            sc = m3.tracking + Main.LAMBDA_CE * (m2.ce / Main.V_MAX) +
                 StageObjectiveMod.LAMBDA_CHATTER_V3 * (m2.chatter / Main.CHATTER_REF)
            return (sc, m3.ok && m2.ok && isfinite(sc))
        catch
            return (NaN, false)
        end
    end
end

include(joinpath(HREPO, "hybrid_ctrl_v3", "controller_tuning", "optimizer_stage.jl"))
using .StageOptimizerMod

mkpath(OUT)
const NEVAL = Ref(0)
function objective(x)
    NEVAL[] += 1
    lam = lam_of(x)
    r = pmap(ti -> run_task(lam, ti, NOISE_SEED), eachindex(TRAJS))
    ok = all(t -> t[2], r)
    score = ok ? mean(t[1] for t in r) : 2.0
    open(joinpath(OUT, "evals.jsonl"), "a") do io
        println(io, JSON.json(Dict("n" => NEVAL[], "x" => x, "lam" => collect(lam), "score" => score, "ok" => ok)))
    end
    @printf("eval %3d  lam (%.4f, %.4f, %.4f)  score %.5f%s\n", NEVAL[], lam..., score, ok ? "" : "  [FAILED]"); flush(stdout)
    return (score=score,)
end

lo = fill(log(0.3), 3); hi = fill(log(3.0), 3)
best, best_score, trials, diag = optimize_staged(objective, objective, lo, hi;
    method=:dxnes, refiner=:bobyqa, seed=SEED, start_offset=SEED, p1_cap=250, p2_cap=60,
    rel_tol=1e-3, window=20, refine_halfwidth=0.25, trace_path=joinpath(OUT, "trace.csv"))
lam = lam_of(best)
d = design_hinf(LIM, lam)
open(joinpath(OUT, "best_config.json"), "w") do io
    JSON.print(io, Dict("lam" => collect(lam), "best_x" => best, "best_score" => best_score,
        "noise_seed" => NOISE_SEED, "optimiser_seed" => SEED, "piff_lam" => collect(LAM0),
        "phase1_evals" => diag.phase1_evals, "phase2_evals" => diag.phase2_evals,
        "stop_reason" => string(diag.stop_reason),         "weights" => get(ENV, "HINF_WEIGHTS", "weights.json"), "design" => d.info, "wI" => collect(d.wI)), 2)
end
println("done: best score $best_score  lam $lam")
