# Tune the three loop-shaping time constants lambda = 1/wb of the H-infinity design (supplement S8.4).
#
#   julia --project=. -p 28 hybrid_ctrl_v3/hinf/tune_hinf.jl
#
# xNES, population 7, 10 generations (plus the PI-FF-lambda starting point), no local refinement.
# lambda_axis = f_axis * lambda_PI-FF with f in [0.3, 3] (corrected clean-tuned PI-FF, seed 3).
# Candidate score = mean v3 score over the 14 train14_v3 trajectories and 3 noise realisations
# (seeds 201-203, none of the 101-105 evaluation seeds), through the frozen corrected ESKF.
# Every weight is fixed; each candidate is a new synthesis. Results are appended to
# runs_hinf/candidates.jsonl, so an interrupted run resumes without repeating candidates.
using Distributed, JSON, Random, LinearAlgebra, Statistics, Printf, Dates

const OUT = abspath(joinpath(@__DIR__, "..", get(ENV, "HINF_TUNE", "eskf") == "oracle_noisy" ? "runs_hinf_nt" : "runs_hinf"))
const TUNE_SEEDS = (201, 202, 203)
const NGEN, POP, PENALTY = 10, 7, 2.0
const FBOUND = (log(0.3), log(3.0))

@everywhere include(joinpath($(@__DIR__), "common.jl"))
@everywhere include(joinpath($(@__DIR__), "controller.jl"))
@everywhere include(joinpath(HREPO, "hybrid_ctrl_v3", "controller_tuning", "stage_objective.jl"))
@everywhere using .StageObjectiveMod
@everywhere const ORACLE_NOISY = get(ENV, "HINF_TUNE", "eskf") == "oracle_noisy"
@everywhere begin
    const TRAJS = collect(trajset(:train14_v3, "trajectory_files_run_0p5_main"))
    const LIM = build_controller_v2(:pid, piff_kw())[3].lim
    const DESIGNS = Dict{NTuple{3,Float64},Any}()
    function design_cached(lam)
        get!(DESIGNS, lam) do
            try design_hinf(LIM, lam) catch e; sprint(showerror, e) end
        end
    end
    "Score of one (candidate, trajectory, seed): v3 score of the closed loop through the ESKF."
    function run_task(lam, ti, seed)
        d = design_cached(lam)
        d isa HinfDesign || return (NaN, false)
        try
            probe, ref, mode, bus = if ORACLE_NOISY
                # same protocol as the PID-CT / ASMC noisy stage: raw noisy sensor state, no ESKF
                po = build_controller_v2(:pid, hinf_kw(d))[3]
                run_controller_v2(:pid, :noisy, TRAJS[ti]; pid_o=po, seed=seed)
            else
                run_closed_loop_eskf(:pid, hinf_kw(d), TRAJS[ti]; noise_seed=seed)
            end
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

const KW = piff_kw()
const LAM_PIFF = (KW.lam_inner_x, KW.lam_inner_y, KW.lam_inner_psi)
lam_of(x) = ntuple(i -> LAM_PIFF[i] * exp(clamp(x[i], FBOUND...)), 3)

# ---- resume store ----
mkpath(OUT)
const LOG = joinpath(OUT, "candidates.jsonl")
const KNOWN = Dict{String,Any}()
isfile(LOG) && for l in eachline(LOG); r = JSON.parse(l); KNOWN[r["key"]] = r; end
key(lam) = join((@sprintf("%.6g", v) for v in lam), ",")

"Mean score of each candidate (design failure or any failed run -> PENALTY)."
function evaluate(lams, gen)
    todo = [lam for lam in lams if !haskey(KNOWN, key(lam))]
    tasks = [(lam, ti, s) for lam in todo for ti in eachindex(TRAJS_MASTER) for s in TUNE_SEEDS]
    res = pmap(t -> run_task(t...), tasks)
    for (c, lam) in enumerate(todo)
        r = res[(c-1)*length(TRAJS_MASTER)*length(TUNE_SEEDS) + 1 : c*length(TRAJS_MASTER)*length(TUNE_SEEDS)]
        ok = all(x -> x[2], r)
        score = ok ? mean(x[1] for x in r) : PENALTY
        rec = Dict("key" => key(lam), "gen" => gen, "lam" => collect(lam), "score" => score,
                   "ok" => ok, "n_failed" => count(x -> !x[2], r))
        KNOWN[rec["key"]] = rec
        open(LOG, "a") do io; println(io, JSON.json(rec)); end
    end
    return [KNOWN[key(lam)]["score"] for lam in lams]
end
const TRAJS_MASTER = collect(trajset(:train14_v3, "trajectory_files_run_0p5_main"))

function xnes()
    d = 3; rng = MersenneTwister(1)
    ημ = 1.0; ησ = ηB = (3 + log(d)) / (5 * d * sqrt(d))
    u = [max(0.0, log(POP / 2 + 1) - log(k)) for k in 1:POP]; u ./= sum(u); u .-= 1 / POP
    μ = zeros(d); σ = 0.5; B = Matrix{Float64}(I, d, d)
    best = (Inf, zeros(d))
    t0 = time()
    c0 = evaluate([lam_of(zeros(d))], 0)[1]
    @printf("gen 0  PI-FF lambda  score %.5f\n", c0); flush(stdout)
    best = (c0, zeros(d))
    for g in 1:NGEN
        Z = [randn(rng, d) for _ in 1:POP]
        X = [μ .+ σ .* (B * z) for z in Z]
        f = evaluate([lam_of(x) for x in X], g)
        order = sortperm(f)
        Gδ = sum(u[k] .* Z[order[k]] for k in 1:POP)
        GM = sum(u[k] .* (Z[order[k]] * Z[order[k]]' - I) for k in 1:POP)
        Gσ = tr(GM) / d; GB = GM - Gσ * I
        μ .+= ημ * σ * (B * Gδ); σ *= exp(ησ / 2 * Gσ); B = B * exp(ηB / 2 * GB)
        B ./= det(B)^(1 / d)
        i = argmin(f); f[i] < best[1] && (best = (f[i], X[i]))
        @printf("gen %2d  best %.5f  mean %.5f  sigma %.3f  overall best %.5f  (%.0f min)\n",
                g, minimum(f), mean(f), σ, best[1], (time() - t0) / 60); flush(stdout)
    end
    return best
end

best = xnes()
lam = lam_of(best[2])
d = design_hinf(LIM, lam)
open(joinpath(OUT, "best_config.json"), "w") do io
    JSON.print(io, Dict("lam" => collect(lam), "f_over_piff" => exp.(clamp.(best[2], FBOUND...)),
        "best_score" => best[1], "tune_seeds" => collect(TUNE_SEEDS), "n_candidates" => length(KNOWN),
        "piff_lam" => collect(LAM_PIFF), "design" => d.info,
        "wI" => collect(d.wI)), 2)
end
println("best lambda ", lam, "  score ", best[1], "  candidates ", length(KNOWN))
