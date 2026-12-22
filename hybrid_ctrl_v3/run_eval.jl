# Run a hybrid_ctrl_v2 evaluation script on the corrected campaign. The v2 script is read and
# redirected in memory (nothing in hybrid_ctrl_v2 is edited): corrected controllers, retuned
# gains (best tuning score per controller and stage), corrected ESKF seed 4, outputs under
# hybrid_ctrl_v3/. PID-FB rows are dropped.
#
#   julia --project=. -t 1 hybrid_ctrl_v3/run_eval.jl <eskf|noisy_pid|noisy_asmc|noisytuned|clean_components|error_budget> [script args]
#   V3_TIER=test_v3 for the held-out tier, as in v2.
const REPO = abspath(joinpath(@__DIR__, ".."))
const V2DIR = joinpath(REPO, "hybrid_ctrl_v2")
const WHICH = popfirst!(ARGS)

# every pair must match, so a changed v2 script fails loudly instead of using old inputs
function redirect(src, pairs...)
    for (from, to) in pairs
        occursin(from, src) || error("not found in v2 script: $from")
        src = replace(src, from => to)
    end
    return src
end

const TUNE = "\"hybrid_ctrl_v2\", \"tune_controller_v2.jl\"" => "\"hybrid_ctrl_v3\", \"tune_controller_v2.jl\""
# P1_RUNS=_p1_0p1 selects the controllers retuned at 0.1x p1 (runs_asmc_p1_0p1, runs_pid_p1_0p1)
const P1RUNS = get(ENV, "P1_RUNS", "")
# winning seed per controller; defaults = the nominal campaign, overridden for the 0.1x retune
const S_ACT = get(ENV, "S_ASMC_CT", "5"); const S_ANT = get(ENV, "S_ASMC_NT", "4")
const S_PCT = get(ENV, "S_PID_CT", "3");  const S_PNT = get(ENV, "S_PID_NT", "4")
const ASMC_RUNS = "hybrid_ctrl_v2/runs_asmc_v3" => "hybrid_ctrl_v3/runs_asmc$P1RUNS"
const PID_RUNS = "hybrid_ctrl_v2/runs_pid_v3" => "hybrid_ctrl_v3/runs_pid$P1RUNS"
const RESULTS = "hybrid_ctrl_v2/results_v3" => "hybrid_ctrl_v3/results_v3"

load(name, pairs...) = let path = joinpath(V2DIR, name)
    include_string(Main, redirect(read(path, String), pairs...), path)
end

mkpath(joinpath(REPO, "hybrid_ctrl_v3", "results_v3"))

# scheduler_v2.jl (used by the ESKF evaluation) is loaded with the plant p1 scaled by env P1_PLANT_SCALE (default 1.0 = unchanged; diagnostic plant-only mismatch);
# the file itself is not edited. Controllers and estimator keep the nominal model.
function include_sched_v2()
    path = joinpath(V2DIR, "scheduler_v2.jl")
    from = "plant_p = Main.PlantMod.PlantODEParams(params, chi, p1, p2, coupling, lugre, motor, bus)"
    to = "plant_p = Main.PlantMod.PlantODEParams(params, chi, p1 * parse(Float64, get(ENV, \"P1_PLANT_SCALE\", \"1.0\")), p2, coupling, lugre, motor, bus)"
    src = read(path, String); occursin(from, src) || error("plant_p line not found in scheduler_v2.jl")
    include_string(Main, replace(src, from => to), path)
end

if WHICH == "noisy_pid"
    load("eval_v3_noisy_pid.jl", TUNE, PID_RUNS, RESULTS,
         "(\"FB (seed3)\", \"CT (seed5)\")" => "(\"CT (seed3)\",)",
         "CFG = (CFGNAMES[1] => kw_of(\"fb\", 3), CFGNAMES[2] => kw_of(\"ct\", 5))" =>
         "CFG = (CFGNAMES[1] => kw_of(\"ct\", 3),)")
elseif WHICH == "noisy_asmc"
    load("eval_v3_noisy_asmc.jl", TUNE, ASMC_RUNS, RESULTS,
         "(\"ASMC (seed2)\",)" => "(\"ASMC (seed5)\",)",
         "asmc_kw(2)" => "asmc_kw(5)",
         "CT (seed5)" => "CT (seed3)")
elseif WHICH == "noisytuned"
    load("eval_v3_noisytuned.jl", TUNE, ASMC_RUNS, PID_RUNS, RESULTS,
         "(\"ASMC nt(s4)\", \"PID-CT nt(s4)\", \"PID-FB nt(s4)\")" => "(\"ASMC nt(s4)\", \"PID-CT nt(s4)\")",
         "\"ASMC ct(s2)\"" => "\"ASMC ct(s5)\"", "\"ASMC (seed2)\"" => "\"ASMC (seed5)\"",
         "\"PID-CT ct(s5)\"" => "\"PID-CT ct(s3)\"", "\"CT (seed5)\"" => "\"CT (seed3)\"",
         ",\n               (\"PID-FB nt(s4)\", \"PID-FB ct(s3)\", \"hybrid_ctrl_v3/results_v3/pid_v3_noisy_eval\$(TSFX).jls\",  \"FB (seed3)\"))" => ")",
         ",\n       (NAMES[3], :pid,  pid_kw(\"hybrid_ctrl_v3/runs_pid/seed4/pid_v2_fb_noisy/best_config.json\")))" => ")")
elseif WHICH == "clean_components"
    load("eval_v3_clean_components.jl", TUNE, ASMC_RUNS, PID_RUNS, RESULTS,
         "asmc_kw(2))" => "asmc_kw(5))", "pid_kw(\"ct\", 5))," => "pid_kw(\"ct\", 3)))",
         "\n       (\"PID-FB\", :pid,  pid_kw(\"fb\", 3)))" => "",
         "(\"ASMC\", \"PID-FB\")" => "(\"ASMC\",)",
         "f = R[\"PID-FB\"].tk[i]" => "f = NaN")
elseif WHICH == "eskf"
    load("eval_controllers_eskf_v3.jl", TUNE,
         "include(joinpath(ROOT, \"hybrid_ctrl_v2\", \"scheduler_v2.jl\"))" => "Main.include_sched_v2()",
         "\"hybrid_ctrl_v2\", \"runs_estimator_v4_mu0p5_train12\"" => "\"hybrid_ctrl_v3\", \"runs_estimator_corrected\"")
    include(joinpath(REPO, "hybrid_ctrl_v3", "hinf", "controller.jl"))   # H-infinity (own implementation)
    const HINF_KW = let b = JSON.parsefile(get(ENV, "HINF_CFG", joinpath(REPO, "hybrid_ctrl_v3", "runs_hinf", "best_config.json"))),
                        lim = build_controller_v2(:pid, (lam_inner_x=0.1, lam_inner_y=0.1, lam_inner_psi=0.1, N=4.0, feedforward=true))[3].lim
        hinf_kw(design_hinf(lim, Vector{Float64}(b["lam"])))
    end
    load("eval_v3_eskf.jl",
         "include(joinpath(@__DIR__, \"eval_controllers_eskf_v3.jl\"))" => "",
         "\"hybrid_ctrl_v2\", \"runs_asmc_v3\"" => "\"hybrid_ctrl_v3\", \"runs_asmc$P1RUNS\"",
         "\"hybrid_ctrl_v2\", \"runs_pid_v3\"" => "\"hybrid_ctrl_v3\", \"runs_pid$P1RUNS\"",
         "(\"ASMC ct(s2)\",   :asmc, asmc_kw_v3(_A(2, \"clean\")))" => "(\"ASMC ct(s5)\",   :asmc, asmc_kw_v3(_A($S_ACT, \"clean\")))",
         "(\"ASMC nt(s4)\",   :asmc, asmc_kw_v3(_A(4, \"noisy\")))" => "(\"ASMC nt(s4)\",   :asmc, asmc_kw_v3(_A($S_ANT, \"noisy\")))",
         "(\"PID-CT nt(s4)\", :pid,  pid_kw_v3(_P(4, \"ct\", \"noisy\")))" => "(\"PID-CT nt(s4)\", :pid,  pid_kw_v3(_P($S_PNT, \"ct\", \"noisy\")))",
         "(\"PID-CT ct(s5)\", :pid,  pid_kw_v3(_P(5, \"ct\", \"clean\")))" => "(\"PID-CT ct(s3)\", :pid,  pid_kw_v3(_P($S_PCT, \"ct\", \"clean\")))",
         "    (\"PID-FB ct(s3)\", :pid,  pid_kw_v3(_P(3, \"fb\", \"clean\"))),\n" => "",
         "        haskey(means, lab) || continue\n        cl, ns" => "        (haskey(means, lab) && haskey(ORACLE_CLEAN, lab)) || continue\n        cl, ns",
         (haskey(ENV, "HINF_ONLY") ? (("for (label, family, kw) in CONFIGS_V3, tr in trajs" =>
             "for (label, family, kw) in filter(c -> c[1] == \"H-inf nt\", CONFIGS_V3), tr in trajs"),) :
          haskey(ENV, "NO_HINF") ? (("for (label, family, kw) in CONFIGS_V3, tr in trajs" =>
             "for (label, family, kw) in filter(c -> c[1] != \"H-inf nt\", CONFIGS_V3), tr in trajs"),) : ())...,
         "    (\"PID-FB nt(s4)\", :pid,  pid_kw_v3(_P(4, \"fb\", \"noisy\"))),\n" => "    (\"H-inf nt\", :pid, Main.HINF_KW),\n")
    Base.invokelatest(main_v3)
elseif WHICH == "error_budget"
    load("diag_v3_error_budget.jl", TUNE,
         "\"runs_eskf_v3_train14\" : \"runs_eskf_v3_test\"" => "\"runs_eskf_train\" : \"runs_eskf_test\"",
         "dir = joinpath(ROOT, \"hybrid_ctrl_v2\", ESKFDIR)" => "dir = joinpath(ROOT, \"hybrid_ctrl_v3\", ESKFDIR)",
         "over all 6 configs" => "over all 4 configs")
else
    error("unknown evaluation $WHICH")
end
