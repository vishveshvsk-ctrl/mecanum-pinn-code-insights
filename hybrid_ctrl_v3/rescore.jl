# Score saved tuned configs under a chosen governor and plant sign (clean oracle feedback,
# train14_v3, metric v3), exactly as the tuner scores them.
#
#   julia --project=. hybrid_ctrl_v3/rescore.jl <gov: old|new> <plant: old|new> <label=config.json>...
#
# gov old = hybrid_ctrl_v2 stack, new = hybrid_ctrl_v3 (roller-drag sign corrected).
# plant old = hybrid_ctrl/plant.jl with the contact spin-rate sign as it was before 2026-12-08,
# patched in memory only.
const ROOT = abspath(joinpath(@__DIR__, ".."))
cd(ROOT)
const GOV, PLANT = ARGS[1], ARGS[2]
const STACK = joinpath(ROOT, GOV == "old" ? "hybrid_ctrl_v2" : "hybrid_ctrl_v3")

include(joinpath(STACK, "tune_controller_v2.jl"))
include(joinpath(STACK, "controller_tuning", "trajsets.jl"));        using .TrajSetsMod
include(joinpath(STACK, "controller_tuning", "pid_cascade.jl"));     using .PIDCascadeMod
include(joinpath(STACK, "controller_tuning", "mpc_design.jl"));      using .MPCDesignMod
include(joinpath(STACK, "controller_tuning", "stage_objective.jl")); using .StageObjectiveMod
using JSON

if PLANT == "old"
    src = read(joinpath(ROOT, "hybrid_ctrl", "plant.jl"), String)
    i = first(findfirst("function plant_rhs!(", src))
    j = last(findnext("\nend\n", src, i))
    fn = src[i:j]
    new_line = "wzi   = @. psi_dot - gi * sti_t * cdi"
    occursin(new_line, fn) || error("spin line not found in plant.jl")
    Base.include_string(PlantMod, replace(fn, new_line => "wzi   = @. psi_dot + gi * sti_t * cdi"))
end

function score(cfgpath)
    c = JSON.parsefile(cfgpath); g = c["best_gains"]
    trajs = trajset(:train14_v3, "trajectory_files_run_0p5_main")
    if startswith(c["controller"], "asmc")
        space = ASMC_SPACE_V2
        kfloor = ControllerV2Mod.ASMCControllerV2(lim = default_physical_limits()).K_floor
        freeze = (eps_floor_xy = 0.02, eps_floor_psi = 0.08, use_demand_k = true,
                  kmax_contact_b = true, enforce_k_floor = true, kmax_sched_floor = kfloor)
        ctrl = :asmc
    else
        space = PID_SPACE_V2
        freeze = (N = 4.0, feedforward = true); ctrl = :pid
    end
    theta = log.([Float64(g[r[1]]) for r in space])
    obj = make_stage_objective(ctrl, space, trajs, :clean; seed = c["seed"], freeze = freeze,
                               lambda_chatter = 0.36, metric = :v3)
    return obj(theta)
end

for arg in ARGS[3:end]
    label, path = split(arg, "="; limit = 2)
    s = score(String(path))
    println("RESCORE gov=$GOV plant=$PLANT $label score=", s isa Number ? s : s[1],
            " saved=", JSON.parsefile(String(path))["best_score"])
    flush(stdout)
end
