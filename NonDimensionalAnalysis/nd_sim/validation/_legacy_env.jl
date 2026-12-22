# =============================================================================
# validation/_legacy_env.jl — shared loader for the validation layer.
# This is the ONLY code in nd_sim allowed to include legacy files / read
# archived results (brief §3 standalone rule). Included by v_a..v_d.
# =============================================================================
const NDROOT   = abspath(joinpath(@__DIR__, "..", ".."))          # NonDimensionalAnalysis/
const NDSIMDIR = joinpath(NDROOT, "nd_sim")
const RESDIR   = joinpath(NDROOT, "results")
const MSERIES  = joinpath(RESDIR, "m_series")

ENV["MECANUM_JULIA_PROJECT"] = NDROOT
# Legacy stack: run_one.jl + hybrid_ctrl/* + lib/controllers_v2.jl (lib copies;
# originals untouched). Defines Main.PlatformParams, Main.PlantMod,
# Main.LuGreParams, Main.sawtooth_approx, Main.lugre_dyn_rates,
# Main.BusMod, Main.SchedulerMod, Main.ControllerV2Mod, Main.Profiles, ...
include(joinpath(NDROOT, "lib", "tune_controller_v2.jl"))

# The production ND code base.
include(joinpath(NDSIMDIR, "src", "NDSim.jl"))
using .NDSim

"Legacy base dict from the archived config dir, with COM override + parallel axis."
function legacy_base(com; mu=0.5)
    b = Profiles.load_base(joinpath(ROOT, "trajectory_files_run_0p5_main"))
    b["physics"]["mu_friction"] = mu
    c = b["platform"]["com_offset"]
    if com !== nothing
        mm = b["platform"]["mass"]["m"]
        IG = b["platform"]["mass"]["Is"] - mm * (c["aX"]^2 + c["aY"]^2)
        c["aX"], c["aY"] = com
        b["platform"]["mass"]["Is"] = IG + mm * (com[1]^2 + com[2]^2)
    end
    return b
end

"The five M-series COM sets (brief §4 table)."
const COM_SETS = Dict("c0" => (0.0, 0.0), "w1" => (0.0772, 0.0493),
                      "w2" => (0.0772, -0.0493), "w3" => (-0.0772, 0.0493),
                      "w4" => (-0.0772, -0.0493))
const ASBUILT_COM = (0.016, -0.026)

"NDParams for a COM label, with explicit quirk flags."
function nd_params(com; mu=0.5, case=2, fix_roller_sign=true, fix_yaw_arm=true)
    NDParams(load_base_toml(); mu=mu, friction_case=case, aX=com[1], aY=com[2],
             fix_roller_sign=fix_roller_sign, fix_yaw_arm=fix_yaw_arm)
end
