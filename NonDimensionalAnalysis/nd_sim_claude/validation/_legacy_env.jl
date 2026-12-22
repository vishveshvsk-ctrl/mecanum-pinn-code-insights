# Loads the legacy stack (through the S3 script) for ONE plant set, read-only.
# Only validation scripts may include this file.
#
# Usage: load_legacy(mu, fcase) must be called once, at top level, before any legacy symbol.
const NDROOT = abspath(joinpath(@__DIR__, "..", ".."))
const REPO   = abspath(joinpath(NDROOT, ".."))
const VOUT   = joinpath(NDROOT, "results", "m_series_claude", "validation")
mkpath(VOUT)

ENV["MECANUM_JULIA_PROJECT"] = NDROOT
const LEGACY_MU    = parse(Float64, get(ENV, "ND_LEGACY_MU", "0.5"))
const LEGACY_CASE  = parse(Int, get(ENV, "ND_LEGACY_CASE", "1"))
const _ARGS_SAVED = copy(ARGS)
empty!(ARGS); append!(ARGS, ["--mu", string(LEGACY_MU), "--case", string(LEGACY_CASE), "--com", "1.0"])
include(joinpath(NDROOT, "s_series", "s3_closed_loop.jl"))
empty!(ARGS); append!(ARGS, _ARGS_SAVED)

include(joinpath(@__DIR__, "..", "src", "NDSim.jl"))
const ND = NDSim
using StaticArrays, Printf, Statistics, Random, LinearAlgebra

const LEGACY_FLAGS = (fix_spin_sign = true, roller_mz_plus = false, fix_yaw_arm = true)   # = hybrid_ctrl/plant.jl

"Legacy base dict with an absolute COM (Is by the parallel-axis theorem, I_G fixed)."
function legacy_base_com(aX, aY)
    b = deepcopy(Main.Profiles.load_base(joinpath(REPO, "trajectory_files_run_0p5_main")))
    c = b["platform"]["com_offset"]; m = b["platform"]["mass"]["m"]
    if (aX, aY) != (c["aX"], c["aY"])
        IG = b["platform"]["mass"]["Is"] - m * (c["aX"]^2 + c["aY"]^2)
        c["aX"] = aX; c["aY"] = aY
        b["platform"]["mass"]["Is"] = IG + m * (aX^2 + aY^2)
    end
    return b
end

"Legacy-equivalent absolute tolerances expressed in ND units."
function legacy_abstol(p)
    at = fill(1e-7, 30); at[1:3] .= 1e-8; at[5:8] .= 1e-8; at[19:26] .= 1e-10
    return at ./ ND.state_scales(p)
end

"Pass/fail line collector; results are appended to a per-check markdown fragment."
const REPORT = String[]
report(s) = (println(s); push!(REPORT, s))
function save_report(name)
    open(joinpath(VOUT, "$name.md"), "w") do io
        foreach(l -> println(io, l), REPORT)
    end
end
