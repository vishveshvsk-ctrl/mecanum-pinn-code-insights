# Shared campaign setup: module, plant sets, paths.
include(joinpath(@__DIR__, "..", "src", "NDSim.jl"))
using .NDSim, StaticArrays, Statistics, Printf, JSON, LinearAlgebra
const ND = NDSim
const NDSIM_DIR = abspath(joinpath(@__DIR__, ".."))
const NDROOT = abspath(joinpath(NDSIM_DIR, ".."))
const RESDIR = joinpath(NDROOT, "results", "m_series_claude")
const PLAN_PATH = joinpath(RESDIR, "m_plan.json")

const MU = 0.5
const FCASE = 2                 # low viscous damping, Adamov coupling kept
const COMS = ["c0" => (0.0, 0.0), "w1" => (0.0772, 0.0493), "w2" => (0.0772, -0.0493),
              "w3" => (-0.0772, 0.0493), "w4" => (-0.0772, -0.0493)]

"NDParams of one campaign COM set (both quirk fixes on unless overridden)."
plant_for(label::AbstractString; base = ND.load_base(), kw...) =
    (c = Dict(COMS)[label]; ND.NDParams(base; mu = MU, friction_case = FCASE, aX = c[1], aY = c[2], kw...))
all_plants(; kw...) = [(l, plant_for(l; kw...)) for (l, _) in COMS]

"rho = gamma_hat / gamma_lin and the (gamma_lin, gamma_hat) >< 1 cell (same rule as m_aggregate.py)."
function add_gamma_cols!(wd, g, l)
    (isfinite(g) && isfinite(l) && l > 0) || return wd
    wd[:rho] = g / l
    wd[:gamma_cell] = "\"lin" * (l < 1 ? "<1" : ">=1") * ",hat" * (g > 1 ? ">1" : "<1") * "\""
    return wd
end
