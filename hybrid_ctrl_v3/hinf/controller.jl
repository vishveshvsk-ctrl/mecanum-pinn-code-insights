# Runtime H-infinity inner loop and design builder. Include after common.jl and synthesis.jl.
#
# The cascade is PI-FF's: same outer pose loop (Kpos = 1/(4 lambda)), gate beta, no-slip
# feedforward. Only the per-axis velocity feedback differs. It is a PIDControllerV2 with
# `fb_override` set, so nothing else in the controller changes.
using JSON

include(joinpath(@__DIR__, "synthesis.jl"))
using .HinfSynth

# Mismatch weight published in supplement Table S9 (zeros/poles/DC and high-frequency gain),
# kept by decision: refitting it from corrected data was not reproducible. (k, zero, pole) of
# k (s+z)^2/(s+p)^2 with k the high-frequency gain.
const WD_PUBLISHED = ((9.96, 11.7, 42.2), (11.5, 9.2, 37.1), (2.33, 1208.0, 735.0))
const WEIGHTS_JSON = joinpath(@__DIR__, get(ENV, "HINF_WEIGHTS", "weights.json"))
const AXES = ("x", "y", "psi")

"Mismatch weight: refit from the corrected data when the weights file has one (`WD_kzp`), else the published one."
function wd_axis(i)
    w = JSON.parsefile(WEIGHTS_JSON)[AXES[i]]
    k, z, p = haskey(w, "WD_kzp") ? Float64.(w["WD_kzp"]) : WD_PUBLISHED[i]
    tf2ss(k .* [1, 2z, z^2], [1, 2p, p^2])
end
wd_published(i) = let (k, z, p) = WD_PUBLISHED[i]; tf2ss(k .* [1, 2z, z^2], [1, 2p, p^2]) end
function wu_fitted(i)
    w = JSON.parsefile(WEIGHTS_JSON)[AXES[i]]["WU"]
    tf2ss(Float64.(w["num"]), Float64.(w["den"]))
end

"Immutable discretised design of the three axes (safe to share between controller instances)."
struct HinfDesign
    lam::NTuple{3,Float64}
    gamma::NTuple{3,Float64}
    discI::NTuple{3,NTuple{3,Float64}}                 # (B, C, D) of the integrator (A = 1)
    discS::NTuple{3,Tuple{Matrix{Float64},Vector{Float64},Vector{Float64},Float64}}  # (A, B, C, D)
    wI::NTuple{3,Float64}                              # clamp on the integrator output [N m]
    info::Vector{Any}
end

"Design all three axes for the given loop-shaping time constants (lambda = 1/wb)."
function design_hinf(lim, lam; wI=nothing)
    wI = wI === nothing ? Main.ControllerV2Mod.imax_from_measured(lim, SVector(1.0, 1.0, 1.0), true) : wI
    ds = [design_axis(lim.m_eff[i], lim.d_eff[i], 1 / lam[i], wu_fitted(i), wd_axis(i)) for i in 1:3]
    all(d -> all(values(d.checks)), ds) || error("acceptance checks failed: " *
        join(["$(AXES[i]):" * join([string(k) for (k, v) in pairs(ds[i].checks) if !v], ",")
              for i in 1:3 if !all(values(ds[i].checks))], " "))
    discI = ntuple(i -> (ds[i].disc_i.B[1], ds[i].disc_i.C[1], ds[i].disc_i.D[1]), 3)
    discS = ntuple(i -> (copy(ds[i].disc_s.A), vec(ds[i].disc_s.B), vec(ds[i].disc_s.C), ds[i].disc_s.D[1]), 3)
    info = [(axis=AXES[i], gamma=ds[i].gamma, wc=ds[i].wc, pm=ds[i].pm, peakS=ds[i].peakS, rs=ds[i].rs,
             order=ds[i].order, ki=ds[i].ki, pole_moved=ds[i].pole_moved) for i in 1:3]
    return HinfDesign(Tuple(lam), ntuple(i -> ds[i].gamma, 3), discI, discS, Tuple(wI), info)
end

"Stateful feedback law, one per controller instance. Called as fb(e, dt), e = vhat - V_cmd."
mutable struct HinfFeedback
    d::HinfDesign
    xi::Vector{Float64}
    xs::Vector{Vector{Float64}}
end
HinfFeedback(d::HinfDesign) = HinfFeedback(d, zeros(3), [zeros(length(d.discS[i][2])) for i in 1:3])

function (f::HinfFeedback)(e, dt)
    out = zeros(3)
    for i in 1:3
        u = -e[i]                                  # velocity error  V_cmd - vhat
        bi, ci, di = f.d.discI[i]
        As, Bs, Cs, Ds = f.d.discS[i]
        yi = ci * f.xi[i] + di * u
        ys = Ds * u + sum((Cs[j] * f.xs[i][j] for j in eachindex(Cs)); init=0.0)
        out[i] = yi + ys
        # integrator: clamp its own output (same wrench budget as the PI integral)
        lim = f.d.wI[i] / abs(ci)
        f.xi[i] = clamp(f.xi[i] + bi * u, -lim, lim)
        f.xs[i] = As * f.xs[i] .+ Bs .* u
    end
    return SVector{3,Float64}(out)
end

"NamedTuple accepted by build_controller_v2(:pid, ...)."
function hinf_kw(d::HinfDesign)
    (lam_inner_x=d.lam[1], lam_inner_y=d.lam[2], lam_inner_psi=d.lam[3], N=4.0, feedforward=true,
     fb_factory=() -> HinfFeedback(d))
end
