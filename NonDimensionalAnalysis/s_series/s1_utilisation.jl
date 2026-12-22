#!/usr/bin/env julia
# =============================================================================
# s1_utilisation.jl — S-series stage S1: a-priori (no-slip) utilisation map.
#
# For each ND motion point (u, nu, Pi_a, beta) of the aggressive-transient class
# (ramp from rest to the target body velocity in time T), compute the rigid
# no-slip contact forces and wheel torques along the ramp and the per-wheel
# utilisations
#     eta_f,i = sqrt(F_par,i^2 + F_perp,i^2) / (mu N_i)      friction circle
#     eta_V,i = |V_i| / V_max                                  voltage (back-EMF incl.)
#     eta_I,i = |i_i| / i_max                                  current
# using the same master envelope as the four-wheel governor (PhysicalLimits,
# docs/Mecanum_Analytical_Limits_AxisVel_AccelEnvelope.tex eq:alloc/eq:master)
# and the quasi-static motor map of hybrid_ctrl/plant.jl.
#
# ND motion -> physical:  V0 = u v_nl,  Omega0 = nu V0 / h,
#                         a = Pi_a mu g (along beta),  alpha = nu Pi_a mu g / h.
# Pi_a = 0 is the cruise slice (steady motion).
#
# Outputs (NonDimensionalAnalysis/results/s_series/):
#   s1_grid.csv      every grid point: utilisations, binding mechanism and wheel
#   s1_edges.csv     per (u, nu, beta): cruise eta, Pi_a at eta = 0.8 and at eta = 1
#   s1_summary.md    envelope summary
#
# Usage (from NonDimensionalAnalysis/):
#   MECANUM_JULIA_PROJECT=$PWD julia --project=. -t 24 $PWD/s_series/s1_utilisation.jl \
#       [--mu 0.8] [--case 2] [--com 1.0]
# =============================================================================
const NDROOT = abspath(joinpath(@__DIR__, ".."))
const ROOT   = abspath(joinpath(NDROOT, ".."))

include(joinpath(NDROOT, "lib", "tune_controller_v2.jl"))   # lib copy; originals untouched   # PlatformParams, PlantMod, ControllerV2Mod
using StaticArrays, LinearAlgebra, Printf, Statistics

argval(flag, default) = (i = findfirst(==(flag), ARGS)) === nothing ? default : parse(Float64, ARGS[i + 1])
const MU    = argval("--mu", 0.8)
const FCASE = Int(argval("--case", 2))
const COMX  = argval("--com", 1.0)          # COM offset multiplier (base offset x this)
const G0    = 9.81

const OUTDIR = joinpath(NDROOT, "results", "s_series")
const TAG1 = @sprintf("mu%.2f_case%d_com%.1f", MU, FCASE, COMX)   # per-plant-set file names
mkpath(OUTDIR)

# ---- plant set -----------------------------------------------------------------
base = Profiles.load_base(joinpath(ROOT, "trajectory_files_run_0p5_main"))
if COMX != 1.0
    base["platform"]["com_offset"]["aX"] *= COMX
    base["platform"]["com_offset"]["aY"] *= COMX
end
const P     = Main.PlatformParams(base; mu_friction = MU)
const LIM   = ControllerV2Mod.PhysicalLimits(P; mu = MU, friction_case = FCASE, four_wheel = true)
const MOTOR = Main.PlantMod.MotorParams()
const P1    = FCASE == 1 ? P.p1_case1 : P.p1_case2
const VNL   = P.R * MOTOR.V_max / (MOTOR.Kb * MOTOR.G)          # no-load rim speed [m/s]

# ---- no-slip inverse dynamics ----------------------------------------------------
"""Per-wheel utilisations at body velocity v=(Vx,Vy,psidot), acceleration a=(ax,ay,alpha)."""
function utilisation(v::SVector{3,Float64}, a::SVector{3,Float64})
    Vx, Vy, w = v; ax, ay, al = a
    m, ms, Is, aX, aY = LIM.m, LIM.ms, LIM.Is, LIM.aX, LIM.aY
    b = SVector(ms*ax - m*aY*al - ms*w*Vy - m*aX*w^2,
                ms*ay + m*aX*al + ms*w*Vx - m*aY*w^2 - LIM.Phi_y*Vy,
                -m*aY*ax + m*aX*ay + Is*al + m*w*(aX*Vx + aY*Vy) - LIM.Phi_psi*w)
    Fpar = LIM.Apar_pinv * b
    dl, px, py = P.delta, P.wc_x, P.wc_y
    ef = MVector{4,Float64}(undef); eV = similar(ef); eI = similar(ef)
    for i in 1:4
        Fperp = LIM.kperp[i] * (Vy + w * px[i])
        ef[i] = hypot(Fpar[i], Fperp) / LIM.mu_N[i]
        # no-slip wheel kinematics (roller phase 0)
        om  = (Vx - w*py[i] + tan(dl[i]) * (Vy + w*px[i])) / P.R
        omd = (ax - al*py[i] + tan(dl[i]) * (ay + al*px[i])) / P.R
        Fx  = Fpar[i] * cos(dl[i]) - Fperp * sin(dl[i])          # body-x contact force
        tau = P.J_wheel * omd + P1 * om + P.R * Fx              # wheel torque demand
        wm  = MOTOR.G * om
        cur = (tau / (MOTOR.G * MOTOR.eta) + MOTOR.tau_f * sign(wm)) / MOTOR.Kt
        V   = MOTOR.Ra * cur + MOTOR.Kb * wm
        eV[i] = abs(V) / MOTOR.V_max
        eI[i] = abs(cur) / MOTOR.i_max
    end
    return ef, eV, eI
end

"""Peak utilisation over a ramp from rest to the target (s = fraction of the ramp)."""
function ramp_peak(u, nu, beta, Pia; ns = 21)
    V0 = u * VNL; Om0 = nu * V0 / P.h
    vt = SVector(V0*cos(beta), V0*sin(beta), Om0)
    acc = Pia * MU * G0
    at = SVector(acc*cos(beta), acc*sin(beta), nu * acc / P.h)
    best = (eta = -1.0, ef = 0.0, eV = 0.0, eI = 0.0, mech = "", wheel = 0, s = 0.0)
    for s in range(0.0, 1.0; length = ns)
        ef, eV, eI = utilisation(s .* vt, Pia > 0 ? at : zero(at))
        mf, mV, mI = maximum(ef), maximum(eV), maximum(eI)
        eta = max(mf, mV, mI)
        if eta > best.eta
            mech, wh = mf >= max(mV, mI) ? ("friction", argmax(ef)) :
                       mV >= mI          ? ("voltage",  argmax(eV)) : ("current", argmax(eI))
            best = (eta = eta, ef = mf, eV = mV, eI = mI, mech = mech, wheel = wh, s = s)
        end
    end
    return best
end

"""Smallest Pi_a in (0, hi] at which the ramp peak reaches `target` (bisection)."""
function pia_at(u, nu, beta, target; hi = 3.0, tol = 1e-4)
    ramp_peak(u, nu, beta, 0.0).eta >= target && return 0.0
    ramp_peak(u, nu, beta, hi).eta < target && return Inf
    lo = 0.0
    while hi - lo > tol
        mid = 0.5 * (lo + hi)
        ramp_peak(u, nu, beta, mid).eta >= target ? (hi = mid) : (lo = mid)
    end
    return hi
end

# ---- grid ------------------------------------------------------------------------
const US   = [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9]
const NUS  = [0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0]
const BETA = collect(0:15:345)
const PIAS = [0.0; exp10.(range(-2, 0; length = 8))]

function main()
    t0 = time()
    @printf("S1: mu=%.2f case=%d COMx%.1f  v_nl=%.3f m/s  muN=%s  Phi=(%.1f, %.3f)\n",
            MU, FCASE, COMX, VNL, string(round.(LIM.mu_N, digits = 1)), LIM.Phi_y, LIM.Phi_psi)

    grid = [(u, nu, bd, pa) for u in US, nu in NUS, bd in BETA, pa in PIAS] |> vec
    rows = Vector{String}(undef, length(grid))
    Threads.@threads for k in eachindex(grid)
        u, nu, bd, pa = grid[k]
        r = ramp_peak(u, nu, deg2rad(bd), pa)
        rows[k] = @sprintf("%.3f,%.2f,%d,%.5f,%.4f,%.4f,%.4f,%.4f,%s,%d,%.2f", u, nu, bd, pa,
                           r.eta, r.ef, r.eV, r.eI, r.mech, r.wheel, r.s)
    end
    open(joinpath(OUTDIR, "s1_$(TAG1)_grid.csv"), "w") do io
        println(io, "u,nu,beta_deg,Pi_a,eta,eta_f,eta_V,eta_I,binding,wheel,s_at_peak")
        foreach(r -> println(io, r), rows)
    end

    lines = [(u, nu, bd) for u in US, nu in NUS, bd in BETA] |> vec
    erows = Vector{Any}(undef, length(lines))
    Threads.@threads for k in eachindex(lines)
        u, nu, bd = lines[k]
        c = ramp_peak(u, nu, deg2rad(bd), 0.0)
        p08 = pia_at(u, nu, deg2rad(bd), 0.8)
        p10 = pia_at(u, nu, deg2rad(bd), 1.0)
        pk = isfinite(p10) && p10 > 0 ? ramp_peak(u, nu, deg2rad(bd), p10) : c
        erows[k] = (u = u, nu = nu, beta = bd, eta0 = c.eta, mech0 = c.mech,
                    p08 = p08, p10 = p10, mech1 = pk.mech, wheel1 = pk.wheel)
    end
    open(joinpath(OUTDIR, "s1_$(TAG1)_edges.csv"), "w") do io
        println(io, "u,nu,beta_deg,eta_cruise,binding_cruise,Pi_a_eta0p8,Pi_a_eta1,binding_at_edge,wheel_at_edge")
        for r in erows
            @printf(io, "%.3f,%.2f,%d,%.4f,%s,%.5f,%.5f,%s,%d\n", r.u, r.nu, r.beta, r.eta0, r.mech0,
                    r.p08, r.p10, r.mech1, r.wheel1)
        end
    end

    # ---- summary ----
    open(joinpath(OUTDIR, "s1_$(TAG1)_summary.md"), "w") do io
        println(io, "# S1 — a-priori utilisation map\n")
        @printf(io, "Plant set: mu = %.2f, friction case %d (p1 = %.4g, p2 = %.4g), COM x%.1f, ",
                MU, FCASE, P1, FCASE == 1 ? P.p2_case1 : P.p2_case2, COMX)
        @printf(io, "v_nl = %.3f m/s, mu*N_i = %s N.\n\n", VNL, string(round.(LIM.mu_N, digits = 1)))
        println(io, "Aggressive-transient class: ramp from rest to (u, nu, beta) at acceleration Pi_a*mu*g. ",
                "eta = max over wheels and ramp of (friction-circle, voltage, current) utilisation, no-slip.\n")
        println(io, "## Cruise feasibility (Pi_a = 0): max u with eta < 1, by nu (min / median / max over beta)\n")
        println(io, "| nu | u_max min | u_max median | u_max max | binding at the edge (most common) |")
        println(io, "|---|---|---|---|---|")
        for nu in NUS
            umax = Float64[]; mech = String[]
            for bd in BETA
                ok = [r for r in erows if r.nu == nu && r.beta == bd && r.eta0 < 1.0]
                push!(umax, isempty(ok) ? 0.0 : maximum(r.u for r in ok))
                bad = [r for r in erows if r.nu == nu && r.beta == bd && r.eta0 >= 1.0]
                isempty(bad) || push!(mech, first(sort(bad; by = r -> r.u)).mech0)
            end
            common = isempty(mech) ? "none (feasible to u = 0.9)" :
                     first(sort(unique(mech); by = x -> -count(==(x), mech)))
            @printf(io, "| %+.2f | %.2f | %.2f | %.2f | %s |\n", nu, minimum(umax), median(umax),
                    maximum(umax), common)
        end
        println(io, "\n## Acceleration headroom: Pi_a at eta = 1 (median over beta), by u and nu\n")
        print(io, "| u \\ nu |"); foreach(nu -> @printf(io, " %+.2f |", nu), NUS); println(io)
        print(io, "|---|"); foreach(_ -> print(io, "---|"), NUS); println(io)
        for u in US
            @printf(io, "| %.2f |", u)
            for nu in NUS
                v = [r.p10 for r in erows if r.u == u && r.nu == nu]
                fin = filter(isfinite, v)
                med = length(fin) < length(v) / 2 ? Inf : median(v)
                print(io, med == 0.0 ? " infeas. |" : isfinite(med) ? @sprintf(" %.3f |", med) : " >3 |")
            end
            println(io)
        end
        println(io, "\n## Binding mechanism at the acceleration edge (count over all lines with a finite edge)\n")
        fe = [r for r in erows if isfinite(r.p10) && r.p10 > 0]
        for mch in ("friction", "voltage", "current")
            sel = [r for r in fe if r.mech1 == mch]
            isempty(sel) && continue
            wh = [count(r -> r.wheel1 == w, sel) for w in 1:4]
            @printf(io, "- %s: %d lines (wheel 1/2/3/4: %d/%d/%d/%d)\n", mch, length(sel), wh...)
        end
        @printf(io, "\nGrid: %d points, %d lines; runtime %.1f s.\n", length(grid), length(lines), time() - t0)
    end
    @printf("S1 done in %.1f s -> %s\n", time() - t0, OUTDIR)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
