#!/usr/bin/env julia
# =============================================================================
# s2_cruise_linearity.jl — S-series stage S2: local linearity at cruise.
#
# At every cruise point (u, nu, beta) inside the S1 envelope (eta_cruise < 0.95),
# solve the exact steady state of the full plant (plant_rhs!, 23 mechanical
# equations, unknowns = task-space voltage + wheel/roller speeds + bristles;
# same solver as nonlinearity_analysis/tierAC_static_jacobian.jl), linearise it,
# and report:
#   Tier C   |G_jj(jw)| (task-space volts -> body velocity) at 0.1/0.3/1/3 Hz,
#            and the cross-coupling max_{i!=j} |G_ij|/|G_jj| per column;
#   gamma_lin  sup_w sigma_max((G_w(jw) - L(jw)) Q(jw)), wrench domain with the
#            motor inverse map folded in (same composite as tierF_gamma_probe.jl);
#            reported raw (archive units, m/s and rad/s mixed) and ND-scaled
#            (yaw as (h+l)*psidot so all three axes are velocities).
# L and Q are rebuilt from this plant set's m_eff, d_eff (PhysicalLimits with
# friction_case) with the archived tuned lambda kept (IMC pole cancellation).
#
# Usage (from NonDimensionalAnalysis/):
#   MECANUM_JULIA_PROJECT=$PWD julia --project=. -t 24 $PWD/s_series/s2_cruise_linearity.jl \
#       [--mu 0.8] [--case 2] [--com 1.0] [--tag name]
# Outputs: results/s_series/s2_<tag>.csv, s2_<tag>_summary.md
# =============================================================================
const NDROOT = abspath(joinpath(@__DIR__, ".."))
const ROOT   = abspath(joinpath(NDROOT, ".."))

include(joinpath(NDROOT, "lib", "tune_controller_v2.jl"))   # lib copy; originals untouched
using StaticArrays, LinearAlgebra, Printf, Statistics, ForwardDiff, JSON, DelimitedFiles

argval(flag, default) = (i = findfirst(==(flag), ARGS)) === nothing ? default : ARGS[i + 1]
const MU    = parse(Float64, argval("--mu", "0.8"))
const FCASE = parse(Int, argval("--case", "2"))
const COMX  = parse(Float64, argval("--com", "1.0"))
# Absolute COM override (m). When given, --com is ignored and the yaw inertia
# about the geometric centre follows the parallel-axis theorem with I_G fixed:
# Is = Is_base - m*(aX0^2 + aY0^2) + m*(aX^2 + aY^2). (--com keeps the archived
# behaviour, Is unchanged, so S1-S3 results stay reproducible.)
const COM_ABS = argval("--aX", "") != ""
const TAG   = argval("--tag", COM_ABS ?
                     @sprintf("mu%.2f_case%d_aX%+.4f_aY%+.4f", MU, FCASE,
                              parse(Float64, argval("--aX", "0")), parse(Float64, argval("--aY", "0"))) :
                     @sprintf("mu%.2f_case%d_com%.1f", MU, FCASE, COMX))
const OUTDIR = joinpath(NDROOT, "results", "s_series")
mkpath(OUTDIR)

# ---- plant set -----------------------------------------------------------------
const BASE = let b = Profiles.load_base(joinpath(ROOT, "trajectory_files_run_0p5_main"))
    c = b["platform"]["com_offset"]
    if COM_ABS
        mm = b["platform"]["mass"]["m"]
        IG = b["platform"]["mass"]["Is"] - mm * (c["aX"]^2 + c["aY"]^2)
        c["aX"] = parse(Float64, argval("--aX", "0"))
        c["aY"] = parse(Float64, argval("--aY", "0"))
        b["platform"]["mass"]["Is"] = IG + mm * (c["aX"]^2 + c["aY"]^2)
    elseif COMX != 1.0
        c["aX"] *= COMX
        c["aY"] *= COMX
    end
    b
end
const PARAMS = Main.PlatformParams(BASE; mu_friction = MU)
const CHI    = Float64(BASE["physics"]["chi"])
const LUGRE  = Main.LuGreParams()
const MOTOR  = Main.PlantMod.MotorParams()
const P1, P2 = FCASE == 1 ? (PARAMS.p1_case1, PARAMS.p2_case1) : (PARAMS.p1_case2, PARAMS.p2_case2)
const LIM    = ControllerV2Mod.PhysicalLimits(PARAMS; mu = MU, friction_case = FCASE, four_wheel = true)
const VNL    = PARAMS.R * MOTOR.V_max / (MOTOR.Kb * MOTOR.G)
const DTADV  = MOTOR.G * MOTOR.eta * MOTOR.Kt / MOTOR.Ra
const B_WHEEL = DTADV / PARAMS.J_wheel
const LEVER  = PARAMS.R / (PARAMS.l + PARAMS.h)
const P_PAT  = SMatrix{4,3,Float64}([0.5 -0.5 -0.5; 0.5 0.5 0.5; 0.5 0.5 -0.5; 0.5 -0.5 0.5])
const W2T    = SMatrix{4,3,Float64}(0.25 .* [1 -1 -LEVER; 1 1 LEVER; 1 1 -LEVER; 1 -1 LEVER])
const ROWS23 = [1, 2, 3, 9, 10, 11, 12, 13, 14, 15, 16,
                19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
const FTIER_C = [0.1, 0.3, 1.0, 3.0]
const FGRID   = exp10.(range(log10(0.05), log10(30.0); length = 40))   # = tierF_gamma_probe

function tuned_lambda()
    paths = [joinpath(ROOT, "hybrid_ctrl_v2", "runs_pid_v3", "seed$s", "pid_v2_ct_clean",
                      "best_config.json") for s in 1:5]
    best = sort([(JSON.parsefile(c)["best_score"], c) for c in filter(isfile, paths)]; by = first)[1][2]
    g = JSON.parsefile(best)["best_gains"]
    return SVector(g["lam_inner_x"], g["lam_inner_y"], g["lam_inner_psi"])
end
const LAM = tuned_lambda()

# ---- exact plant residual ---------------------------------------------------------
function mech_rows(v, omega, gamma, z, theta, Vcmd)
    bus = Main.BusMod.ControllerBus()
    bus.v_cmd = SVector{4,Float64}(Vcmd)
    pp = Main.PlantMod.PlantODEParams(PARAMS, CHI, P1, P2, :adamov, LUGRE, MOTOR, bus)
    T = promote_type(eltype(v), eltype(omega), eltype(gamma), eltype(z), eltype(theta))
    u = zeros(T, 30)
    u[1:3] = v; u[5:8] = theta; u[9:12] = omega; u[13:16] = gamma
    u[19:22] = z[1:4]; u[23:26] = z[5:8]; u[27:30] = z[9:12]
    du = zeros(T, 30)
    Main.PlantMod.plant_rhs!(du, u, pp, zero(T))
    return du[ROWS23]
end

function ss_residual(y, vstar, theta)
    r0 = mech_rows(vstar, y[4:7], y[8:11], y[12:23], theta, zeros(SVector{4,Float64}))
    BV = B_WHEEL .* (P_PAT * y[1:3])
    return vcat(r0[1:3], r0[4:7] .+ BV, r0[8:23])
end

function solve_ss(vstar, theta; y0 = zeros(23), maxit = 60, tol = 1e-9)
    y = copy(y0); F = ss_residual(y, vstar, theta); rn = norm(F, Inf); it = 0
    while rn > tol && it < maxit
        J = ForwardDiff.jacobian(yy -> ss_residual(yy, vstar, theta), y)
        step = J \ F; rho = 1.0; ok = false
        while rho > 1e-4
            yt = y .- rho .* step; Ft = ss_residual(yt, vstar, theta)
            if norm(Ft, Inf) < rn
                y, F = yt, Ft; ok = true; break
            end
            rho /= 2
        end
        ok || break
        rn = norm(F, Inf); it += 1
    end
    return y, rn < 1e-7, rn
end

"Radial continuation from the origin, then exact check with the clamped motor map."
function solve_ss_path(vstar, theta; rhos = (0.1, 0.25, 0.5, 0.75, 1.0))
    y = zeros(23); rn = Inf
    for rho in rhos
        y, conv, rn = solve_ss(rho .* vstar, theta; y0 = y)
        conv || return y, false, rn
    end
    V = P_PAT * y[1:3]
    rx = norm(mech_rows(vstar, y[4:7], y[8:11], y[12:23], theta, V), Inf)
    return y, rx < 1e-6, max(rn, rx)
end

# ---- linearisation ------------------------------------------------------------------
"A (23x23), Bv (23x4 per-wheel volts), at state x = (v, omega, gamma, z), voltage V_op."
function lin_AB(v, omega, gam, z, theta, V_op)
    f = xx -> mech_rows(xx[1:3], xx[4:7], xx[8:11], xx[12:23], theta, V_op)
    A = ForwardDiff.jacobian(f, vcat(v, omega, gam, z))
    Bv = zeros(23, 4)
    for j in 1:4
        Bv[3 + j, j] = B_WHEEL
    end
    return A, Bv
end

const C3 = [Matrix{Float64}(I, 3, 3) zeros(3, 20)]

"Tier C: task-space-volt -> velocity transfer at f."
G_volt(A, Bv, f) = C3 * (((2π * f * im) * I - A) \ (Bv * Matrix(P_PAT)))

"gamma_lin, wrench domain (motor inverse folded in), raw and ND-scaled."
function gamma_lin(A, Bv)
    Km = (MOTOR.Ra / (MOTOR.G * MOTOR.eta * MOTOR.Kt)) * Matrix(W2T)
    Kc = zeros(4, 23)
    for j in 1:4
        Kc[j, 3 + j] = MOTOR.Kb * MOTOR.G
    end
    Aeff = A + Bv * Kc; Beff = Bv * Km
    S = Diagonal([1.0, 1.0, PARAMS.h + PARAMS.l])            # yaw -> (h+l)*psidot
    graw = 0.0; gnd = 0.0; fraw = 0.0; fnd = 0.0
    for f in FGRID
        w = 2π * f
        Gw = C3 * (((im * w) * I - Aeff) \ Beff)
        M = zeros(ComplexF64, 3, 3)
        for k in 1:3
            Lk = 1.0 / (im * w * LIM.m_eff[k] + LIM.d_eff[k])
            Qk = (LIM.m_eff[k] * im * w + LIM.d_eff[k]) / (LAM[k] * (im * w) + 1.0)
            for i in 1:3
                M[i, k] = (Gw[i, k] - (i == k ? Lk : 0.0)) * Qk
            end
        end
        g1 = opnorm(M); g2 = opnorm(S * M / S)
        g1 > graw && (graw = g1; fraw = f)
        g2 > gnd && (gnd = g2; fnd = f)
    end
    return graw, fraw, gnd, fnd
end

# ---- grid -----------------------------------------------------------------------------
const US   = [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75]
const NUS  = [0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0]
const BETA = collect(0:45:315)

function s1_cruise_eta()
    f = joinpath(OUTDIR, "s1_$(TAG)_edges.csv")
    isfile(f) || error("run s1_utilisation.jl for this plant set first")
    d = readdlm(f, ','; header = true)[1]
    Dict((Float64(r[1]), Float64(r[2]), Int(r[3])) => Float64(r[4]) for r in eachrow(d))
end

function main()
    t0 = time()
    eta = s1_cruise_eta()
    pts = [(u, nu, b) for u in US, nu in NUS, b in BETA if get(eta, (u, nu, b), 2.0) < 0.95] |> vec
    @printf("S2 %s: %d cruise points inside the S1 envelope; LAM = %s; m_eff = %s; d_eff = %s\n",
            TAG, length(pts), string(round.(LAM, digits = 3)), string(round.(LIM.m_eff, digits = 3)),
            string(round.(LIM.d_eff, digits = 3)))
    theta = zeros(4)
    res = Vector{Any}(undef, length(pts))
    Threads.@threads for k in eachindex(pts)
        u, nu, bd = pts[k]
        V0 = u * VNL; b = deg2rad(bd)
        vstar = [V0 * cos(b), V0 * sin(b), nu * V0 / PARAMS.h]
        y, ok, rn = solve_ss_path(vstar, theta)
        if !ok
            res[k] = (u = u, nu = nu, beta = bd, ok = false); continue
        end
        Vop = P_PAT * y[1:3]
        A, Bv = lin_AB(vstar, y[4:7], y[8:11], y[12:23], theta, Vop)
        gC = [G_volt(A, Bv, f) for f in FTIER_C]
        diagmag = [abs(G[j, j]) for G in gC, j in 1:3]                       # 4 x 3
        coup = maximum(maximum(abs(G[i, j]) / abs(G[j, j]) for i in 1:3 if i != j) for G in gC, j in 1:3)
        graw, fraw, gnd, fnd = gamma_lin(A, Bv)
        res[k] = (u = u, nu = nu, beta = bd, ok = true, Vmax = maximum(abs.(Vop)),
                  diag = diagmag, coup = coup, graw = graw, fraw = fraw, gnd = gnd, fnd = fnd,
                  slowpole = maximum(real.(eigvals(A))))
    end
    okres = [r for r in res if r.ok]
    open(joinpath(OUTDIR, "s2_$(TAG).csv"), "w") do io
        println(io, "u,nu,beta_deg,converged,V_op_max,G11_1Hz,G22_1Hz,G33_1Hz,coupling_max,",
                "gamma_lin_raw,f_raw,gamma_lin_nd,f_nd,max_real_pole")
        for r in res
            if r.ok
                @printf(io, "%.3f,%.2f,%d,1,%.3f,%.5g,%.5g,%.5g,%.4f,%.4f,%.3f,%.4f,%.3f,%.4g\n",
                        r.u, r.nu, r.beta, r.Vmax, r.diag[3, 1], r.diag[3, 2], r.diag[3, 3], r.coup,
                        r.graw, r.fraw, r.gnd, r.fnd, r.slowpole)
            else
                @printf(io, "%.3f,%.2f,%d,0,,,,,,,,,,\n", r.u, r.nu, r.beta)
            end
        end
    end
    # reference = slowest straight-ahead point (u = 0.05, nu = 0, beta = 0)
    ref = only([r for r in okres if r.u == 0.05 && r.nu == 0.0 && r.beta == 0])
    open(joinpath(OUTDIR, "s2_$(TAG)_summary.md"), "w") do io
        println(io, "# S2 — local linearity at cruise ($TAG)\n")
        @printf(io, "%d of %d points converged. lambda = %s (archived tuned PID-CT), m_eff = %s, d_eff = %s.\n\n",
                length(okres), length(res), string(round.(LAM, digits = 3)),
                string(round.(LIM.m_eff, digits = 3)), string(round.(LIM.d_eff, digits = 3)))
        println(io, "## Tier C gain spread across the cruise envelope (|G_jj|, max/min over points)\n")
        println(io, "| f [Hz] | x | y | psi |\n|---|---|---|---|")
        for (fi, f) in enumerate(FTIER_C)
            sp = [maximum(r.diag[fi, j] for r in okres) / minimum(r.diag[fi, j] for r in okres) for j in 1:3]
            @printf(io, "| %.1f | %.2fx | %.2fx | %.2fx |\n", f, sp...)
        end
        println(io, "\n## By rotation share nu (over u and beta)\n")
        println(io, "| nu | n | coupling max | gamma_lin raw median / max | gamma_lin ND median / max | 1 Hz gain vs ref (x, y, psi) median |")
        println(io, "|---|---|---|---|---|---|")
        for nu in NUS
            s = [r for r in okres if r.nu == nu]
            isempty(s) && continue
            rel = [median(r.diag[3, j] / ref.diag[3, j] for r in s) for j in 1:3]
            @printf(io, "| %+.2f | %d | %.3f | %.3f / %.3f | %.3f / %.3f | %.2f, %.2f, %.2f |\n", nu, length(s),
                    maximum(r.coup for r in s), median(r.graw for r in s), maximum(r.graw for r in s),
                    median(r.gnd for r in s), maximum(r.gnd for r in s), rel...)
        end
        println(io, "\n## By speed u (over nu and beta)\n")
        println(io, "| u | n | coupling max | gamma_lin ND median / max | points with gamma_lin ND > 1 |")
        println(io, "|---|---|---|---|---|")
        for u in US
            s = [r for r in okres if r.u == u]
            isempty(s) && continue
            @printf(io, "| %.2f | %d | %.3f | %.3f / %.3f | %d |\n", u, length(s), maximum(r.coup for r in s),
                    median(r.gnd for r in s), maximum(r.gnd for r in s), count(r -> r.gnd > 1, s))
        end
        println(io, "\n## By direction beta (over u and nu)\n")
        println(io, "| beta | n | coupling max | gamma_lin ND median / max |\n|---|---|---|---|")
        for bd in BETA
            s = [r for r in okres if r.beta == bd]
            isempty(s) && continue
            @printf(io, "| %d | %d | %.3f | %.3f / %.3f |\n", bd, length(s), maximum(r.coup for r in s),
                    median(r.gnd for r in s), maximum(r.gnd for r in s))
        end
        @printf(io, "\nRuntime %.1f s on %d threads.\n", time() - t0, Threads.nthreads())
    end
    @printf("S2 done in %.1f s\n", time() - t0)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
