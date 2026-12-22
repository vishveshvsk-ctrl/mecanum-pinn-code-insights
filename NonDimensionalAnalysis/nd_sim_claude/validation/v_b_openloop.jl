# (b) 10 s open-loop run, legacy-mode flags, mu = 0.5, case 2, as-built COM:
# multisine wheel voltages with a slew-limited ramp, ND vs legacy solve.
ENV["ND_LEGACY_MU"] = "0.5"; ENV["ND_LEGACY_CASE"] = "2"
include(joinpath(@__DIR__, "_legacy_env.jl"))
using OrdinaryDiffEq, DiffEqCallbacks

const FS = [0.13, 0.37, 0.71, 1.3, 2.9]
"Voltage (V) at time t (s): multisine under a ramp that respects the 200 V/s slew limit."
function volt(t)
    env = min(t / 0.5, 1.0)
    return SVector{4}(ntuple(i -> env * sum(1.2 * sin(2π * f * t + 1.7i + 0.9k) for (k, f) in enumerate(FS)), 4))
end

function run_b()
    T = 10.0
    lp = Main.PlatformParams(legacy_base_com(0.016, -0.026); mu_friction = 0.5)
    p = ND.NDParams(ND.load_base(); mu = 0.5, friction_case = 2, LEGACY_FLAGS...)
    tx = p.scales.t_x
    bus = Main.BusMod.ControllerBus()
    pp = Main.PlantMod.PlantODEParams(lp, 0.005, lp.p1_case2, lp.p2_case2, :adamov, Main.LuGreParams(),
                                      Main.PlantMod.MotorParams(), bus)
    u0 = zeros(30); u0[5:8] .= 0.1
    at = fill(1e-7, 30); at[1:3] .= 1e-8; at[5:8] .= 1e-8; at[19:26] .= 1e-10
    cb = PeriodicCallback(i -> (bus.v_cmd = volt(i.t); nothing), 1e-3; initial_affect = true,
                          save_positions = (false, false))
    ts = collect(0.0:0.002:T)
    sl = solve(ODEProblem(Main.PlantMod.plant_rhs!, u0, (0.0, T), pp), FBDF(); reltol = 1e-9, abstol = at,
               callback = cb, dtmax = 1e-3, saveat = ts, maxiters = 10^7)
    L = reduce(hcat, sl.u)
    sc = ND.state_scales(p)
    out = true
    report("## (b) open loop, 10 s (mu = 0.5, case 2, legacy flags)\n")
    report("Relative error = max_t |ND - legacy| / max_t |legacy| per state group.\n")
    for (label, tol) in (("legacy-equivalent abstol", legacy_abstol(p)), ("campaign abstol_nd()", ND.abstol_nd()))
        rec = ND.simulate_nd(p, nothing, T / tx; Vstar_open = t -> volt(t * tx) ./ p.scales.V_max,
                             log_every = 2, abstol = tol)
        n = min(length(rec.t), length(ts))
        @assert maximum(abs.(rec.t[1:n] .* tx .- ts[1:n])) < 1e-8
        N = rec.state[:, 1:n] .* sc
        rel(idx) = maximum(abs.(N[idx, :] .- L[idx, 1:n])) / maximum(abs.(L[idx, 1:n]))
        report("**$label** ($n samples)\n")
        report("| group | rel. error | tolerance |"); report("|---|---|---|")
        for (g, idx, lim) in (("body velocity", 1:3, 1e-6), ("psi", 4:4, NaN), ("wheel speed", 9:12, NaN),
                              ("roller speed", 13:16, NaN), ("position", 17:18, NaN),
                              ("bristles zx,zy", 19:26, 1e-4), ("bristle zs", 27:30, 1e-4))
            e = rel(idx)
            report(@sprintf("| %s | %.2e | %s |", g, e, isnan(lim) ? "-" : @sprintf("%.0e", lim)))
            isnan(lim) || (out &= e <= lim)
        end
        report(@sprintf("\npeak legacy |V| = %.3f m/s\n", maximum(abs.(L[1:2, :]))))
    end
    report("(b) -> **$(out ? "PASS" : "FAIL")**\n")
    return out
end

"Refinement: both solvers vs a legacy reference at reltol 1e-13 (4 s)."
function refine_b()
    T = 4.0
    lp = Main.PlatformParams(legacy_base_com(0.016, -0.026); mu_friction = 0.5)
    p = ND.NDParams(ND.load_base(); mu = 0.5, friction_case = 2, LEGACY_FLAGS...)
    tx = p.scales.t_x; sc = ND.state_scales(p); ts = collect(0.0:0.002:T)
    function leg(rt)
        bus = Main.BusMod.ControllerBus()
        pp = Main.PlantMod.PlantODEParams(lp, 0.005, lp.p1_case2, lp.p2_case2, :adamov, Main.LuGreParams(),
                                          Main.PlantMod.MotorParams(), bus)
        u0 = zeros(30); u0[5:8] .= 0.1
        at = fill(1e-7, 30); at[1:3] .= 1e-8; at[5:8] .= 1e-8; at[19:26] .= 1e-10
        cb = PeriodicCallback(i -> (bus.v_cmd = volt(i.t); nothing), 1e-3; initial_affect = true,
                              save_positions = (false, false))
        sl = solve(ODEProblem(Main.PlantMod.plant_rhs!, u0, (0.0, T), pp), FBDF(); reltol = rt,
                   abstol = at .* (rt / 1e-9), callback = cb, dtmax = 1e-3, saveat = ts, maxiters = 10^8)
        return reduce(hcat, sl.u)
    end
    nd(rt) = ND.simulate_nd(p, nothing, T / tx; Vstar_open = t -> volt(t * tx) ./ p.scales.V_max, log_every = 2,
                            reltol = rt, abstol = legacy_abstol(p) .* (rt / 1e-9)).state .* sc
    ref = leg(1e-13)
    report("\n### Refinement (4 s; abstol scaled with reltol; reference = legacy at reltol 1e-13)\n")
    report("| reltol | group | ND vs legacy | legacy vs ref | ND vs ref |"); report("|---|---|---|---|---|")
    last = 0.0
    for rt in (1e-9, 1e-10, 1e-11, 1e-12)
        L = leg(rt); N = nd(rt); n = min(size(L, 2), size(N, 2))
        e(A, B, i) = maximum(abs.(A[i, 1:n] .- B[i, 1:n])) / maximum(abs.(B[i, 1:n]))
        for (g, i) in (("body velocity", 1:3), ("roller speed", 13:16), ("bristles zx,zy", 19:26), ("bristle zs", 27:30))
            report(@sprintf("| %.0e | %s | %.2e | %.2e | %.2e |", rt, g, e(N, L, i), e(L, ref, i), e(N, ref, i)))
        end
    end
end
run_b(); refine_b(); save_report("v_b")
