#!/usr/bin/env julia
# Friction-utilisation sweep on c0 (mu=0.5, case 2), gamma-hat / gamma_lin / rho.
#   etaf_sweep.jl <target_eta_f> <beta_deg> <theta_wheels_rad> <safety_margin>
# Reference: speed u(t) = 0.3 + 0.2 sin(w t) (units of v_nl) along a fixed body heading, nu = 0, so the platform
# never stops. w is chosen so the PEAK no-slip (analytic) eta_f over a cycle equals the target.
# safety_margin replaces base.toml's 0.9 in memory (friction governor of the position correction).
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "windows.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
LinearAlgebra.BLAS.set_num_threads(1)
const UM, UA = 0.3, 0.2
const T_RAMP_S, T_ENV_S, T_END_S = 3.0, 2.0, 16.0
const STARTS_S = (8.0, 11.0, 14.0)
const W_S = 2.0
const OUT = joinpath(RESDIR, "etaf_sweep" * get(ENV, "ND_SUFFIX", ""))

function peak_eta(p, al, beta, w)
    v = ND.vnl_star(p); c, s = cos(beta), sin(beta); best = (0.0, 0.0, 0.0)
    for ph in range(0, 2π; length = 721)
        V = (UM + UA * sin(ph)) * v; a = UA * v * w * cos(ph)
        e = ND.inverse_util_nd(p, SVector(V * c, V * s, 0.0), SVector(a * c, a * s, 0.0), al)
        best = max.(best, (maximum(e.eta_f), maximum(e.eta_V), maximum(e.eta_I)))
    end
    return best
end

function frequency_for(p, al, beta, target)
    lo, hi = 0.0, 200.0
    peak_eta(p, al, beta, lo)[1] > target && error("target below the cruise utilisation")
    for _ in 1:60
        mid = (lo + hi) / 2
        peak_eta(p, al, beta, mid)[1] < target ? (lo = mid) : (hi = mid)
    end
    return hi
end

function main()
    target = parse(Float64, ARGS[1]); bd = parse(Int, ARGS[2]); th = parse(Float64, ARGS[3]); sm = parse(Float64, ARGS[4])
    base = ND.load_base(); base["controller"]["safety_margin"] = sm
    p = plant_for("c0"; base = base); al = ND.alloc_matrices(p); tx = p.scales.t_x
    beta = deg2rad(bd); w = frequency_for(p, al, beta, target); pk = peak_eta(p, al, beta, w)
    v = ND.vnl_star(p); Tr = T_RAMP_S / tx; Te = T_ENV_S / tx
    fv = t -> begin
        u = v * (UM * ND._S(ND._sat(t / Tr)) + UA * ND._S(ND._sat((t - Tr) / Te)) * sin(w * (t - Tr)))
        SVector(u * cos(beta), u * sin(beta))
    end
    ref = ND.ref_from_body(fv, t -> zero(t), [Tr, Tr + Te], T_END_S / tx, p)
    x0 = zeros(30); x0[5:8] .= th
    c = ND.PIDCT_ND(p, ND.load_tuning())
    rec = ND.simulate_nd(p, ref, ref.T; controller = c, x0 = x0)
    mkpath(OUT)
    open(joinpath(OUT, "s_$(target)_$(bd)_$(th)_$(sm).csv"), "w") do io
        first = true
        for (i, t0s) in enumerate(STARTS_S)
            t0 = t0s / tx; W = W_S / tx
            wm = window_metrics(p, rec, ref, t0, W)
            g = ND.gamma_hat_nd(p, rec, c.lam, t0, W, wm.V0w_star)
            r = (target = target, beta = bd, theta = th, safety = sm, win = i, freq_hz = w / (2π * tx),
                 Pia = UA * v * w, etaf_prior = pk[1], etaV_prior = pk[2], etaI_prior = pk[3],
                 etaf_meas = wm.etaf_peak, slip = wm.slip_peak_over_vstr, ev = wm.ev_nd, ride_v = wm.ride_v,
                 ride_i = wm.ride_i, ride_s = wm.ride_s, gov = wm.gov_active, guard = wm.guard,
                 gamma = g.ghat, gamma_lin = g.glin, rho = g.ghat / g.glin, fid = g.fid, nrej = g.nrej, nprobe = g.nprobe)
            first && (println(io, join(keys(r), ",")); first = false)
            println(io, join(values(r), ",")); flush(io)
            println(r)
        end
    end
    println("done")
end
main()
