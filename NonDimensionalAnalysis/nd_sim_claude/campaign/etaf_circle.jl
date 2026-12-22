#!/usr/bin/env julia
# Constant-speed crab circle (fixed heading): zero speed-changing acceleration in steady state, friction loaded by turning.
#   etaf_circle.jl <u> <target_eta_f> [--dry]
# Radius is solved so that the peak no-slip eta_f over the steady circle equals the target. 4 s gentle warm-up,
# then 10 s steady (five 2 s windows). c0, mu=0.5, case 2, governor margin 1.0 in memory.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "windows.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
LinearAlgebra.BLAS.set_num_threads(1)
const OUT = joinpath(RESDIR, "etaf_circle" * get(ENV, "ND_SUFFIX", ""))
const TW_S, TS_S = 4.0, 10.0

function knobs(u, Pn, p)                 # Pn = centripetal body acceleration (ND) of the steady circle
    tx = p.scales.t_x; V = u * ND.vnl_star(p); w = Pn / V; a = p.K * V / w; Tw = TW_S / tx
    return Dict{String,Any}("a" => a, "ratio" => 1.0, "worbit" => w, "Twarp" => Tw, "theta_e" => 0.0, "psi0" => 0.0,
                            "psi_mode" => "fixed", "n_laps" => w * (Tw / 2 + TS_S / tx) / 2π)
end

function peaks(p, al, ref, t0)
    m = (0.0, 0.0, 0.0)
    for t in t0:0.002/p.scales.t_x:ref.T
        e = ND.inverse_util_nd(p, ref.vel(t), ND.accel(ref, t), al)
        m = max.(m, (maximum(e.eta_f), maximum(e.eta_V), maximum(e.eta_I)))
    end
    return m
end

const COLS = [:u, :target, :Pn, :radius_m, :orbit_hz, :V_ms, :win_label, :t0_s, :W_s, :win_class,
    :Pia_cmd, :etaf_prior, :etaV_prior, :etaI_prior, :etaf_meas, :slip, :ev, :ride_v, :ride_i, :ride_s, :gov, :guard,
    :gamma, :gamma_lin, :rho, :fid, :nrej, :nprobe]

function main()
    u = parse(Float64, ARGS[1]); target = parse(Float64, ARGS[2])
    base = ND.load_base(); base["controller"]["safety_margin"] = 1.0
    p = plant_for("c0"; base = base); al = ND.alloc_matrices(p); tx = p.scales.t_x; V = u * ND.vnl_star(p)
    f(Pn) = (r = ND.make_ref(:crab_circle, knobs(u, Pn, p), p); peaks(p, al, r, TW_S / tx)[1])
    lo, hi = 0.02, 1.5
    (f(lo) > target || f(hi) < target) && error("target $target outside [$(f(lo)), $(f(hi))]")
    for _ in 1:25
        mid = (lo + hi) / 2
        f(mid) < target ? (lo = mid) : (hi = mid)
    end
    Pn = lo; k = knobs(u, Pn, p); ref = ND.make_ref(:crab_circle, k, p)
    R = k["a"] * p.scales.h; hz = k["worbit"] / tx / 2π; pk = peaks(p, al, ref, TW_S / tx); pkw = peaks(p, al, ref, 0.0)
    @printf("circle u=%g target=%g: Pn %.3f, R %.3f m, %.2f Hz, V %.2f m/s, steady peaks f %.3f V %.3f I %.3f, with warm-up f %.3f V %.3f\n",
            u, target, Pn, R, hz, V * p.scales.V, pk..., pkw[1], pkw[2])
    "--dry" in ARGS && return
    wins = tile_phase(p, 0.0, TW_S / tx, "warmup", ref.T)
    append!(wins, tile_phase(p, TW_S / tx, ref.T, "steady", ref.T))
    c = ND.PIDCT_ND(p, ND.load_tuning())
    rec = ND.simulate_nd(p, ref, ref.T; controller = c)
    mkpath(OUT)
    open(joinpath(OUT, "s_$(u)_$(target).csv"), "w") do io
        println(io, join(COLS, ","))
        for (t0, W, lab) in wins
            W = min(W, ref.T - t0)
            wm = window_metrics(p, rec, ref, t0, W)
            e = [ND.inverse_util_nd(p, ref.vel(t), ND.accel(ref, t), al) for t in range(t0, t0 + W; length = 400)]
            g = ND.gamma_hat_nd(p, rec, c.lam, t0, W, wm.V0w_star)
            r = (u = u, target = target, Pn = Pn, radius_m = R, orbit_hz = hz, V_ms = V * p.scales.V, win_label = lab,
                 t0_s = t0 * tx, W_s = W * tx, win_class = window_class(p, ref, t0, W), Pia_cmd = wm.Pia_cmd,
                 etaf_prior = maximum(maximum(q.eta_f) for q in e), etaV_prior = maximum(maximum(q.eta_V) for q in e),
                 etaI_prior = maximum(maximum(q.eta_I) for q in e), etaf_meas = wm.etaf_peak,
                 slip = wm.slip_peak_over_vstr, ev = wm.ev_nd, ride_v = wm.ride_v, ride_i = wm.ride_i, ride_s = wm.ride_s,
                 gov = wm.gov_active, guard = wm.guard, gamma = g.ghat, gamma_lin = g.glin, rho = g.ghat / g.glin,
                 fid = g.fid, nrej = g.nrej, nprobe = g.nprobe)
            println(io, join((getfield(r, c) for c in COLS), ",")); flush(io)
        end
    end
    println("done")
end
main()
