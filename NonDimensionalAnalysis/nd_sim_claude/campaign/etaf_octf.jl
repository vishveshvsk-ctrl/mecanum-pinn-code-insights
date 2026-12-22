#!/usr/bin/env julia
# Octagon variant of etaf_family.jl: only the ramp time changes (cruise 2.0 s, dwell 0.6 s fixed).
#   etaf_octf.jl octf <u> <wiggle> <target_eta_f> [--dry]
# Original header: eta_f sweep on the campaign families (c0, mu=0.5, case 2), friction-governor margin set to 1.0 in memory.
#   etaf_family.jl <family> <a> <b> <target_eta_f> [--dry]
#     oct  <u> <wiggle>        knob: T_period           (peaks of the octagon)
#     cvo  <delta_deg> <nu>    knob: ramp time tu = td  (hold speed fixed so that steady eta_V,I <= 0.8)
#     spin <v_creep_m_s> 0     knob: ramp time tu = td  (peak yaw rate fixed so that steady eta_V,I <= 0.8)
# The knob is solved so that the peak no-slip (analytic) eta_f along the reference equals the target.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "windows.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
LinearAlgebra.BLAS.set_num_threads(1)
const OUT = joinpath(RESDIR, "etaf_octf" * get(ENV, "ND_SUFFIX", ""))
const TC_S, TDW_S = 2.0, 0.6
const SPIN_PULSES = [1 / 3, -1 / 3, 2 / 3, -2 / 3, 1.0, -1.0]

function peaks(p, al, ref; dt = 0.002)
    m = (0.0, 0.0, 0.0)
    for t in 0.0:dt/p.scales.t_x:ref.T
        e = ND.inverse_util_nd(p, ref.vel(t), ND.accel(ref, t), al)
        m = max.(m, (maximum(e.eta_f), maximum(e.eta_V), maximum(e.eta_I)))
    end
    return m
end

"Largest hold amplitude x with steady max(eta_V, eta_I) <= 0.8."
function hold_amp(p, al, velf)
    lo, hi = 0.0, 1.0
    for _ in 1:60
        x = (lo + hi) / 2
        e = ND.inverse_util_nd(p, velf(x), SVector(0.0, 0.0, 0.0), al)
        max(maximum(e.eta_V), maximum(e.eta_I)) <= 0.8 ? (lo = x) : (hi = x)
    end
    return lo
end

function knobs(fam, a, b, x, p, al)
    tx = p.scales.t_x
    if fam == "octf"
        tau = 2x + TC_S + TDW_S
        return Dict{String,Any}("u" => a, "T_period" => 2tau / tx, "accel_frac" => x / tau, "dwell_frac" => TDW_S / tau,
                                "n_waves" => 2, "wiggle" => b, "theta0" => 0.0)
    elseif fam == "oct"
        return Dict{String,Any}("u" => a, "T_period" => x / tx, "accel_frac" => 0.25, "dwell_frac" => 0.10,
                                "n_waves" => 2, "wiggle" => b, "theta0" => 0.0)
    elseif fam == "cvo"
        d = deg2rad(a)
        V = hold_amp(p, al, V -> SVector(V * cos(d), V * sin(d), b * V))
        t0, th, tr = 1.0 / tx, 3.0 / tx, 1.5 / tx; tu = x / tx
        return Dict{String,Any}("V_peak" => V, "nu" => b, "delta" => d, "t0" => t0, "tu" => tu, "th" => th,
                                "td" => tu, "T_total" => t0 + 2tu + th + tr)
    else
        vc = a / p.scales.V
        Y = hold_amp(p, al, Y -> SVector(vc, 0.0, Y))
        return Dict{String,Any}("Y" => Y, "v_creep" => vc, "delta" => 0.0, "pulses" => SPIN_PULSES, "T_pre" => 1.5 / tx,
                                "Twarp" => 1.5 / tx, "tu" => x / tx, "th" => 2.0 / tx, "td" => x / tx, "tdwell" => 1.0 / tx)
    end
end

"Solve the time knob x (s): eta_f peak decreases as x grows."
function solve(fam, a, b, target, p, al, sym)
    f(x) = peaks(p, al, ND.make_ref(sym, knobs(fam, a, b, x, p, al), p))[1]
    lo, hi = fam == "oct" ? (0.3, 60.0) : (0.005, 20.0)
    (f(lo) < target || f(hi) > target) && error("target $target outside [$(f(hi)), $(f(lo))]")
    for _ in 1:30
        mid = sqrt(lo * hi)
        f(mid) > target ? (lo = mid) : (hi = mid)
    end
    return hi
end

const COLS = [:family, :a, :b, :target, :knob_s, :hold_amp, :ramp_s, :win_label, :t0_s, :W_s, :win_class, :mixed,
    :Pia_cmd, :etaf_prior, :etaV_prior, :etaI_prior, :etaf_meas, :slip, :ev, :ride_v, :ride_i, :ride_s, :gov, :guard,
    :gamma, :gamma_lin, :rho, :fid, :fid_abs, :nrej, :nprobe]

function main()
    fam = ARGS[1]; a = parse(Float64, ARGS[2]); b = parse(Float64, ARGS[3]); target = parse(Float64, ARGS[4])
    base = ND.load_base(); base["controller"]["safety_margin"] = 1.0
    p = plant_for("c0"; base = base); al = ND.alloc_matrices(p); tx = p.scales.t_x
    sym = fam in ("oct", "octf") ? :octagon : fam == "cvo" ? :coupled_vomega : :spin_creep
    x = solve(fam, a, b, target, p, al, sym); k = knobs(fam, a, b, x, p, al)
    ref0 = ND.make_ref(sym, k, p)
    amp = fam in ("oct", "octf") ? a * ND.vnl_star(p) : fam == "cvo" ? k["V_peak"] : k["Y"]
    ramp = fam == "oct" ? 0.25 * x / 2 : x
    pk = peaks(p, al, ref0)
    wins = windows_for(sym, k, ref0, p)
    @printf("%s a=%g b=%g target=%g: knob %.3f s, ramp %.3f s, hold amp %.4g, peaks f %.3f V %.3f I %.3f, T %.1f s, %d windows\n",
            fam, a, b, target, x, ramp, amp, pk..., ref0.T * tx, length(wins))
    "--dry" in ARGS && return
    Tr = 1.5 / tx
    trail = ND.ends_at_rest(ref0) ? Tr : 0.0
    ref = trail > 0 ? ND.with_rest(ref0, 0.0, trail) : ref0
    c = ND.PIDCT_ND(p, ND.load_tuning())
    rec = ND.simulate_nd(p, ref, ref.T; controller = c)
    mkpath(OUT)
    open(joinpath(OUT, "s_$(fam)_$(a)_$(b)_$(target).csv"), "w") do io
        println(io, join(COLS, ","))
        for (t0, W, lab) in wins
            wm = window_metrics(p, rec, ref, t0, W)
            cls = window_class(p, ref, t0, W)
            ts = range(t0, t0 + W; length = 400)
            e = [ND.inverse_util_nd(p, ref.vel(t), ND.accel(ref, t), al) for t in ts]
            rest = cls == "rest"
            g = rest ? ND.gamma_hat_rest_nd(p, rec, c.lam, t0, W) : ND.gamma_hat_nd(p, rec, c.lam, t0, W, wm.V0w_star)
            r = (family = fam, a = a, b = b, target = target, knob_s = x, hold_amp = amp, ramp_s = ramp, win_label = lab,
                 t0_s = t0 * tx, W_s = W * tx, win_class = cls, mixed = Int(widened_dwell(sym, k, p, lab)),
                 Pia_cmd = wm.Pia_cmd, etaf_prior = maximum(maximum(q.eta_f) for q in e),
                 etaV_prior = maximum(maximum(q.eta_V) for q in e), etaI_prior = maximum(maximum(q.eta_I) for q in e),
                 etaf_meas = wm.etaf_peak, slip = wm.slip_peak_over_vstr, ev = wm.ev_nd, ride_v = wm.ride_v,
                 ride_i = wm.ride_i, ride_s = wm.ride_s, gov = wm.gov_active, guard = wm.guard, gamma = g.ghat,
                 gamma_lin = g.glin, rho = g.ghat / g.glin, fid = rest ? NaN : g.fid, fid_abs = rest ? g.fid_abs : NaN,
                 nrej = g.nrej, nprobe = g.nprobe)
            println(io, join((getfield(r, c) for c in COLS), ",")); flush(io)
        end
    end
    println("done")
end
main()
