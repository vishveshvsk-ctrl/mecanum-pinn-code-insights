# Labelled windows (t0*, W*, label). Phases longer than 2 s are tiled into equal windows of
# <= 2 s; phases shorter than 0.5 s get a 0.5 s window centred on them.

const W_MIN_S = 0.5
const W_MAX_S = 2.0

const SPIN_VT_MAX_MS = 0.05       # a spinning window counts as "spin" if its peak translational reference speed is at most this

"""
Class of a window from its reference, before scoring:
  "rest"   combined reference speed stays below the 0.05 m/s floor;
  "spin"   yaw (as (1+Lambda) psidot*) exceeds the floor while translation stays <= SPIN_VT_MAX_MS;
  "motion" everything else, including pure creep at 0.05 m/s.
"""
function window_class(p::ND.NDParams, ref, t0::Float64, W::Float64)
    vf = 0.05 / p.scales.V
    vs = [ref.vel(t) for t in range(t0, t0 + W; length = max(200, round(Int, W * p.scales.t_x / 0.01)))]
    vt = maximum(hypot(v[1], v[2]) for v in vs)
    yaw = maximum((1 + p.Lambda) * abs(v[3]) for v in vs)
    maximum(hypot(v[1], v[2], (1 + p.Lambda) * v[3]) for v in vs) < 0.99 * vf && return "rest"
    vt <= 1.001 * SPIN_VT_MAX_MS / p.scales.V && yaw > 1.001 * vf && return "spin"
    return "motion"
end

"True if a dwell phase is shorter than the minimum window, so its widened window overlaps the neighbouring ramps."
function widened_dwell(family::Symbol, k::AbstractDict, p::ND.NDParams, label::AbstractString)
    startswith(label, "dwell") || return false
    L = family === :octagon ? k["dwell_frac"] * 4k["T_period"] / 8 : k["tdwell"]
    return L * p.scales.t_x < W_MIN_S
end

"Windows covering the phase [a, b] (t*)."
function tile_phase(p::ND.NDParams, a::Float64, b::Float64, label::String, T::Float64)
    tx = p.scales.t_x; L = (b - a) * tx
    L <= 0 && return Tuple{Float64,Float64,String}[]
    if L < W_MIN_S
        W = W_MIN_S / tx; t0 = clamp((a + b) / 2 - W / 2, 0.0, max(0.0, T - W))
        return [(t0, min(W, T), label)]
    elseif L <= W_MAX_S * (1 + 1e-9)
        return [(a, b - a, label)]
    end
    n = ceil(Int, L / W_MAX_S - 1e-9); W = (b - a) / n
    return [(a + (i - 1) * W, W, "$(label).t$(i)of$(n)") for i in 1:n]
end

function windows_for(family::Symbol, k::AbstractDict, ref, p::ND.NDParams)
    out = Tuple{Float64,Float64,String}[]; T = ref.T
    add(a, b, lab) = append!(out, tile_phase(p, a, b, lab, T))
    if family === :octagon
        af = k["accel_frac"]; cf = 1 - k["dwell_frac"] - 2af
        tau = 4k["T_period"] / 8; tu, tc, td = af * tau, cf * tau, af * tau
        leg = tu + tc + td + k["dwell_frac"] * tau
        for i in 1:8
            T0 = (i - 1) * leg; hd = round(Int, mod(rad2deg(k["theta0"]) + (i - 1) * 45, 360))
            add(T0, T0 + tu, @sprintf("up_%d_h%03d", i, hd))
            add(T0 + tu, T0 + tu + tc, @sprintf("cruise_%d_h%03d", i, hd))
            add(T0 + tu + tc, T0 + tu + tc + td, @sprintf("down_%d_h%03d", i, hd))
            add(T0 + tu + tc + td, T0 + leg, @sprintf("dwell_%d_h%03d", i, hd))
        end
    elseif family in (:crab_circle, :crab_ellipse, :tangent_ellipse)
        add(0.0, k["Twarp"], "warmup")
        t = [ND.ellipse_time_at(k, 2π + j * π / 2) for j in 0:4]
        for j in 1:4
            add(t[j], t[j+1], "q$j")
        end
    elseif family === :coupled_vomega
        t0, tu, th, td = k["t0"], k["tu"], k["th"], k["td"]
        add(t0, t0 + tu, "up"); add(t0 + tu, t0 + tu + th, "hold")
        add(t0 + tu + th, t0 + tu + th + td, "down"); add(t0 + tu + th + td, k["T_total"], "rest")
    elseif family === :spin_creep
        per = k["tu"] + k["th"] + k["td"] + k["tdwell"]
        for (i, f) in enumerate(k["pulses"])
            T0 = k["T_pre"] + (i - 1) * per; Y = f * k["Y"] * p.scales.Om
            add(T0, T0 + k["tu"], @sprintf("up_%d_Y%+.3g", i, Y))
            add(T0 + k["tu"], T0 + k["tu"] + k["th"], @sprintf("hold_%d_Y%+.3g", i, Y))
            add(T0 + k["tu"] + k["th"], T0 + k["tu"] + k["th"] + k["td"], @sprintf("down_%d_Y%+.3g", i, Y))
            add(T0 + k["tu"] + k["th"] + k["td"], T0 + per, @sprintf("dwell_%d_Y%+.3g", i, Y))
        end
    end
    return [(t0, min(W, T - t0), lab) for (t0, W, lab) in out if t0 < T]
end
