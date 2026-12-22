# =============================================================================
# nd_sim/campaign/windows.jl — labelled windows (t0*, W*, label) per family
#
# Phases longer than 2.0 s are tiled into equal windows of <= 2.0 s (physical;
# stored in t*), labelled "<label>.t<i>of<n>". A phase shorter than 0.5 s gets
# a 0.5 s window centred on it. Phase start times come from the reference
# metadata (identical to the generator's physical kinks).
# =============================================================================

using Printf

const SPIN_VT_MAX_MS = 0.05     # a spinning window counts as "spin" if its peak translational reference speed is at most this

"""
    window_class(p, ref, t0star, Wstar) -> "rest" | "spin" | "motion"

Class of a window from its reference, before scoring (port of
nd_sim_claude window_class):
  "rest"   combined reference speed stays below the 0.05 m/s floor;
  "spin"   yaw (as (1+Lambda) psidot*) exceeds the floor while translation
           stays <= SPIN_VT_MAX_MS;
  "motion" everything else, including pure creep at 0.05 m/s.
"""
function window_class(p::NDParams, ref, t0star::Float64, Wstar::Float64)
    vf = 0.05 / p.V_ref
    ts = range(t0star, t0star + Wstar; length=max(200, round(Int, Wstar * p.t_x / 0.01)))
    vt = maximum(hypot(ref.Vx(t), ref.Vy(t)) for t in ts)
    yaw = maximum((1 + p.Lambda) * abs(ref.Om(t)) for t in ts)
    maximum(hypot(ref.Vx(t), ref.Vy(t), (1 + p.Lambda) * ref.Om(t)) for t in ts) < 0.99 * vf &&
        return "rest"
    (vt <= 1.001 * SPIN_VT_MAX_MS / p.V_ref && yaw > 1.001 * vf) && return "spin"
    return "motion"
end

"Tile a phase [a,b] (physical s) into windows; short phases get centred 0.5 s.
Returns (t0_s, W_s, label, mixed); mixed = the window was widened past its
phase and overlaps the neighbouring ramps."
function _tile_phase(a, b, label)
    dur = b - a
    if dur < 0.5
        return [((a + b) / 2 - 0.25, 0.5, label, true)]
    elseif dur <= 2.0 * (1 + 1e-9)
        return [(a, dur, label, false)]
    end
    n = ceil(Int, dur / 2.0 - 1e-9)
    W = dur / n
    return [(a + (i - 1) * W, W, @sprintf("%s.t%dof%d", label, i, n), false) for i in 1:n]
end

"Solve t such that ref.meta[:phi](t) = target (phi monotone increasing)."
function _orbit_time(ref, target)
    lo, hi = 0.0, ref.T_total_star
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        ref.meta[:phi](mid) < target ? (lo = mid) : (hi = mid)
    end
    return 0.5 * (lo + hi)
end

"""
    windows_for(family::Symbol, knobs::Dict, ref, p::NDParams)
    -> Vector{Tuple{Float64,Float64,String,Bool}}  (t0*, W*, label, mixed)
"""
function windows_for(family::Symbol, knobs::Dict, ref, p::NDParams)
    tx = p.t_x
    wins = Tuple{Float64,Float64,String,Bool}[]
    add(a, b, lab) = foreach(w -> push!(wins, (w[1] / tx, w[2] / tx, w[3], w[4])), _tile_phase(a, b, lab))
    if family == :octagon
        meta = ref.meta
        tu, tc, td = meta[:tu], meta[:tc], meta[:td]
        for k in 1:8
            T0 = meta[:T0][k]
            hd = round(Int, rad2deg(meta[:theta][k]) % 360)
            add(T0, T0 + tu, @sprintf("up_%03d", hd))
            add(T0 + tu, T0 + tu + tc, @sprintf("cruise_%03d", hd))
            add(T0 + tu + tc, T0 + tu + tc + td, @sprintf("down_%03d", hd))
        end
    elseif family in (:circle, :crab_ellipse, :tangent_ellipse)
        Tw = ref.meta[:Tw]
        add(0.0, Tw, "warmup")
        ang_warm = ref.meta[:ang_warm]
        phi2 = ang_warm + 2π          # start of lap 2
        for j in 0:3
            ta = _orbit_time(ref, phi2 + j * π / 2) * tx
            tb = _orbit_time(ref, phi2 + (j + 1) * π / 2) * tx
            add(ta, tb, @sprintf("q%d", j + 1))
        end
    elseif family == :coupled_vomega
        meta = ref.meta
        t0b, tu, th, td = meta[:t0], meta[:tu], meta[:th], meta[:td]
        add(t0b, t0b + tu, "up")
        add(t0b + tu, t0b + tu + th, "hold")
        add(t0b + tu + th, t0b + tu + th + td, "down")
        add(ref.T_total_star * tx - 0.5, ref.T_total_star * tx, "rest")
    elseif family == :spin_creep
        meta = ref.meta
        tu, th, td = meta[:tu], meta[:th], meta[:td]
        for k in 1:6
            T0 = meta[:Tsc][k]
            sgn = @sprintf("%+0.2f", meta[:yaws][k])
            add(T0, T0 + tu, "up_$sgn")
            add(T0 + tu, T0 + tu + th, "hold_$sgn")
            add(T0 + tu + th, T0 + tu + th + td, "down_$sgn")
        end
    else
        error("unknown family $family")
    end
    return wins
end
