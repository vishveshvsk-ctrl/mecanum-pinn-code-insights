# =============================================================================
# nd_sim/src/refs.jl — NDRef and the five M-series motion families
#
# Family math ported from profiles.jl (build_octagon, build_ellipse fixed/
# tangent, build_coupled_vomega ramp/ramp, build_spin_creep) — port only,
# never include. Speeds arrive as u = V/v_nl and are converted to V* inside
# the generators; all times/rates are converted to t* with the plant's t_x.
# References are rotation-consistent (Om* = d psi/dt*) with analytic
# accelerations (ForwardDiff on the closures, never finite differences).
# Velocity-shaped families are lifted to a full pose reference by the ND port
# of profiles.jl `velref_to_posref` (trapezoid + Hermite on a 1 ms grid,
# matching the legacy adapter used by S3).
# =============================================================================

using ForwardDiff

# ---- quintic helpers, profiles.jl:60-77 (physical time) ----
_S(x)   = 10x^3 - 15x^4 + 6x^5
_SI(x)  = 2.5x^4 - 3x^5 + x^6
_sat(x) = min(max(x, 0.0), 1.0)
_pulse(t, t0, tu, th, td) = _S(_sat((t - t0) / tu)) - _S(_sat((t - t0 - tu - th) / td))
_ramp(t, t0, tw) = _S(_sat((t - t0) / tw))
_g(x) = _SI(_sat(x)) + max(x - 1.0, 0.0)
function _yaw_disp(t, t0, tu, th, td, yawr)
    a = _sat((t - t0) / tu)
    c = _sat((t - t0 - tu) / th)
    d = _sat((t - t0 - tu - th) / td)
    return yawr * (tu * _SI(a) + th * c + td * (d - _SI(d)))
end

# Piecewise-cubic Hermite on a uniform grid, profiles.jl:188-201.
function _hermite_interp(ts, y, dy, h)
    n = length(ts); t0, tN = ts[1], ts[end]
    return function (t)
        tc = clamp(t, t0, tN)
        i = clamp(1 + floor(Int, (tc - t0) / h), 1, n - 1)
        s = (tc - ts[i]) / h; s2 = s * s; s3 = s2 * s
        h00 = 2s3 - 3s2 + 1; h10 = s3 - 2s2 + s; h01 = -2s3 + 3s2; h11 = s3 - s2
        return h00 * y[i] + h10 * h * dy[i] + h01 * y[i+1] + h11 * h * dy[i+1]
    end
end

"""
    NDRef

ND reference: callables of t* (Float64 -> Float64):
  xw, yw   world position (units of h)        psi   heading [rad]
  Vx, Vy   body-frame velocity at the reference heading (ND)
  Om       yaw rate (ND)                      dVx, dVy, al  analytic t*-derivatives
Plus T_total_star, tstops_star (phase boundaries), V0_star (peak speed, ND),
family and meta (knobs). The controller rotates (Vx,Vy,dVx,dVy) from the
reference heading to the current heading, matching legacy
`global_to_local_frame`.
"""
struct NDRef
    xw::Function; yw::Function; psi::Function
    Vx::Function; Vy::Function; Om::Function
    dVx::Function; dVy::Function; al::Function
    T_total_star::Float64
    tstops_star::Vector{Float64}
    V0_star::Float64
    family::Symbol
    meta::Dict{Symbol,Any}
end

# ND wrappers around physical closures.
_ndwrap(f, p, scale) = t -> f(t * p.t_x) / scale

"""
    lift_velref_nd(fVx, fVy, fpsi, tstops, Ttot, p) -> (xw*, yw*, T_total*, tstops*)

ND port of profiles.jl `velref_to_posref`: rotate the body velocity reference
to the world frame through the reference heading and integrate to (xw*, yw*)
on a 1 ms physical grid, interpolated with a cubic Hermite whose node
derivatives are the exact ND world velocities. Starts at the origin.
"""
function lift_velref_nd(fVx, fVy, fpsi, tstops, Ttot, p)
    dt_star = 1e-3 / p.t_x
    Tstar = Ttot / p.t_x
    n = max(2, ceil(Int, Tstar / dt_star) + 1)
    ts = collect(range(0.0, Tstar; length=n))
    h = ts[2] - ts[1]
    rot(t) = (c = cos(fpsi(t * p.t_x)); s = sin(fpsi(t * p.t_x));
              vx = fVx(t * p.t_x); vy = fVy(t * p.t_x);
              (vx * c - vy * s, vx * s + vy * c))
    Vxo = Vector{Float64}(undef, n); Vyo = similar(Vxo)
    @inbounds for i in 1:n
        vx, vy = rot(ts[i])
        Vxo[i] = vx * p.t_x          # node derivative dx/dt* [m per t*]
        Vyo[i] = vy * p.t_x
    end
    xo = Vector{Float64}(undef, n); xo[1] = 0.0
    yo = Vector{Float64}(undef, n); yo[1] = 0.0
    @inbounds for i in 2:n
        xo[i] = xo[i-1] + 0.5 * h * (Vxo[i-1] + Vxo[i])
        yo[i] = yo[i-1] + 0.5 * h * (Vyo[i-1] + Vyo[i])
    end
    fxw = _hermite_interp(ts, xo, Vxo, h)
    fyw = _hermite_interp(ts, yo, Vyo, h)
    return (t -> fxw(t) / p.L_ref, t -> fyw(t) / p.L_ref, Tstar, tstops ./ p.t_x)
end

"Peak reference speed (ND) over the trajectory, given physical closures."
function _peak_speed(fVx, fVy, Ttot, p)
    best = 0.0
    for t in range(0.0, Ttot; length=max(2, floor(Int, Ttot * 10) + 1))
        best = max(best, hypot(fVx(t), fVy(t)))
    end
    return best / p.V_ref
end

# =============================================================================
# Family builders (physical closures, ported math) -> NDRef
# =============================================================================

function _velref_to_ndref(fVx, fVy, fpsi, tstops, Ttot, p; family, meta, V0_star=nothing)
    xw, yw, Tstar, tstops_star = lift_velref_nd(fVx, fVy, fpsi, tstops, Ttot, p)
    ps = _ndwrap(fpsi, p, 1.0)
    vx = _ndwrap(fVx, p, p.V_ref); vy = _ndwrap(fVy, p, p.V_ref)
    # yaw rate ND = psi_dot_phys/Om_ref = (d psi/d t*)/(t_x Om_ref); all
    # derivative refs taken on the ND closures so the set is self-consistent.
    om = t -> ForwardDiff.derivative(ps, t) / (p.t_x * p.Om_ref)
    ref = NDRef(xw, yw, ps, vx, vy, om,
                t -> ForwardDiff.derivative(vx, t),
                t -> ForwardDiff.derivative(vy, t),
                t -> ForwardDiff.derivative(om, t),
                Tstar, tstops_star,
                V0_star === nothing ? _peak_speed(fVx, fVy, Ttot, p) : V0_star,
                family, meta)
    return ref
end

"Octagon: 8 legs, fixed heading, per-leg start-cruise-stop + lateral wiggle."
function _octagon_ref(knobs, p)
    u = knobs[:u]; vcru = u * p.v_nl
    th0 = 0.0; af = 0.25; df = 0.10; cf = 0.90 - 2 * af
    @assert cf > 0
    lA = 0.3 * vcru; Nw = 2
    Tp = knobs[:T_period]
    n = 8
    Ttot = 4.0 * Tp
    tau = Ttot / n
    tu, tc, td = af * tau, cf * tau, af * tau
    leg = tu + tc + td + df * tau
    th = [th0 + (k - 1) * 2π / n for k in 1:n]
    T0 = [(k - 1) * leg for k in 1:n]
    fwd(t, k) = vcru * _pulse(t, T0[k], tu, tc, td)
    lat(t, k) = (c = _sat((t - T0[k] - tu) / tc);
                 lA * sin(pi * c)^3 * sin(2π * Nw * c))
    fVx(t) = sum(fwd(t, k) * cos(th[k]) - lat(t, k) * sin(th[k]) for k in 1:n)
    fVy(t) = sum(fwd(t, k) * sin(th[k]) + lat(t, k) * cos(th[k]) for k in 1:n)
    fpsi(t) = th0 + zero(t)
    kinks = reduce(vcat, [[T0[k], T0[k] + tu, T0[k] + tu + tc, T0[k] + tu + tc + td]
                          for k in 1:n])
    meta = Dict{Symbol,Any}(:knobs => knobs, :tu => tu, :tc => tc, :td => td,
                            :leg => leg, :T0 => T0, :theta => th, :vcru => vcru)
    return _velref_to_ndref(fVx, fVy, fpsi, kinks, Ttot, p; family=:octagon, meta=meta)
end

"Ellipse (crab/tangent): world-position orbit, body velocity by rotation."
function _ellipse_ref(knobs, p; a, ratio, n_laps, Tw, the, mode, psi0)
    worb = knobs[:phi_dot]
    b = ratio * a
    wa = abs(worb); wa > 0 || error("ellipse: phi_dot must be nonzero")
    phi(t) = worb * Tw * _g(t / Tw)
    ang_warm = wa * Tw * 0.5
    Ttot = Tw + (2π * n_laps - ang_warm) / wa
    cth, sth = cos(the), sin(the)
    fxo(t) = (pp = phi(t); cth * (a * cos(pp) - a) - sth * (b * sin(pp)))
    fyo(t) = (pp = phi(t); sth * (a * cos(pp) - a) + cth * (b * sin(pp)))
    fpsi = if mode == :tangent
        k = (b - a) / (b + a)
        flip = worb < 0 ? π : 0.0
        t -> (u = phi(t) + π / 2; the + flip + u + atan(k * sin(2u) / (1 - k * cos(2u))))
    else
        t -> psi0 + zero(t)
    end
    tx = p.t_x
    xw = t -> fxo(t * tx) / p.L_ref
    yw = t -> fyo(t * tx) / p.L_ref
    vw_scale = p.L_ref / tx / p.V_ref        # (h/t_x)/V_ref = 1/Gamma
    function Vx(t)
        d = ForwardDiff.derivative(xw, t)
        e = ForwardDiff.derivative(yw, t)
        ps = fpsi(t * tx)
        return vw_scale * (d * cos(ps) + e * sin(ps))
    end
    function Vy(t)
        d = ForwardDiff.derivative(xw, t)
        e = ForwardDiff.derivative(yw, t)
        ps = fpsi(t * tx)
        return vw_scale * (-d * sin(ps) + e * cos(ps))
    end
    Om(t) = ForwardDiff.derivative(s -> fpsi(s * tx), t) / (tx * p.Om_ref)
    dVx(t) = ForwardDiff.derivative(Vx, t)
    dVy(t) = ForwardDiff.derivative(Vy, t)
    al(t) = ForwardDiff.derivative(Om, t)
    meta = Dict{Symbol,Any}(:knobs => knobs, :phi => t -> phi(t * tx), :Tw => Tw,
                            :a => a, :ratio => ratio, :ang_warm => ang_warm)
    # peak orbit speed (physical) on a 20 Hz grid -> V0*
    vp = 0.0
    for t in range(0.0, Ttot; length=max(2, floor(Int, Ttot * 20) + 1))
        vp = max(vp, hypot(ForwardDiff.derivative(fxo, t), ForwardDiff.derivative(fyo, t)))
    end
    return NDRef(xw, yw, t -> fpsi(t * tx), Vx, Vy, Om, dVx, dVy, al,
                 Ttot / tx, [Tw / tx], vp / p.V_ref, :ellipse, meta)
end

"coupled_vomega ramp/ramp bump (V and Omega single bumps, heading = integral)."
function _coupled_ref(knobs, p)
    d = knobs[:delta_deg] * π / 180
    Vp = knobs[:V_peak]
    Op = knobs[:nu] * Vp / p.h
    t0, tu, th, td = 1.0, 2.0, 3.0, 2.0
    Ttot = 9.5
    bump(t) = _pulse(t, t0, tu, th, td)
    Vmag(t) = Vp * bump(t)
    fVx(t) = Vmag(t) * cos(d)
    fVy(t) = Vmag(t) * sin(d)
    fpsi(t) = _yaw_disp(t, t0, tu, th, td, Op) + zero(t)
    kinks = [t0, t0 + tu, t0 + tu + th, t0 + tu + th + td]
    meta = Dict{Symbol,Any}(:knobs => knobs, :t0 => t0, :tu => tu, :th => th, :td => td)
    return _velref_to_ndref(fVx, fVy, fpsi, kinks, Ttot, p; family=:coupled_vomega, meta=meta)
end

"spin_creep: creep translation + scheduled high yaw-rate pulses."
function _spin_creep_ref(knobs, p)
    vc = knobs[:v_creep]
    Y = knobs[:Y]
    yaws = Y .* [1 / 3, -1 / 3, 2 / 3, -2 / 3, 1.0, -1.0]
    Tw = 1.5; Tpre = 1.5; tu, th, td, tdw = 1.0, 2.0, 1.0, 1.0
    np = length(yaws)
    Tsc = [Tpre + (k - 1) * (tu + th + td + tdw) for k in 1:np]
    Ttot = Tsc[end] + (tu + th + td + tdw)
    env(t) = _ramp(t, 0.0, Tw)
    fVx(t) = vc * env(t)
    fVy(t) = 0.0 * vc * env(t) + zero(t)
    fpsi(t) = sum(_yaw_disp(t, Tsc[k], tu, th, td, yaws[k]) for k in 1:np) + zero(t)
    kinks = vcat(Tw, reduce(vcat, [[Tsc[k], Tsc[k] + tu, Tsc[k] + tu + th,
                                    Tsc[k] + tu + th + td] for k in 1:np]))
    meta = Dict{Symbol,Any}(:knobs => knobs, :Tsc => Tsc, :tu => tu, :th => th,
                            :td => td, :yaws => yaws)
    return _velref_to_ndref(fVx, fVy, fpsi, kinks, Ttot, p; family=:spin_creep, meta=meta)
end

"""
    make_ref(family::Symbol, knobs::Dict, p::NDParams) -> NDRef

`knobs` are physical (m/s, s, rad/s, deg); conversion to t*/V* happens here.
Families: :octagon (u, T_period), :circle / :crab_ellipse / :tangent_ellipse
(phi_dot [rad/s, signed for tangent], Delta_deg for crab), :coupled_vomega
(V_peak, delta_deg, nu), :spin_creep (Y, v_creep).
"""
function make_ref(family::Symbol, knobs::Dict, p::NDParams)
    if family == :octagon
        return _octagon_ref(knobs, p)
    elseif family == :circle
        return _ellipse_ref(knobs, p; a=0.20, ratio=1.0, n_laps=2, Tw=3.0,
                            the=0.0, mode=:fixed, psi0=0.0)
    elseif family == :crab_ellipse
        return _ellipse_ref(knobs, p; a=0.40, ratio=0.5, n_laps=2, Tw=3.0,
                            the=knobs[:Delta_deg] * π / 180, mode=:fixed, psi0=0.0)
    elseif family == :tangent_ellipse
        return _ellipse_ref(knobs, p; a=0.50, ratio=0.5, n_laps=2, Tw=3.0,
                            the=0.0, mode=:tangent, psi0=0.0)
    elseif family == :coupled_vomega
        return _coupled_ref(knobs, p)
    elseif family == :spin_creep
        return _spin_creep_ref(knobs, p)
    else
        error("unknown family $family")
    end
end


# =============================================================================
# Rest padding (rest-window gamma protocol, nd_sim_claude/REST_GAMMA_SPEC.md)
# =============================================================================

"""
    with_rest(ref::NDRef, Tlead, Ttrail) -> NDRef

Prepend `Tlead` and append `Ttrail` (both t*) of standstill to a reference. The
motion is time-shifted by Tlead; position and heading are held at the start and
end values. Needs vel(0) = 0, and vel(T) = 0 whenever Ttrail > 0 (checked by
the caller via `ends_at_rest`).
"""
function with_rest(r::NDRef, Tlead::Float64, Ttrail::Float64)
    T0 = r.T_total_star
    hold(f) = t -> begin
        s = t - Tlead
        (s <= 0 || s >= T0) ? 0.0 : f(s)
    end
    xw = t -> r.xw(clamp(t - Tlead, 0.0, T0))
    yw = t -> r.yw(clamp(t - Tlead, 0.0, T0))
    psi = t -> r.psi(clamp(t - Tlead, 0.0, T0))
    ts = sort(unique(vcat(Tlead, r.tstops_star .+ Tlead, Tlead + T0)))
    return NDRef(xw, yw, psi, hold(r.Vx), hold(r.Vy), hold(r.Om),
                 hold(r.dVx), hold(r.dVy), hold(r.al),
                 Tlead + T0 + Ttrail, ts, r.V0_star, r.family, r.meta)
end

"True if the reference translation and yaw rate at 0 and at T are below `tol` (ND)."
ends_at_rest(r::NDRef; tol::Float64=1e-6) =
    hypot(r.Vx(0.0), r.Vy(0.0)) < tol && abs(r.Om(0.0)) < tol &&
    hypot(r.Vx(r.T_total_star), r.Vy(r.T_total_star)) < tol &&
    abs(r.Om(r.T_total_star)) < tol
