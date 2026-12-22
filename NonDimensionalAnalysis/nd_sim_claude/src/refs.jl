# ND references. Time t*, velocities V* (yaw psidot*), position in units of h.
# Rotation-consistent: dpsi/dt* = K psidot*, d(pos)/dt* = K R(psi) (Vx*, Vy*).

struct NDRef{FV,FP,FX}
    vel::FV            # t* -> SVector(Vx*, Vy*, psidot*)  body frame
    psi::FP            # t* -> heading (rad)
    pos::FX            # t* -> SVector(x*, y*)  world
    tstops::Vector{Float64}
    T::Float64
end

"d/dt* of the body velocity components (ForwardDiff)."
accel(r::NDRef, t::Float64) = ForwardDiff.derivative(r.vel, t)

"Controller sample: pose, body velocity/acceleration, world velocity/acceleration."
function sample(r::NDRef, p::NDParams, t::Float64)
    v = r.vel(t); a = accel(r, t); psi = r.psi(t); xy = r.pos(t)
    s, c = sincos(psi)
    vxw = v[1] * c - v[2] * s; vyw = v[1] * s + v[2] * c
    axw = a[1] * c - a[2] * s - p.K * v[3] * vyw          # legacy: profiles.jl velref_to_posref fAxo
    ayw = a[1] * s + a[2] * c + p.K * v[3] * vxw
    return (x = xy[1], y = xy[2], psi = psi, v = v, a = a,
            vxw = vxw, vyw = vyw, wz = v[3], axw = axw, ayw = ayw, al = a[3])
end

# ---- smooth building blocks ------------------------------------------------------------
_S(x)   = 10x^3 - 15x^4 + 6x^5
_SI(x)  = 2.5x^4 - 3x^5 + x^6
_sat(x) = min(max(x, 0.0), 1.0)
_pulse(t, t0, tu, th, td) = _S(_sat((t - t0) / tu)) - _S(_sat((t - t0 - tu - th) / td))
_g(x)   = _SI(_sat(x)) + max(x - 1.0, 0.0)
function _pulse_int(t, t0, tu, th, td)                      # int_0^t _pulse
    a = _sat((t - t0) / tu); c = _sat((t - t0 - tu) / th); d = _sat((t - t0 - tu - th) / td)
    return tu * _SI(a) + th * c + td * (d - _SI(d))
end

# Cubic Hermite on a uniform grid with exact node slopes (legacy: profiles.jl _hermite_interp).
struct Hermite
    y::Vector{Float64}; dy::Vector{Float64}; t0::Float64; h::Float64; tN::Float64
end
@inline function (H::Hermite)(t::Float64)
    n = length(H.y)
    tc = clamp(t, H.t0, H.tN)
    i = clamp(1 + floor(Int, (tc - H.t0) / H.h), 1, n - 1)
    s = (tc - (H.t0 + (i - 1) * H.h)) / H.h
    s2 = s * s; s3 = s2 * s
    return (2s3 - 3s2 + 1) * H.y[i] + (s3 - 2s2 + s) * H.h * H.dy[i] +
           (-2s3 + 3s2) * H.y[i+1] + (s3 - s2) * H.h * H.dy[i+1]
end

"""
    ref_from_body(fv, fpsi, tstops, T, p)

fv(t*) = SVector(Vx*, Vy*) body; fpsi(t*) heading. psidot* = fpsi'/K; position is the
trapezoidal integral on a grid <= one mixer period, Hermite-interpolated.
"""
function ref_from_body(fv::F, fpsi::G, tstops, T, p::NDParams) where {F,G}
    K = p.K
    vel = function (t)
        v = fv(t)
        return SVector(v[1], v[2], ForwardDiff.derivative(fpsi, t) / K)
    end
    n = max(2, ceil(Int, T / p.dt_mix - 1e-9) + 1)
    ts = range(0.0, T; length = n); h = step(ts)
    dx = Vector{Float64}(undef, n); dy = similar(dx)
    for i in 1:n
        v = fv(ts[i]); s, c = sincos(fpsi(ts[i]))
        dx[i] = K * (v[1] * c - v[2] * s); dy[i] = K * (v[1] * s + v[2] * c)
    end
    x = zeros(n); y = zeros(n)
    for i in 2:n
        x[i] = x[i-1] + 0.5h * (dx[i-1] + dx[i]); y[i] = y[i-1] + 0.5h * (dy[i-1] + dy[i])
    end
    Hx = Hermite(x, dx, 0.0, h, T); Hy = Hermite(y, dy, 0.0, h, T)
    pos = t -> SVector(Hx(t), Hy(t))
    return NDRef(vel, fpsi, pos, sort(collect(Float64, tstops)), Float64(T))
end

"""
    ref_from_world(fpos, fpsi, tstops, T, p)

fpos(t*) = SVector(x*, y*) world (analytic); body velocity = R(-psi) fpos' / K.
"""
function ref_from_world(fpos::F, fpsi::G, tstops, T, p::NDParams) where {F,G}
    K = p.K
    vel = function (t)
        d = ForwardDiff.derivative(fpos, t); psi = fpsi(t); s, c = sin(psi), cos(psi)
        return SVector((d[1] * c + d[2] * s) / K, (-d[1] * s + d[2] * c) / K,
                       ForwardDiff.derivative(fpsi, t) / K)
    end
    return NDRef(vel, fpsi, fpos, sort(collect(Float64, tstops)), Float64(T))
end

# ---- families (math ported from profiles.jl) ---------------------------------------------
"knobs: u (speed/v_nl), T_period (t*), accel_frac, dwell_frac, n_waves, wiggle (fraction of cruise), theta0 (rad)."
function octagon_ref(k::AbstractDict, p::NDParams)
    n = 8
    v = k["u"] * vnl_star(p); th0 = k["theta0"]; af = k["accel_frac"]
    cf = 1 - k["dwell_frac"] - 2af
    lA = k["wiggle"] * v; Nw = k["n_waves"]; Ttot = 4.0 * k["T_period"]
    tau = Ttot / n; tu, tc, td = af * tau, cf * tau, af * tau
    leg = tu + tc + td + k["dwell_frac"] * tau
    th = ntuple(i -> th0 + (i - 1) * 2π / n, 8)
    T0 = ntuple(i -> (i - 1) * leg, 8)
    fv = function (t)
        vx = zero(t); vy = zero(t)
        for i in 1:8
            fwd = v * _pulse(t, T0[i], tu, tc, td)
            c = _sat((t - T0[i] - tu) / tc)
            lat = lA * sin(π * c)^3 * sin(2π * Nw * c)
            vx += fwd * cos(th[i]) - lat * sin(th[i])
            vy += fwd * sin(th[i]) + lat * cos(th[i])
        end
        return SVector(vx, vy)
    end
    kinks = Float64[]
    for i in 1:8
        append!(kinks, (T0[i], T0[i] + tu, T0[i] + tu + tc, T0[i] + tu + tc + td))
    end
    return ref_from_body(fv, t -> zero(t), kinks, Ttot, p)
end

"Orbit angle of the ellipse families."
ellipse_phi(k, t) = k["worbit"] * k["Twarp"] * _g(t / k["Twarp"])

"Time at which the orbit angle magnitude reaches `ang`."
function ellipse_time_at(k::AbstractDict, ang::Float64)
    w = abs(k["worbit"]); Tw = k["Twarp"]; warm = w * Tw / 2
    ang >= warm && return Tw + (ang - warm) / w
    lo, hi = 0.0, Tw
    for _ in 1:100
        mid = (lo + hi) / 2
        abs(ellipse_phi(k, mid)) < ang ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

"knobs: a (units of h), ratio, worbit (rad per t*, signed), n_laps, Twarp (t*), theta_e, psi_mode (\"tangent\"|\"fixed\"), psi0."
function ellipse_ref(k::AbstractDict, p::NDParams)
    a = k["a"]; b = k["ratio"] * a; w = k["worbit"]; Tw = k["Twarp"]; the = k["theta_e"]
    Ttot = ellipse_time_at(k, 2π * k["n_laps"])
    cth, sth = cos(the), sin(the)
    phi = t -> w * Tw * _g(t / Tw)
    fpos = t -> begin
        q = phi(t); dx = a * cos(q) - a; dy = b * sin(q)
        SVector(cth * dx - sth * dy, sth * dx + cth * dy)
    end
    ts = Tw < Ttot ? [Tw] : Float64[]
    if k["psi_mode"] == "tangent"
        kk = (b - a) / (b + a); flip = w < 0 ? Float64(π) : 0.0
        fpsi_t = t -> (u = phi(t) + π / 2; the + flip + u + atan(kk * sin(2u) / (1 - kk * cos(2u))))
        return ref_from_world(fpos, fpsi_t, ts, Ttot, p)
    else
        psi0 = k["psi0"]
        return ref_from_world(fpos, t -> psi0 + zero(t), ts, Ttot, p)
    end
end

"knobs: V_peak (V*), nu (h Om_peak / V_peak), delta (rad), t0, tu, th, td, T_total (t*)."
function coupled_ref(k::AbstractDict, p::NDParams)
    Vp = k["V_peak"]; d = k["delta"]; t0, tu, th, td = k["t0"], k["tu"], k["th"], k["td"]
    Wp = k["nu"] * Vp                                         # psidot* peak (h Om / V = 1)
    fv = t -> (V = Vp * _pulse(t, t0, tu, th, td); SVector(V * cos(d), V * sin(d)))
    K = p.K
    fpsi = t -> K * Wp * _pulse_int(t, t0, tu, th, td)
    kinks = [t0, t0 + tu, t0 + tu + th, t0 + tu + th + td]
    return ref_from_body(fv, fpsi, kinks, k["T_total"], p)
end

"knobs: v_creep (V*), delta (rad), Y (psidot*), pulses (fractions of Y), T_pre, Twarp, tu, th, td, tdwell (t*)."
function spin_creep_ref(k::AbstractDict, p::NDParams)
    vc = k["v_creep"]; dc = k["delta"]; Tw = k["Twarp"]; Tpre = k["T_pre"]
    tu, th, td, tdw = k["tu"], k["th"], k["td"], k["tdwell"]
    yaws = Float64.(k["pulses"]) .* k["Y"]; np = length(yaws)
    per = tu + th + td + tdw
    Tsc = [Tpre + (i - 1) * per for i in 1:np]
    Ttot = Tsc[end] + per
    fv = t -> (e = _S(_sat(t / Tw)); SVector(vc * cos(dc) * e, vc * sin(dc) * e))
    K = p.K
    fpsi = t -> begin
        s = zero(t)
        for i in 1:np
            s += yaws[i] * _pulse_int(t, Tsc[i], tu, th, td)
        end
        K * s
    end
    kinks = Float64[Tw]
    for i in 1:np
        append!(kinks, (Tsc[i], Tsc[i] + tu, Tsc[i] + tu + th, Tsc[i] + tu + th + td))
    end
    return ref_from_body(fv, fpsi, kinks, Ttot, p)
end

"""
    make_ref(family, knobs, p) -> NDRef

family: :octagon, :crab_circle, :crab_ellipse, :tangent_ellipse, :coupled_vomega, :spin_creep.
All knobs are non-dimensional.
"""
function make_ref(family::Symbol, k::AbstractDict, p::NDParams)
    family === :octagon && return octagon_ref(k, p)
    family in (:crab_circle, :crab_ellipse, :tangent_ellipse) && return ellipse_ref(k, p)
    family === :coupled_vomega && return coupled_ref(k, p)
    family === :spin_creep && return spin_creep_ref(k, p)
    error("unknown family $family")
end


"""
    with_rest(ref, Tlead, Ttrail) -> NDRef

Prepend `Tlead` and append `Ttrail` (both t*) of standstill to a reference. The motion is
time-shifted by Tlead; position and heading are held at the start and end values. Needs
vel(0) = 0, and vel(T) = 0 whenever Ttrail > 0 (checked by the caller via `ends_at_rest`).
"""
function with_rest(r::NDRef, Tlead::Float64, Ttrail::Float64)
    T0 = r.T
    vel = t -> ((s = t - Tlead; (s <= 0 || s >= T0) ? zero(SVector{3,typeof(t)}) : SVector{3}(r.vel(s))))
    psi = t -> r.psi(clamp(t - Tlead, 0.0, T0))
    pos = t -> r.pos(clamp(t - Tlead, 0.0, T0))
    ts = sort(unique(vcat(Tlead, r.tstops .+ Tlead, Tlead + T0)))
    return NDRef(vel, psi, pos, ts, Tlead + T0 + Ttrail)
end

"True if the reference speed at 0 and at T is below `tol` (ND)."
ends_at_rest(r::NDRef; tol = 1e-6) = norm(r.vel(0.0)) < tol && norm(r.vel(r.T)) < tol
