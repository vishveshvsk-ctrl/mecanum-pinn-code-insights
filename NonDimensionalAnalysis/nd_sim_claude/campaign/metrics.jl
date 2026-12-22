# Window and run descriptors. ND unless the name ends in _s.

const NU_CAP = 50.0
const V_FLOOR_MS = 1e-3          # speed floor (m/s) for nu and beta

"Contact quantities of every wheel at one state: (eta_f per wheel, slip speed per wheel)."
function contact_state(p::ND.NDParams, x)
    th = SVector(x[5], x[6], x[7], x[8]); om = SVector(x[9], x[10], x[11], x[12])
    gm = SVector(x[13], x[14], x[15], x[16])
    vpx, vpy, wz, = ND.kinematics_nd(p, x[1], x[2], x[3], th, om, gm)
    ef = MVector{4,Float64}(undef); sl = MVector{4,Float64}(undef)
    for i in 1:4
        fx, fy, = ND.contact_nd(p, p.N[i], wz[i], vpx[i], vpy[i], x[18+i], x[22+i], x[26+i])
        ef[i] = hypot(fx, fy) / p.N[i]; sl[i] = hypot(vpx[i], vpy[i])
    end
    return SVector(ef), SVector(sl)
end

"Reference speed on the three axes as ND velocities (yaw as (1+Lambda) psidot*)."
refspeed(p, v) = sqrt(v[1]^2 + v[2]^2 + ((1 + p.Lambda) * v[3])^2)

"Window peak reference speed V0w*, floored at 0.05 m/s / V."
function window_V0(p, ref, t0, W)
    ts = range(t0, t0 + W; length = max(5, round(Int, W * p.scales.t_x / 0.01)))
    return max(maximum(refspeed(p, ref.vel(t)) for t in ts), 0.05 / p.scales.V)
end

"Moving average (n samples, centred, shrinking at the edges)."
function movavg(x::AbstractMatrix, n::Int)
    out = similar(x); h = n ÷ 2; m = size(x, 2)
    cs = cumsum(x; dims = 2)
    for j in 1:m
        a = max(1, j - h); b = min(m, j + h)
        out[:, j] = (cs[:, b] .- (a > 1 ? cs[:, a-1] : 0)) ./ (b - a + 1)
    end
    return out
end

"""
    window_metrics(p, rec, ref, t0, W; ctrl_diag) -> NamedTuple

rec = RunRecord from simulate_nd (logged at every mixer tick). Gamma fields are not included.
"""
function window_metrics(p::ND.NDParams, rec, ref, t0::Float64, W::Float64)
    s = p.scales; tx = s.t_x; vnl = ND.vnl_star(p); dtm = p.dt_mix
    eps = 1e-9 * dtm
    i0 = searchsortedfirst(rec.t, t0 - eps); i1 = searchsortedlast(rec.t, t0 + W + eps)
    n = i1 - i0 + 1
    V0w = window_V0(p, ref, t0, W)
    # ---- reference statistics at 100 Hz
    dt100 = 0.01 / tx
    ts = collect(t0:dt100:(t0 + W))
    refv = [ref.vel(t) for t in ts]; refa = [ND.accel(ref, t) for t in ts]
    speed = [hypot(v[1], v[2]) for v in refv]
    u = speed ./ vnl
    v1 = V_FLOOR_MS / s.V
    nu = [min(abs(v[3]) / max(speed[j], v1), NU_CAP) for (j, v) in enumerate(refv)]
    beta_mean = beta_span = NaN
    if maximum(speed) >= v1
        ang = [atan(v[2], v[1]) for v in refv]
        bm = atan(sum(speed .* sin.(ang)), sum(speed .* cos.(ang)))
        dev = [rad2deg(atan(sin(a - bm), cos(a - bm))) for (a, sp) in zip(ang, speed) if sp >= v1]
        beta_mean = mod(rad2deg(bm), 360); beta_span = maximum(dev) - minimum(dev)
    end
    pia = [hypot(a[1], a[2], a[3]) for a in refa]
    pax = maximum(abs(a[1]) for a in refa); pay = maximum(abs(a[2]) for a in refa); pap = maximum(abs(a[3]) for a in refa)
    pic = p.K * maximum(abs(v[3]) * speed[j] for (j, v) in enumerate(refv))
    al = ND.alloc_matrices(p)
    ep = [ND.inverse_util_nd(p, refv[j], refa[j], al) for j in eachindex(ts)]
    jpk = argmax([e.eta for e in ep])
    wref = [begin
                td = tan.(p.delta)
                @. v[1] - v[3] * p.Lambda * p.sy + td * (v[2] + v[3] * p.sx)
            end for v in refv]
    crossings = sum(count(j -> sign(wref[j][i]) * sign(wref[j+1][i]) < 0, 1:length(ts)-1) for i in 1:4)
    # ---- measured achieved acceleration (20 ms moving average + central difference)
    Vm = rec.state[1:3, i0:i1] .* [1.0, 1.0, 1.0]
    Pia_ach = NaN
    if n >= 25
        nma = max(3, round(Int, 0.02 / tx / dtm))
        sm = movavg(Vm, nma)
        a = (sm[:, 3:end] .- sm[:, 1:end-2]) ./ (2dtm)
        Pia_ach = maximum(hypot(a[1, j], a[2, j], a[3, j]) for j in axes(a, 2))
    end
    # ---- measured contact utilisation / slip (100 Hz)
    step100 = max(1, round(Int, dt100 / dtm))
    etaf = Float64[]; slmax = Float64[]; slmin = Float64[]
    for j in i0:step100:i1
        ef, sl = contact_state(p, view(rec.state, :, j))
        push!(etaf, maximum(ef)); push!(slmax, maximum(sl)); push!(slmin, minimum(sl))
    end
    # ---- tracking error (every logged sample)
    ev = 0.0
    for j in i0:i1
        r = ref.vel(rec.t[j]); x = rec.state
        ev += (x[1, j] - r[1])^2 + (x[2, j] - r[2])^2 + ((1 + p.Lambda) * (x[3, j] - r[3]))^2
    end
    ev_nd = sqrt(ev / n) / V0w
    # ---- actuator riding
    Vs = rec.Vstar; om = rec.state
    rv = count(j -> maximum(abs.(view(Vs, :, j))) > 0.98, i0:i1) / n
    ri = count(j -> maximum(abs.(p.tau_V .* view(Vs, :, j) .- p.beta_m .* view(om, 9:12, j))) > 0.98 * p.tau_i, i0:i1) / n
    rs = count(j -> j > 1 && maximum(abs.(view(Vs, :, j) .- view(Vs, :, j - 1))) > 0.98 * p.slew * dtm, i0:i1) / n
    ride = max(rv, ri, rs)
    # ---- governor (PID-rate entries inside the window)
    d = rec.diag
    k0 = searchsortedfirst(d.t, t0 - eps); k1 = searchsortedlast(d.t, t0 + W + eps)
    npid = k1 - k0 + 1
    gov = npid > 0 ? count(<(1 - 1e-9), view(d.g, k0:k1)) / npid : 0.0
    grd = npid > 0 ? count(view(d.guard, k0:k1)) / npid : 0.0
    bin = (gov > 0.05 || grd > 0.05 || ride > 0.05) ? "governed" : ev_nd > 0.05 ? "poor_track" : "tracks"
    return (u_mean = mean(u), u_max = maximum(u), Vstar_max = maximum(speed),
            nu_med = median(nu), beta_mean_deg = beta_mean, beta_span_deg = beta_span,
            Pia_cmd = maximum(pia), Pia_cmd_x = pax, Pia_cmd_y = pay, Pia_cmd_psi = pap,
            util_ax_x = pax / p.a_cap[1], util_ax_y = pay / p.a_cap[2], util_ax_psi = pap / p.a_cap[3],
            Pic_max = pic, Pia_ach = Pia_ach,
            eta_prior_peak = ep[jpk].eta, eta_prior_mech = String(ep[jpk].mechanism), eta_prior_wheel = ep[jpk].binding_wheel,
            etaf_peak = maximum(etaf), etaf_t90 = count(>(0.9), etaf) / length(etaf),
            slip_peak_over_vstr = maximum(slmax) / p.v_hat, stick_frac = count(<(p.v_hat), slmin) / length(slmin),
            wheel_ref_crossings = crossings,
            ev_nd = ev_nd, ride = ride, ride_v = rv, ride_i = ri, ride_s = rs, gov_active = gov, guard = grd,
            bin = bin, V0w_star = V0w)
end

"Run-level summary over the whole record."
function run_metrics(p::ND.NDParams, rec, ref, T = rec.t[end])
    wm = window_metrics(p, rec, ref, 0.0, T)
    return (ev_nd = wm.ev_nd, ride = wm.ride, ride_v = wm.ride_v, ride_i = wm.ride_i, ride_s = wm.ride_s,
            gov_active = wm.gov_active, guard = wm.guard, etaf_peak = wm.etaf_peak, etaf_t90 = wm.etaf_t90,
            slip_peak_over_vstr = wm.slip_peak_over_vstr, stick_frac = wm.stick_frac, V0_star = wm.V0w_star)
end
