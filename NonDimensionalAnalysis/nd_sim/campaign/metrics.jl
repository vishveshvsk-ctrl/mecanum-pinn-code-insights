# =============================================================================
# nd_sim/campaign/metrics.jl — window descriptors and run-level summaries
#
# Column conventions per brief §6. ND units unless the name says _s (seconds).
# V0w is the per-window reference speed (ND), floored at 0.05 m/s / V_ref.
# =============================================================================

using Statistics, Printf

"Reference speed profile over a window (physical m/s), on the record grid."
function _ref_speeds(rec, ref, p, i0, i1)
    return [hypot(ref.Vx(rec.t[k]), ref.Vy(rec.t[k])) * p.V_ref for k in i0:i1]
end

"""
    window_metrics(p, rec, ref, t0star, Wstar) -> NamedTuple

Descriptor row for one window (gamma fields are added by the caller).
"""
function window_metrics(p::NDParams, rec, ref, t0star::Float64, Wstar::Float64)
    tx, Vr = p.t_x, p.V_ref
    i0 = searchsortedfirst(rec.t, t0star)
    i1 = min(searchsortedlast(rec.t, t0star + Wstar), length(rec.t))
    i1 = max(i1, i0)
    ts = rec.t[i0:i1]
    n = length(ts)
    # ---- reference samples ----
    Vxs = [ref.Vx(t) for t in ts]; Vys = [ref.Vy(t) for t in ts]
    Oms = [ref.Om(t) for t in ts]
    dVxs = [ref.dVx(t) for t in ts]; dVys = [ref.dVy(t) for t in ts]
    als = [ref.al(t) for t in ts]
    spd = hypot.(Vxs, Vys) .* Vr
    V0w = max(maximum(hypot.(Vxs, Vys)), 0.05 / Vr)
    u = spd ./ p.v_nl
    # direction (body frame of the reference)
    beta = atan.(Vys, Vxs)
    wmove = spd .> 1e-3
    if any(wmove) && sum(spd[wmove]) > 1e-6
        C = sum(spd[wmove] .* cos.(beta[wmove])); S = sum(spd[wmove] .* sin.(beta[wmove]))
        beta_mean = atan(S, C)
        dev = abs.(rem.(beta[wmove] .- beta_mean .+ π, 2π, RoundNearest))
        beta_span = 2 * maximum(dev)
        beta_mean_deg = rad2deg(beta_mean)
        beta_span_deg = rad2deg(beta_span)
    else
        beta_mean_deg = NaN; beta_span_deg = NaN
    end
    # nu (rotation share), capped at 50
    nu_vals = [hypot(Oms[k] * p.Om_ref * p.h, 0) / max(spd[k], 1e-3) for k in 1:n]
    nu_med = median(min.(nu_vals, 50))
    # commanded demand (Pi_t = 1: a* = a/(mu g))
    Pia_cmd_x = maximum(abs.(dVxs)); Pia_cmd_y = maximum(abs.(dVys))
    Pia_cmd_psi = maximum(abs.(als))
    Pia_cmd = maximum(hypot.(dVxs, dVys))
    util_ax_x = Pia_cmd_x / p.a_cap_star[1]
    util_ax_y = Pia_cmd_y / p.a_cap_star[2]
    util_ax_psi = Pia_cmd_psi / p.a_cap_star[3]
    Pic_max = maximum(abs.(Oms) .* hypot.(Vxs, Vys)) * p.Gamma
    # ---- achieved acceleration: central difference + 20 ms moving average ----
    dt_log = (rec.t[min(i1, i0 + 1)] - rec.t[i0]) * tx
    acc = zeros(n)
    for k in 2:n-1
        dtk = (rec.t[i0 + k] - rec.t[i0 + k - 2]) * tx
        acc[k] = hypot(rec.state[1, i0 + k] - rec.state[1, i0 + k - 2],
                       rec.state[2, i0 + k] - rec.state[2, i0 + k - 2]) * Vr / dtk
    end
    maw = max(1, round(Int, 0.02 / max(dt_log, 1e-6)))
    acc_ma = copy(acc)
    for k in 1:n
        lo = max(1, k - maw); hi = min(n, k + maw)
        acc_ma[k] = mean(acc[lo:hi])
    end
    Pia_ach = maximum(acc_ma) / (p.mu * p.g)
    # ---- a-priori utilisation along the reference ----
    dt = 0.01 / tx
    eta_pr = 0.0; mech = ""; wheel = 0
    tw = rec.t[i0]
    while tw <= rec.t[i1]
        r = inverse_util_nd(p, SVector(ref.Vx(tw), ref.Vy(tw), ref.Om(tw)),
                            SVector(ref.dVx(tw), ref.dVy(tw), ref.al(tw)))
        if r.eta > eta_pr; eta_pr = r.eta; mech = r.mechanism; wheel = r.binding_wheel; end
        tw += dt
    end
    # ---- measured friction utilisation and slip (100 Hz decimation) ----
    step = max(1, round(Int, 0.01 / (dt_log * tx)))
    etas = Float64[]; slips = Float64[]
    for k in 1:step:n
        ef, sl = contact_util_nd(p, rec.state[:, i0 + k - 1])
        push!(etas, maximum(ef)); push!(slips, maximum(sl))
    end
    etaf_peak = maximum(etas)
    etaf_t90 = count(>(0.9), etas) / length(etas)
    slip_peak_over_vstr = maximum(slips) / p.lugre.v_str
    # ---- stick indicators ----
    stick = 0
    for k in 1:n
        _, sl = contact_util_nd(p, rec.state[:, i0 + k - 1])
        minimum(sl) < p.lugre.v_str && (stick += 1)
    end
    stick_frac = stick / n
    # wheel-reference sign crossings (no-slip wheel speeds)
    crossings = 0
    om_ref = zeros(n, 4)
    for k in 1:n
        Vx = Vxs[k]; Vy = Vys[k]; Om = Oms[k]
        for i in 1:4
            om_ref[k, i] = Vx - p.Lambda * p.s_y[i] * Om + tan(p.delta[i]) * (Vy + p.s_x[i] * Om)
        end
    end
    for k in 2:n, i in 1:4
        (om_ref[k, i] > 0) != (om_ref[k-1, i] > 0) && (crossings += 1)
    end
    # ---- tracking ----
    HLfac = 1 + p.Lambda
    ev = [hypot(rec.state[1, i0 + k - 1] - Vxs[k], rec.state[2, i0 + k - 1] - Vys[k],
                HLfac * (rec.state[3, i0 + k - 1] - Oms[k])) for k in 1:n]
    ev_nd = sqrt(mean(ev .^ 2)) / V0w
    # ---- saturation (moving samples only) ----
    thr = min(2 * p.lugre.v_str, 0.5 * V0w * Vr)
    mov = findall(>(thr), spd)
    nv = ni = ns = 0
    for k in mov
        V4 = rec.Vstar[:, i0 + k - 1]
        maximum(abs.(V4)) > 0.98 && (nv += 1)
        om4 = rec.state[9:12, i0 + k - 1]
        i_now = maximum(abs.((V4 .- p.kbemf .* om4) .* (p.motor.V_max / p.motor.Ra) ./ p.motor.i_max))
        i_now > 0.98 && (ni += 1)
        if k > 1
            dtk = (rec.t[i0 + k - 1] - rec.t[i0 + k - 2]) * tx
            maximum(abs.(rec.Vstar[:, i0 + k - 1] .- rec.Vstar[:, i0 + k - 2])) > 0.98 * p.slew_hat * dtk &&
                (ns += 1)
        end
    end
    nm = max(length(mov), 1)
    ride_v = nv / nm; ride_i = ni / nm; ride_s = ns / nm
    ride = max(ride_v, ride_i, ride_s)
    # ---- governor / guard (controller tick logs, mapped to moving) ----
    g = rec.diag.g; gu = rec.diag.guard
    npid = length(g)
    gov_active = 0.0; guard = 0.0
    if npid > 0
        mv = 0; ga = 0; gh = 0
        for j in 1:npid
            tstar_j = j * rec.controller.dt_ctl_star
            k = searchsortedlast(rec.t, tstar_j)
            k < 1 && continue
            spd_j = hypot(ref.Vx(rec.t[k]), ref.Vy(rec.t[k])) * Vr
            spd_j <= thr && continue
            mv += 1
            g[j] < 1.0 - 1e-9 && (ga += 1)
            gu[j] && (gh += 1)
        end
        mv > 0 && (gov_active = ga / mv; guard = gh / mv)
    end
    # ---- rest vs motion (user direction 2026-12-03) ----
    # rest: peak reference translation AND yaw (as (1+Lambda) rim velocity,
    # V_ref units) both below v_str. Rest windows are binned on the tracking
    # error normalised by v_str* instead of V0w (the reference speed is
    # meaningless as a normaliser there); motion windows keep ev_nd.
    vstr_star = p.lugre.v_str / Vr
    is_rest = (maximum(spd) < p.lugre.v_str) &&
              (maximum(abs.(Oms)) * (1 + p.Lambda) * Vr < p.lugre.v_str)
    ev_rest = sqrt(mean(ev .^ 2)) / vstr_star
    ev_bin = is_rest ? ev_rest : ev_nd
    # ---- bin ----
    bin = (gov_active > 0.05 || guard > 0.05 || ride > 0.05) ? "governed" :
          ev_bin > 0.05 ? "poor_track" : "tracks"
    return (u_mean=mean(u), u_max=maximum(u), Vstar_max=maximum(hypot.(Vxs, Vys)),
            nu_med=nu_med, beta_mean_deg=beta_mean_deg, beta_span_deg=beta_span_deg,
            Pia_cmd=Pia_cmd, Pia_cmd_x=Pia_cmd_x, Pia_cmd_y=Pia_cmd_y, Pia_cmd_psi=Pia_cmd_psi,
            util_ax_x=util_ax_x, util_ax_y=util_ax_y, util_ax_psi=util_ax_psi, Pic_max=Pic_max,
            Pia_ach=Pia_ach, eta_prior_peak=eta_pr, eta_prior_mech=mech, eta_prior_wheel=wheel,
            etaf_peak=etaf_peak, etaf_t90=etaf_t90, slip_peak_over_vstr=slip_peak_over_vstr,
            stick_frac=stick_frac, wheel_ref_crossings=crossings,
            ev_nd=ev_nd, ev_rest=ev_rest, rest=is_rest,
            ride=ride, ride_v=ride_v, ride_i=ride_i, ride_s=ride_s,
            gov_active=gov_active, guard=guard, bin=bin, V0w_star=V0w,
            t0_s=t0star * tx, W_s=Wstar * tx)
end

"Run-level summary row (ev/ride/governor/eta_f/slip over the whole run)."
function run_metrics(p::NDParams, rec, ref)
    tx = p.t_x
    n = length(rec.t)
    spd = _ref_speeds(rec, ref, p, 1, n)
    HLfac = 1 + p.Lambda
    ev = [hypot(rec.state[1, k] - ref.Vx(rec.t[k]), rec.state[2, k] - ref.Vy(rec.t[k]),
                HLfac * (rec.state[3, k] - ref.Om(rec.t[k]))) for k in 1:n]
    V0 = max(maximum(spd), 0.05)
    ev_nd = sqrt(mean(ev .^ 2)) / V0
    step = max(1, round(Int, 0.01 / (rec.t[2] * tx)))
    etas = Float64[]; slips = Float64[]
    for k in 1:step:n
        ef, sl = contact_util_nd(p, rec.state[:, k])
        push!(etas, maximum(ef)); push!(slips, maximum(sl))
    end
    g = rec.diag.g
    npid = length(g)
    gov = npid == 0 ? 0.0 : count(<(1.0 - 1e-9), g) / npid
    gua = npid == 0 ? 0.0 : count(identity, rec.diag.guard) / npid
    return (ev_nd=ev_nd, etaf_peak=maximum(etas),
            etaf_t90=count(>(0.9), etas) / length(etas),
            slip_peak_over_vstr=maximum(slips) / p.lugre.v_str,
            gov_active=gov, guard=gua)
end
