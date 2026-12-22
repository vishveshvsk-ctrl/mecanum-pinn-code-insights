#!/usr/bin/env julia
# =============================================================================
# s3_closed_loop.jl — S-series stage S3: closed-loop trajectory classes.
#
# For one plant set (same --mu/--case/--com flags as S1/S2), runs the archived
# best PID-CT (pid_v2_ct_clean, oracle-clean feedback) on ND reference
# trajectories, bins every evaluated motion point
#     infeasible  (a-priori no-slip utilisation > 1; not simulated)
#     governed    (friction-circle governor active (g<1) or guard_hit on >5% of
#                  PID ticks, or actuator riding a limit on >5% of samples)
#     poor_track  (ND velocity tracking error rms > 5%, unsaturated)
#     tracks      (none of the above)
# and computes the brute-force gamma_hat (Eker-Nikolaou incremental norm, the
# tierF_gamma_probe.jl construction) on 2 s windows of the flown trajectory.
# A point is "linear" iff bin == tracks and gamma_hat < 1. Along each line of
# increasing acceleration demand Pi_a the tipping point is located by
# log-bisection.
#
# Differences from nonlinearity_analysis/tierF_gamma_probe.jl (deliberate):
#   * windows are cut from the recorded time vector (the probe log is 1 kHz; the
#     archived script assumes 500 Hz, which halves the window and time-stretches
#     the recorded feedforward 2x);
#   * the gamma ratio uses ND axis units (yaw as (h+l)*psidot);
#   * probe amplitudes are fractions of the motion's V0 (yaw: V0/(h+l));
#   * a reduced probe set (46 replays per window instead of 78).
# Plant set: friction case 2 means LOW VISCOUS DAMPING WITH ADAMOV COUPLING
# KEPT (the schedulers' friction_case=2 would also switch coupling off); this is
# done by writing the case-2 p1/p2 into the case-1 slots and running case 1.
#
# Usage (from NonDimensionalAnalysis/), one process per shard:
#   MECANUM_JULIA_PROJECT=$PWD julia --project=. -t 1 $PWD/s_series/s3_closed_loop.jl \
#       --mu 0.8 --case 2 --class transient|reversal|creep --shard k --nshards n [--smoke]
# Output: results/s_series/s3/<tag>/<class>_shard<k>.csv (one row per evaluated point)
# =============================================================================
include(joinpath(@__DIR__, "s2_cruise_linearity.jl"))     # plant set consts, lin_AB, gamma_lin, LAM, LIM
using OrdinaryDiffEq, DiffEqCallbacks, Random

const CLASS   = argval("--class", "transient")
const SHARD   = parse(Int, argval("--shard", "0"))
const NSHARDS = parse(Int, argval("--nshards", "1"))
const SMOKE   = "--smoke" in ARGS
const S3DIR   = joinpath(OUTDIR, "s3", TAG)
mkpath(S3DIR)
const G0 = 9.81
const HL = PARAMS.h + PARAMS.l
const V_STR = LUGRE.v_str

# ---- plant used by the closed loop: case-2 damping in the case-1 slots ---------
const BASE_RUN = let b = deepcopy(BASE)
    b["platform"]["viscous"]["p1_case1"] = P1
    b["platform"]["viscous"]["p2_case1"] = P2
    b
end
const PARAMS_RUN = Main.PlatformParams(BASE_RUN; mu_friction = MU)
@assert PARAMS_RUN.p1_case1 == P1 && PARAMS_RUN.p2_case1 == P2

# ---- controller ----------------------------------------------------------------------
const PID_GAINS = let
    paths = [joinpath(ROOT, "hybrid_ctrl_v2", "runs_pid_v3", "seed$s", "pid_v2_ct_clean",
                      "best_config.json") for s in 1:5]
    best = sort([(JSON.parsefile(c)["best_score"], c) for c in filter(isfile, paths)]; by = first)[1][2]
    JSON.parsefile(best)["best_gains"]
end

function make_pid()
    kw = (lam_inner_x = PID_GAINS["lam_inner_x"], lam_inner_y = PID_GAINS["lam_inner_y"],
          lam_inner_psi = PID_GAINS["lam_inner_psi"], N = PID_GAINS["N"],
          feedforward = PID_GAINS["feedforward"], lim = LIM, log_diag = true,
          vcmd_clamp = SVector(2VNL, 2VNL, 2VNL / PARAMS.h))
    _, _, po = Main.build_controller_v2(:pid, kw)
    return po
end

# ---- ND reference builders (body frame) ----------------------------------------------
_S(x)  = 10x^3 - 15x^4 + 6x^5
_dS(x) = 30x^2 - 60x^3 + 30x^4
_SI(x) = 2.5x^4 - 3x^5 + x^6
_c01(x) = clamp(x, 0.0, 1.0)
const Getter = Main.Profiles.Getter
mkref(Vx, Vy, psi, Wz, Ax, Ay, al, T) =
    Main.Profiles.VelRef(Getter(Vx), Getter(Vy), Getter(psi), Getter(Wz), Getter(Ax), Getter(Ay),
                         Getter(al), Float64[], T)

const T_PRE = 0.3      # rest before the motion starts

"""Motion spec for one ND point. Returns (velref, V0, windows::Vector{(t0, label)}) or nothing."""
function motion(class, u, nu, beta_deg, Pia)
    b = deg2rad(beta_deg)
    if class == "transient"
        V0 = u * VNL; Om = nu * V0 / PARAMS.h
        T = 1.875 * V0 / (Pia * MU * G0)                 # peak smoothstep accel = Pia*mu*g
        H = 2.5; Ttot = T_PRE + T + H
        s = t -> _S(_c01((t - T_PRE) / T)); ds = t -> (0 < t - T_PRE < T) ? _dS((t - T_PRE) / T) / T : 0.0
        psi = t -> t <= T_PRE ? 0.0 : t <= T_PRE + T ? Om * T * _SI((t - T_PRE) / T) :
                 Om * (0.5T + (t - T_PRE - T))
        vr = mkref(t -> V0 * cos(b) * s(t), t -> V0 * sin(b) * s(t), psi, t -> Om * s(t),
                   t -> V0 * cos(b) * ds(t), t -> V0 * sin(b) * ds(t), t -> Om * ds(t), Ttot)
        wins = [(T_PRE, "ramp")]
        T > 2.0 && push!(wins, (T_PRE + T - 2.0, "ramp_end"))
        push!(wins, (Ttot - 2.0, "cruise"))
        return vr, V0, wins
    elseif class == "reversal"
        V0 = u * VNL; Om = nu * V0 / PARAMS.h
        Tp = 2π * V0 / (Pia * MU * G0)                   # peak accel = Pia*mu*g
        Tp > 6.0 && return nothing
        Ttot = T_PRE + 2Tp + 0.5
        on = t -> T_PRE < t < T_PRE + 2Tp
        ph = t -> 2π * (t - T_PRE) / Tp
        sv = t -> on(t) ? sin(ph(t)) : 0.0
        dv = t -> on(t) ? 2π / Tp * cos(ph(t)) : 0.0
        psi = t -> t <= T_PRE ? 0.0 : Om * Tp / (2π) * (1 - cos(ph(min(t, T_PRE + 2Tp))))
        vr = mkref(t -> V0 * cos(b) * sv(t), t -> V0 * sin(b) * sv(t), psi, t -> Om * sv(t),
                   t -> V0 * cos(b) * dv(t), t -> V0 * sin(b) * dv(t), t -> Om * dv(t), Ttot)
        # windows centred on the 2nd and 3rd velocity zero crossings
        wins = [(T_PRE + k * Tp / 2 - 1.0, "reversal") for k in 2:3 if T_PRE + k * Tp / 2 + 1.0 <= Ttot]
        return vr, V0, wins
    elseif class == "creep"
        V0 = u * V_STR; Om = nu * V0 / PARAMS.h        # here u = V0 / v_str
        T = 1.0; H = 3.0; Ttot = T_PRE + T + H + T + 2.5
        t1 = T_PRE + T + H
        s = t -> _S(_c01((t - T_PRE) / T)) - _S(_c01((t - t1) / T))
        ds = t -> ((0 < t - T_PRE < T) ? _dS((t - T_PRE) / T) / T : 0.0) -
                ((0 < t - t1 < T) ? _dS((t - t1) / T) / T : 0.0)
        psi = t -> Om * (t <= T_PRE ? 0.0 : t <= T_PRE + T ? T * _SI((t - T_PRE) / T) :
                       t <= t1 ? 0.5T + (t - T_PRE - T) :
                       t <= t1 + T ? 0.5T + H + T * (_c01((t - t1) / T) - _SI(_c01((t - t1) / T))) :
                       0.5T + H + 0.5T)
        vr = mkref(t -> V0 * cos(b) * s(t), t -> V0 * sin(b) * s(t), psi, t -> Om * s(t),
                   t -> V0 * cos(b) * ds(t), t -> V0 * sin(b) * ds(t), t -> Om * ds(t), Ttot)
        return vr, V0, [(T_PRE + T + 0.5, "creep"), (Ttot - 2.0, "hold")]
    end
    error("unknown class $class")
end

# ---- a-priori screen (S1 utilisation, smoothstep/sine peak) ----------------------
function prior_eta(class, u, nu, beta_deg, Pia)
    class == "creep" && return 0.0
    b = deg2rad(beta_deg); V0 = u * VNL; Om = nu * V0 / PARAMS.h; acc = Pia * MU * G0
    best = 0.0
    for s in range(0.0, 1.0; length = 21)
        # transient: accel profile ~ dS peaks at s=0.5 speed; take envelope max(a)*max(v) conservatively
        v = SVector(V0 * cos(b) * s, V0 * sin(b) * s, Om * s)
        a = SVector(acc * cos(b), acc * sin(b), nu * acc / PARAMS.h) .* sqrt(max(0.0, 1 - (2s - 1)^2))
        best = max(best, util_max(v, a))
    end
    return best
end

function util_max(v, a)
    Vx, Vy, w = v; ax, ay, al = a
    m, ms, Is, aX, aY = LIM.m, LIM.ms, LIM.Is, LIM.aX, LIM.aY
    bb = SVector(ms*ax - m*aY*al - ms*w*Vy - m*aX*w^2,
                 ms*ay + m*aX*al + ms*w*Vx - m*aY*w^2 - LIM.Phi_y*Vy,
                 -m*aY*ax + m*aX*ay + Is*al + m*w*(aX*Vx + aY*Vy) - LIM.Phi_psi*w)
    Fpar = LIM.Apar_pinv * bb
    dl, px, py = PARAMS.delta, PARAMS.wc_x, PARAMS.wc_y
    e = 0.0
    for i in 1:4
        Fperp = LIM.kperp[i] * (Vy + w * px[i])
        om  = (Vx - w*py[i] + tan(dl[i]) * (Vy + w*px[i])) / PARAMS.R
        omd = (ax - al*py[i] + tan(dl[i]) * (ay + al*px[i])) / PARAMS.R
        tau = PARAMS.J_wheel * omd + P1 * om + PARAMS.R * (Fpar[i] * cos(dl[i]) - Fperp * sin(dl[i]))
        cur = (tau / (MOTOR.G * MOTOR.eta) + MOTOR.tau_f * sign(om)) / MOTOR.Kt
        V   = MOTOR.Ra * cur + MOTOR.Kb * MOTOR.G * om
        e = max(e, hypot(Fpar[i], Fperp) / LIM.mu_N[i], abs(V) / MOTOR.V_max, abs(cur) / MOTOR.i_max)
    end
    return e
end

# ---- closed-loop run ---------------------------------------------------------------
function run_closed_loop(vr)
    pr = Main.Profiles.velref_to_posref(vr)
    Main.Profiles.publish!(pr)
    cfg = Main.HybridConfig(tracking = :pose, estimator = :oracle, use_dhat = false,
                            use_asmc = false, use_mpc = false, use_pid = true, fuzzy = false,
                            fixed_weights = Main.weights_for(:pid), use_pose_fix = false,
                            sensor_seed = 4)
    oracle = Main.OracleEstimator(:clean; seed = 4, scale = 1.0)
    po = make_pid()
    _, _, bus = Main.SchedulerMod.run_hybrid(cfg, PARAMS_RUN, :s3; chi = CHI, friction_case = 1,
                                             return_bus = true, est = oracle, ref = pr,
                                             pid_override = po)
    probe = get(Main.SchedulerMod.ESTIMATOR_PROBE_LOG, objectid(bus), NamedTuple[])
    t  = [p.t for p in probe]
    U  = reduce(hcat, [Vector(p.u) for p in probe])
    VC = reduce(hcat, [Vector(p.v_cmd) for p in probe])
    Main.SchedulerMod.clear_probe_log!(bus)
    return (t = t, state = U, v_cmd = VC, gam = copy(po.gamma_log), guard = copy(po.guard_hit_log), ref = pr)
end

# ---- run metrics ---------------------------------------------------------------------
function contact_eta(x)
    Vx, Vy, w = x[1], x[2], x[3]
    ti = SVector(x[5], x[6], x[7], x[8]); wi = SVector(x[9], x[10], x[11], x[12])
    gi = SVector(x[13], x[14], x[15], x[16])
    zx = SVector(x[19], x[20], x[21], x[22]); zy = SVector(x[23], x[24], x[25], x[26])
    zs = SVector(x[27], x[28], x[29], x[30])
    px, py = PARAMS.wc_x, PARAMS.wc_y; R, Rd = PARAMS.R, PARAMS.Ra; dl = PARAMS.delta
    sdi = sin.(dl); cdi = cos.(dl); tdi = tan.(dl)
    tt = Main.sawtooth_approx.(ti); st = sin.(tt); ct = cos.(tt); tn = tan.(tt)
    DY = Rd .* tdi .* tn
    Vpx = @. Vx - w * (py + DY) - wi * R + gi * sdi * (Rd * ct - R) + DY * gi * cdi * st
    Vpy = @. Vy + w * px + gi * cdi * (R * ct - Rd)
    wz  = @. w - gi * (-st * cdi)
    Ni = PARAMS.N_per_roller
    e = MVector{4,Float64}(undef); slip = similar(e)
    for i in 1:4
        fr = Main.lugre_dyn_rates(LUGRE, :adamov, PARAMS.f_coulomb, Ni[i], CHI, wz[i], Vpx[i], Vpy[i],
                                  zx[i], zy[i], zs[i])
        e[i] = hypot(fr[1], fr[2]) / (MU * Ni[i]); slip[i] = hypot(Vpx[i], Vpy[i])
    end
    return e, slip
end

function run_metrics(r, vr, V0)
    t = r.t; n = length(t)
    sel = findall(>(T_PRE), t)
    ev = [hypot(r.state[1, k] - vr.Vx(t[k]), r.state[2, k] - vr.Vy(t[k]), HL * (r.state[3, k] - vr.Wz(t[k])))
          for k in sel]
    ep = [hypot(r.state[17, k] - r.ref.xo(t[k]), r.state[18, k] - r.ref.yo(t[k])) for k in sel]
    om = r.state[9:12, :]
    i_now = (r.v_cmd .- MOTOR.Kb .* MOTOR.G .* om) ./ MOTOR.Ra
    # MOVING samples: reference speed above max(2 v_str, 0.5 V0). Standstill
    # (before motion / after a stop) is the hold regime: the linear loop chatters
    # against the preslip spring there at the slew limit; reported separately.
    vref(k) = hypot(vr.Vx(t[k]), vr.Vy(t[k]), HL * vr.Wz(t[k]))
    thr = min(2V_STR, 0.5V0)
    mov = [vref(k) > thr for k in 1:n]
    rideV(k) = maximum(abs.(r.v_cmd[:, k])) > 0.98 * MOTOR.V_max
    rideI(k) = maximum(abs.(i_now[:, k])) > 0.98 * MOTOR.i_max
    # slew between successive v_cmd updates (mixer updates every tick, 1 kHz)
    rideS(k) = k > 1 && maximum(abs.(r.v_cmd[:, k] .- r.v_cmd[:, k - 1])) > 0.98 * MOTOR.dV_max * (t[k] - t[k - 1])
    frac(f, mask) = (idx = findall(mask); isempty(idx) ? 0.0 : count(f, idx) / length(idx))
    ride_v = frac(rideV, mov); ride_i = frac(rideI, mov); ride_s = frac(rideS, mov)
    rest_chatter = frac(rideS, .!mov)
    # governor logs are at the PID rate; map each entry to the nearest log sample
    npid = length(r.gam)
    pidk = npid == 0 ? Int[] : [clamp(round(Int, (j - 1) / max(1, npid - 1) * (n - 1)) + 1, 1, n) for j in 1:npid]
    movp = [mov[k] for k in pidk]
    g_act = npid == 0 || !any(movp) ? 0.0 : count(j -> movp[j] && r.gam[j] < 1.0 - 1e-9, 1:npid) / count(movp)
    g_hit = npid == 0 || !any(movp) ? 0.0 : count(j -> movp[j] && r.guard[j], 1:npid) / count(movp)
    # measured friction utilisation, 100 Hz decimation
    etas = Float64[]; slips = Float64[]
    for k in 1:10:n
        e, s = contact_eta(r.state[:, k]); push!(etas, maximum(e)); push!(slips, maximum(s))
    end
    return (ev_nd = sqrt(mean(ev .^ 2)) / V0, ep_nd = maximum(ep) / PARAMS.h,
            ride = max(ride_v, ride_i, ride_s), ride_v = ride_v, ride_i = ride_i, ride_s = ride_s,
            gov_active = g_act, guard = g_hit, rest_chatter = rest_chatter,
            etaf_peak = maximum(etas), etaf_t90 = count(>(0.9), etas) / length(etas),
            slip_peak_over_vstr = maximum(slips) / V_STR)
end

# ---- gamma_hat machinery (tierF_gamma_probe.jl, parameterised) --------------------
const FS_CB = 1000.0
const FS_REP = 500.0
const W_WIN = 2.0
const T2W = SMatrix{3,4,Float64}([1.0 1.0 1.0 1.0; -1.0 1.0 1.0 -1.0; -1.0 1.0 -1.0 1.0] ./ [1.0, 1.0, LEVER])
qco(k) = (a0 = 1.0 / LAM[k], b1 = LIM.m_eff[k] / LAM[k], b0 = LIM.d_eff[k] / LAM[k])

function abstol30()
    at = fill(1e-7, 30); at[1:3] .= 1e-8; at[5:8] .= 1e-8; at[19:26] .= 1e-10
    return at
end

function replay(x0, M_ff_fun, delta_fun, W)
    qc = qco.(1:3); xq = zeros(3)
    d0 = delta_fun(0.0); M0 = M_ff_fun(0.0)
    M_now = [M0[k] + qc[k].b1 * d0[k] for k in 1:3]
    t_prev = 0.0; V_prev = zeros(4)
    nslew = nvolt = ncurr = ntick = 0
    bus = Main.BusMod.ControllerBus()
    pp = Main.PlantMod.PlantODEParams(PARAMS, CHI, P1, P2, :adamov, LUGRE, MOTOR, bus)
    function tick!(integ)
        t = integ.t; dt = t - t_prev
        if dt > 0
            for k in 1:3
                e = delta_fun(t)[k]
                xq[k] += dt * (-qc[k].a0 * xq[k] + e)
                M_now[k] = M_ff_fun(t)[k] + (qc[k].b0 - qc[k].b1 * qc[k].a0) * xq[k] + qc[k].b1 * e
            end
        end
        t_prev = t; ntick += 1
        omw = integ.u[9:12]
        V_des = Main.PlantMod.motor_torque_inverse(W2T * SVector{3}(M_now), SVector{4}(omw), MOTOR)
        V4 = dt > 0 ? SVector{4}(V_prev .+ clamp.(Vector(V_des) .- V_prev, -MOTOR.dV_max * dt, MOTOR.dV_max * dt)) :
                      V_des
        bus.v_cmd = V4
        i_now = (Vector(V4) .- MOTOR.Kb .* MOTOR.G .* omw) ./ MOTOR.Ra
        nvolt += maximum(abs.(Vector(V4))) > 0.98 * MOTOR.V_max ? 1 : 0
        ncurr += maximum(abs.(i_now)) > 0.98 * MOTOR.i_max ? 1 : 0
        (dt > 0 && maximum(abs.(Vector(V4) .- V_prev)) > 0.98 * MOTOR.dV_max * dt) && (nslew += 1)
        V_prev .= V4
        return nothing
    end
    cb = PeriodicCallback(tick!, 1 / FS_CB; initial_affect = true)
    saveat = collect(0.0:1 / FS_REP:W)
    prob = ODEProblem(Main.PlantMod.plant_rhs!, copy(x0[1:30]), (0.0, W), pp)
    sol = solve(prob, FBDF(); reltol = 1e-9, abstol = abstol30(), saveat = saveat, callback = cb,
                dtmax = 1e-3, maxiters = 10_000_000)
    V = reduce(hcat, [sol(tt)[1:3] for tt in saveat])
    return saveat, V, (nslew = nslew, nvolt = nvolt, ncurr = ncurr, ntick = ntick)
end

struct Probe
    kind::Symbol; freqs::Vector{Float64}; phases::Vector{Float64}; amp::Float64; axes::Vector{Int}
end

"Probe signal in native units; amp is a fraction of V0 (yaw axis: V0/(h+l))."
function probe_signal(p::Probe, t, V0)
    s = zeros(3); scale = (V0, V0, V0 / HL)
    if p.kind == :multisine
        for (f, ph) in zip(p.freqs, p.phases), k in p.axes
            s[k] += scale[k] * p.amp / sqrt(length(p.freqs)) * sin(2π * f * t + ph)
        end
    elseif p.kind == :step
        for k in p.axes
            s[k] = t >= 0.1 ? scale[k] * p.amp : 0.0
        end
    elseif p.kind == :chirp
        f0, f1 = p.freqs
        for k in p.axes
            s[k] = scale[k] * p.amp * sin(2π * (f0 * t + (f1 - f0) * t^2 / (2 * W_WIN)))
        end
    end
    return s
end

function lowpass_lam(sig, lam, dt)
    a = dt / (lam + dt); out = similar(sig); y = 0.0
    for n in eachindex(sig)
        y += a * (sig[n] - y); out[n] = y
    end
    return out
end

function make_probes()
    rng = Random.Xoshiro(7); probes = Probe[]
    amps = SMOKE ? [0.01, 0.1] : [0.01, 0.05, 0.2]
    for (f0, f1) in ((0.1, 3.0), (3.0, 10.0), (10.0, 30.0))
        fr = collect(range(f0, f1; length = 10)[1:2:end])
        for amp in amps, axes in ([1], [2], [3], [1, 2, 3])
            push!(probes, Probe(:multisine, fr, 2π .* rand(rng, length(fr)), amp, axes))
        end
    end
    push!(probes, Probe(:step, [0.0], [0.0], 0.05, [1, 2, 3]))
    push!(probes, Probe(:chirp, [0.1, 12.0], [0.0], 0.05, [1, 2, 3]))
    return probes
end
const PROBES = make_probes()

"gamma_hat on one window [t0, t0+W] of run r (ND ratio). Early exit once > 1 if `early`."
function window_gamma(r, t0, V0; early = false)
    i0 = searchsortedfirst(r.t, t0); i1 = searchsortedlast(r.t, t0 + W_WIN)
    i1 - i0 < 100 && return (ghat = NaN, glin = NaN, fid = NaN, ride0 = NaN, nrej = 0, nprobe = 0)
    tw = r.t[i0:i1] .- r.t[i0]
    om = r.state[9:12, i0:i1]
    Mrec = reduce(hcat, [T2W * Main.PlantMod.motor_torque(SVector{4}(r.v_cmd[:, i0 + j - 1]),
                                                          SVector{4}(om[:, j]), MOTOR) for j in 1:length(tw)])
    M_ff_fun = let tw = tw, Mrec = Mrec
        t -> begin
            j = clamp(searchsortedlast(tw, t), 1, length(tw) - 1)
            f = clamp((t - tw[j]) / (tw[j + 1] - tw[j]), 0.0, 1.0)
            Mrec[:, j] .* (1 - f) .+ Mrec[:, j + 1] .* f
        end
    end
    x0 = Vector(r.state[:, i0])
    Wrep = min(W_WIN, tw[end])
    tr, V0r, st0 = replay(x0, M_ff_fun, t -> zeros(3), Wrep)
    vrec = reduce(hcat, [[r.state[k, i0 + searchsortedlast(tw, tt) - 1] for k in 1:3] for tt in tr])
    fid = sqrt(mean((V0r .- vrec) .^ 2)) / max(1e-9, sqrt(mean(vrec .^ 2)))
    # gamma_lin backstop at window start -> extra single-sine probes at f*
    A, Bv = lin_AB(x0[1:3], x0[9:12], x0[13:16], x0[19:30], x0[5:8], r.v_cmd[:, i0])
    glin, _, glin_nd, fstar = gamma_lin(A, Bv)
    probes = vcat(PROBES, [Probe(:multisine, [fstar], [0.0], a, ax) for a in (0.01, 0.05)
                           for ax in ([1], [2], [3], [1, 2, 3])])
    ride(s) = s.nslew + s.nvolt + s.ncurr
    best = 0.0; nrej = 0; nrun = 0
    S = [1.0, 1.0, HL]
    for p in probes
        _, Vd, stp = replay(x0, M_ff_fun, t -> probe_signal(p, t, V0), Wrep)
        nrun += 1
        if ride(stp) > ride(st0) + 0.02 * st0.ntick
            nrej += 1; continue
        end
        m = min(size(Vd, 2), size(V0r, 2))
        dsig = reduce(hcat, [probe_signal(p, tt, V0) for tt in tr[1:m]])
        lq = reduce(vcat, [lowpass_lam(dsig[k, :], LAM[k], 1 / FS_REP)' for k in 1:3])
        DT = ((Vd[:, 1:m] .- V0r[:, 1:m]) .- lq) .* S
        ratio = sqrt(mean(DT .^ 2)) / max(1e-15, sqrt(mean((dsig .* S) .^ 2)))
        best = max(best, ratio)
        (early && best > 1.0) && break
    end
    return (ghat = best, glin = glin_nd, fid = fid, ride0 = ride(st0) / st0.ntick, nrej = nrej, nprobe = nrun)
end

# ---- evaluate one ND point ------------------------------------------------------------
const HEADER = "class,u,nu,beta_deg,Pi_a,eta_prior,bin,linear,gamma_hat,gamma_hat_cruise,gamma_lin_nd," *
               "ev_nd,ep_nd,ride,ride_v,ride_i,ride_s,gov_active,guard,rest_chatter,etaf_peak,etaf_t90,slip_over_vstr," *
               "fid_max,probes_rejected,windows,wall_s"

function evaluate(class, u, nu, bd, Pia; early = true)
    t0 = time()
    ep = prior_eta(class, u, nu, bd, Pia)
    row(bin, lin, g, gc, gl, m, fid, nrej, nw) = @sprintf(
        "%s,%.4f,%.3f,%d,%.5f,%.4f,%s,%d,%.4f,%.4f,%.4f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3g,%.4f,%d,%d,%.1f",
        class, u, nu, bd, Pia, ep, bin, lin, g, gc, gl, m.ev_nd, m.ep_nd, m.ride, m.ride_v, m.ride_i, m.ride_s,
        m.gov_active, m.guard, m.rest_chatter, m.etaf_peak, m.etaf_t90, m.slip_peak_over_vstr, fid, nrej, nw, time() - t0)
    nanm = (ev_nd = NaN, ep_nd = NaN, ride = NaN, ride_v = NaN, ride_i = NaN, ride_s = NaN, gov_active = NaN,
            guard = NaN, rest_chatter = NaN, etaf_peak = NaN, etaf_t90 = NaN, slip_peak_over_vstr = NaN)
    ep > 1.0 && return (row(  "infeasible", 0, NaN, NaN, NaN, nanm, NaN, 0, 0), false)
    mot = motion(class, u, nu, bd, Pia)
    mot === nothing && return (row("out_of_range", 0, NaN, NaN, NaN, nanm, NaN, 0, 0), false)
    vr, V0, wins = mot
    local r
    try
        r = run_closed_loop(vr)
    catch err
        @warn "closed-loop run failed" class u nu bd Pia err
        return (row("run_failed", 0, NaN, NaN, NaN, nanm, NaN, 0, 0), false)
    end
    m = run_metrics(r, vr, V0)
    bin = (m.gov_active > 0.05 || m.guard > 0.05 || m.ride > 0.05) ? "governed" :
          m.ev_nd > 0.05 ? "poor_track" : "tracks"
    g = 0.0; gc = NaN; gl = 0.0; fidm = 0.0; nrej = 0; nw = 0
    if bin != "governed"
        for (tw0, lab) in wins
            w = window_gamma(r, tw0, V0; early = early && bin == "tracks" && lab != "hold")
            isnan(w.ghat) && continue
            nw += 1; nrej += w.nrej; fidm = max(fidm, w.fid); gl = max(gl, w.glin)
            if lab == "hold"
                gc = w.ghat                     # standstill: reported, not part of the decision
            else
                lab == "cruise" && (gc = w.ghat)
                g = max(g, w.ghat)
            end
            (early && bin == "tracks" && g > 1.0 && lab != "hold") && break
        end
    end
    lin = bin == "tracks" && g < 1.0
    return (row(bin, lin ? 1 : 0, g, gc, gl, m, fidm, nrej, nw), lin)
end

# ---- lines ------------------------------------------------------------------------------
function s1_edge()
    d = readdlm(joinpath(OUTDIR, "s1_$(TAG)_edges.csv"), ','; header = true)[1]
    Dict((Float64(r[1]), Float64(r[2]), Int(r[3])) => (Float64(r[4]), Float64(r[7])) for r in eachrow(d))
end

function lines_for(class)
    if class == "transient"
        return [(u, nu, b) for u in [0.1, 0.2, 0.3, 0.45], nu in NUS, b in 0:45:315] |> vec
    elseif class == "reversal"
        return [(u, nu, b) for u in [0.1, 0.2, 0.3], nu in [0.0, 0.5, -0.5, 1.0, -1.0], b in 0:45:315] |> vec
    else
        pts = [(k, 0.0, b) for k in [0.5, 1.0, 2.0, 5.0, 10.0], b in 0:45:315] |> vec
        append!(pts, [(k, nu, 0) for k in [0.5, 1.0, 2.0, 5.0, 10.0], nu in (0.5, -0.5)])
        return pts
    end
end

function run_line(io, class, u, nu, bd, edge)
    if class == "creep"
        r, _ = evaluate(class, u, nu, bd, 0.0; early = false); println(io, r); flush(io); return
    end
    eta0, pmax = get(edge, (u, nu, bd), (2.0, 0.0))
    (eta0 >= 0.95 || !(pmax > 0)) && return          # cruise already outside the envelope
    hi = isfinite(pmax) ? 0.95 * pmax : 1.0
    lo = class == "reversal" ? max(0.02, 2π * u * VNL / (MU * G0 * 6.0)) : 0.02
    lo >= hi && return
    ev(p) = (x = evaluate(class, u, nu, bd, p); println(io, x[1]); flush(io); x[2])
    lin_lo = ev(lo)
    lin_lo || return                                  # nonlinear already at the gentlest demand
    ev(hi) && return                                  # linear up to the envelope edge
    for _ in 1:(SMOKE ? 1 : 4)                        # log-bisection on the tipping point
        mid = sqrt(lo * hi)
        ev(mid) ? (lo = mid) : (hi = mid)
    end
end

function main_s3()
    edge = class_edge = CLASS == "creep" ? Dict() : s1_edge()
    L = lines_for(CLASS)
    SMOKE && (L = L[[1, length(L) ÷ 2]])
    mine = [L[k] for k in eachindex(L) if (k - 1) % NSHARDS == SHARD]
    out = joinpath(S3DIR, "$(CLASS)_shard$(SHARD)$(SMOKE ? "_smoke" : "").csv")
    @printf("S3 %s class=%s shard %d/%d: %d of %d lines -> %s\n", TAG, CLASS, SHARD, NSHARDS,
            length(mine), length(L), out)
    open(out, "w") do io
        println(io, HEADER); flush(io)
        for (u, nu, bd) in mine
            run_line(io, CLASS, u, nu, bd, edge)
        end
    end
    println("S3 shard done")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main_s3()
end
