# =============================================================================
# nd_sim/src/gamma.jl — gamma_hat_nd: Eker–Nikolaou incremental gain, ND form
#
# Port of s_series/s3_closed_loop.jl `window_gamma`/`replay`/`gamma_lin`
# (the tierF_gamma_probe.jl construction) with the M-series ND conventions:
#   * axes compared as velocities, yaw as (h+l) psidot  -> S = diag(1,1,1+Lambda)
#   * probe amplitudes as fractions of the window's V0w* (>= 0.05 m/s / V_ref)
#   * probe frequencies scaled by t_x (same families and Xoshiro(7) seeds as S3)
#   * same actuator-riding rejection rule; NO early exit (brief §4).
# Also returns gamma_lin (ND form of s2 `gamma_lin`) and the replay fidelity.
# =============================================================================

using ForwardDiff, Random

const FS_CB = 1000.0     # replay controller/mixer rate [Hz, physical]
const FS_REP = 500.0     # replay save rate [Hz, physical]
const W_WIN = 2.0        # nominal window [s, physical]

const T2W_ND = SMatrix{3,4,Float64}([1.0 1.0 1.0 1.0;
                                     -1.0 1.0 1.0 -1.0;
                                     -1.0 1.0 -1.0 1.0])
const W2T_ND = SMatrix{4,3,Float64}(0.25 * [1.0 -1.0 -1.0;
                                            1.0 1.0 1.0;
                                            1.0 1.0 -1.0;
                                            1.0 -1.0 1.0])

struct ProbeND
    kind::Symbol
    freqs::Vector{Float64}      # physical Hz (scaled by t_x in the signal)
    phases::Vector{Float64}
    amp::Float64                # fraction of V0w*
    axes::Vector{Int}
end

"Probe signal in ND units; amp is a fraction of V0w* (yaw axis: V0w* * h/(h+l))."
function probe_signal_nd(p::NDParams, pr::ProbeND, tstar, V0w_star, Wstar)
    tx = p.t_x
    s = 0.0
    if pr.kind == :multisine
        @inbounds for (f, ph) in zip(pr.freqs, pr.phases)
            s += pr.amp / sqrt(length(pr.freqs)) * sin(2π * (f * tx) * tstar + ph)
        end
    elseif pr.kind == :step
        s = tstar >= 0.1 / tx ? pr.amp : 0.0
    elseif pr.kind == :chirp
        f0s, f1s = pr.freqs .* tx
        s = pr.amp * sin(2π * (f0s * tstar + (f1s - f0s) * tstar^2 / (2 * Wstar)))
    end
    return SVector(1 in pr.axes ? V0w_star * s : 0.0,
                   2 in pr.axes ? V0w_star * s : 0.0,
                   3 in pr.axes ? V0w_star * p.lambda_h * s : 0.0)
end

function lowpass_lam(sig, lam_star, dt_star)
    a = dt_star / (lam_star + dt_star)
    out = similar(sig); y = 0.0
    for n in eachindex(sig)
        y += a * (sig[n] - y); out[n] = y
    end
    return out
end

"Probe set: multisine 3 bands x 3 amplitudes x 4 axis sets + step + chirp (S3 make_probes)."
function make_probes()
    rng = Random.Xoshiro(7)
    probes = ProbeND[]
    amps = [0.01, 0.05, 0.2]
    for (f0, f1) in ((0.1, 3.0), (3.0, 10.0), (10.0, 30.0))
        fr = collect(range(f0, f1; length=10)[1:2:end])
        for amp in amps, axes in ([1], [2], [3], [1, 2, 3])
            push!(probes, ProbeND(:multisine, fr, 2π .* rand(rng, length(fr)), amp, axes))
        end
    end
    push!(probes, ProbeND(:step, [0.0], [0.0], 0.05, [1, 2, 3]))
    push!(probes, ProbeND(:chirp, [0.1, 12.0], [0.0], 0.05, [1, 2, 3]))
    return probes
end

"""
    replay_nd(p, x0, M_ff_fun, delta_fun, Wstar, lam_star) -> (tstar_vec, V_mat, counts)

Replay the recorded wrench feedforward `M_ff_fun(t*)` (task wrench ND) through
the Q filter with probe velocity error `delta_fun(t*)`, mixer + slew at FS_CB.
ND form of s3_closed_loop.jl `replay`; Q-filter coefficients per axis
qco(k) = (a0 = 1/lam*_k, b1 = m_eff*_k/lam*_k, b0 = d_eff*_k/lam*_k).
"""
function replay_nd(p::NDParams, x0::AbstractVector, M_ff_fun, delta_fun, Wstar::Float64,
                   lam_star::SVector{3,Float64})
    qc = [(a0 = 1.0 / lam_star[k], b1 = p.m_eff_star[k] / lam_star[k],
           b0 = p.d_eff_star[k] / lam_star[k]) for k in 1:3]
    xq = Ref(zeros(SVector{3,Float64}))
    d0 = delta_fun(0.0)
    M_now = Ref(M_ff_fun(0.0) .+ SVector{3}(qc[k].b1 * d0[k] for k in 1:3))
    inp = NDPlantInput(p)
    t_prev = Ref(0.0)
    V_prev = Ref(zeros(SVector{4,Float64}))
    nslew = Ref(0); nvolt = Ref(0); ncurr = Ref(0); ntick = Ref(0)
    dt_cb = 1.0 / (FS_CB * p.t_x)

    function tick!(integ)
        t = integ.t; dt = t - t_prev[]
        if dt > 0
            e = delta_fun(t)
            xq[] = xq[] .+ dt .* SVector{3}(-qc[k].a0 * xq[][k] + e[k] for k in 1:3)
            M_now[] = M_ff_fun(t) .+ SVector{3}((qc[k].b0 - qc[k].b1 * qc[k].a0) * xq[][k] + qc[k].b1 * e[k] for k in 1:3)
        end
        t_prev[] = t; ntick[] += 1
        omw = SVector{4}(integ.u[9], integ.u[10], integ.u[11], integ.u[12])
        V_des = SVector{4}(motor_torque_inverse_nd(p, (W2T_ND * M_now[])[i], omw[i]) for i in 1:4)
        slew = p.slew_hat * dt_cb
        V4 = dt > 0 ? SVector{4}(V_prev[][i] + clamp(V_des[i] - V_prev[][i], -slew, slew) for i in 1:4) : V_des
        inp.Vstar .= V4
        nvolt[] += maximum(abs.(V4)) > 0.98 ? 1 : 0
        i_now = maximum(abs.((V4 .- p.kbemf .* omw) .* (p.motor.V_max / p.motor.Ra) ./ p.motor.i_max))
        ncurr[] += i_now > 0.98 ? 1 : 0
        (dt > 0 && maximum(abs.(V4 .- V_prev[])) > 0.98 * p.slew_hat * dt) && (nslew[] += 1)
        V_prev[] = V4
        return nothing
    end
    cb = PeriodicCallback(tick!, dt_cb; initial_affect=true, save_positions=(false, false))
    saveat = collect(0.0:(1.0 / (FS_REP * p.t_x)):Wstar)
    prob = ODEProblem(plant_rhs_nd!, copy(Vector(x0)), (0.0, Wstar), inp)
    sol = solve(prob, FBDF(); reltol=1e-9, abstol=abstol_nd(p), saveat=saveat,
                callback=cb, dtmax=dt_cb, maxiters=10_000_000, save_idxs=[1, 2, 3])
    (string(sol.retcode) == "Success" && length(sol.u) == length(saveat)) ||
        error("replay failed: $(sol.retcode), $(length(sol.u)) saves vs $(length(saveat))")
    V = reduce(hcat, sol.u)
    return saveat, V, (nslew=nslew[], nvolt=nvolt[], ncurr=ncurr[], ntick=ntick[])
end

# ---- local linearisation for gamma_lin (s2_cruise_linearity.jl lin_AB/gamma_lin)
const ROWS23 = [1, 2, 3, 9, 10, 11, 12, 13, 14, 15, 16,
                19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
const FGRID = exp10.(range(log10(0.05), log10(30.0); length=40))

"A (23x23), Bv (23x4 ND per-wheel volts) of the mechanical rows at state x, V* op."
function lin_AB_nd(p::NDParams, x::AbstractVector, V_op::AbstractVector)
    th = SVector(x[5], x[6], x[7], x[8])
    inp = NDPlantInput(p)
    inp.Vstar .= V_op
    f = xx -> begin
        # xx = (v* 3, omega* 4, gammad* 4, zhat 12); rebuild the 30-state with
        # fixed psi/theta/position (the mechanical rows do not use them).
        u = vcat(xx[1:3], 0.0, th, xx[4:11], 0.0, 0.0, xx[12:23])
        du = similar(u)
        plant_rhs_nd!(du, u, inp, 0.0)
        du[ROWS23]
    end
    x23 = vcat(x[1:3], x[9:16], x[19:30])
    A = ForwardDiff.jacobian(f, x23)
    Bv = zeros(23, 4)
    b_wheel = p.t_x * p.R * p.motor.V_max * p.motor.G * p.motor.eta * p.motor.Kt /
              (p.V_ref * p.motor.Ra * p.Jw)
    for j in 1:4
        Bv[3 + j, j] = b_wheel
    end
    return A, Bv
end

"gamma_lin (ND-scaled) + the peak frequency f* [Hz physical]."
function gamma_lin_nd(p::NDParams, A, Bv, lam_star::SVector{3,Float64})
    # volts per ND task wrench: tau_phys = M* TqW_ref (W2T rows), V = tau Ra/(Kt G eta),
    # V* = V / V_max. (The /V_max was missing pre-2026-12-03, inflating gamma_lin ~24x.)
    Km = (p.motor.Ra * p.TqW_ref / (p.motor.G * p.motor.eta * p.motor.Kt * p.motor.V_max)) .* Matrix(W2T_ND)
    Kc = zeros(4, 23)
    for j in 1:4
        Kc[j, 3 + j] = p.kbemf
    end
    Aeff = A + Bv * Kc; Beff = Bv * Km
    C3 = [Matrix{Float64}(I, 3, 3) zeros(3, 20)]
    S = Diagonal([1.0, 1.0, 1.0 + p.Lambda])
    gnd = 0.0; fnd = 0.0
    for f in FGRID
        w = 2π * f * p.t_x
        Gw = C3 * (((im * w) * I - Aeff) \ Beff)
        M = zeros(ComplexF64, 3, 3)
        for k in 1:3
            Lk = 1.0 / (im * w * p.m_eff_star[k] + p.d_eff_star[k])
            Qk = (p.m_eff_star[k] * im * w + p.d_eff_star[k]) / (lam_star[k] * (im * w) + 1.0)
            for i in 1:3
                M[i, k] = (Gw[i, k] - (i == k ? Lk : 0.0)) * Qk
            end
        end
        g2 = opnorm(S * M / S)
        if g2 > gnd
            gnd = g2; fnd = f
        end
    end
    return gnd, fnd
end

"""
    gamma_hat_nd(p::NDParams, rec, t0star, Wstar, V0w_star, lam_star)
    -> (ghat, glin, fid, nrej, nprobe)

Full (no early exit) incremental gain on one window of the run record `rec`
(from simulate_nd). `V0w_star` is the window reference speed (ND), floored at
0.05 m/s / V_ref. `lam_star` is the controller's archived lambda in ND units.
"""
function gamma_hat_nd(p::NDParams, rec, t0star::Float64, Wstar::Float64,
                      V0w_star::Float64, lam_star::SVector{3,Float64})
    i0 = searchsortedfirst(rec.t, t0star); i1 = searchsortedlast(rec.t, t0star + Wstar)
    i1 - i0 < 100 && return (ghat=NaN, glin=NaN, fid=NaN, nrej=0, nprobe=0)
    tw = rec.t[i0:i1] .- rec.t[i0]
    om = rec.state[9:12, i0:i1]
    Mrec = [T2W_ND * SVector{4}(motor_torque_nd(p, rec.Vstar[i, i0 + j - 1], om[i, j]) for i in 1:4)
            for j in 1:length(tw)]
    M_ff_fun = let tw=tw, Mrec=Mrec
        t -> begin
            j = clamp(searchsortedlast(tw, t), 1, length(tw) - 1)
            f = clamp((t - tw[j]) / (tw[j + 1] - tw[j]), 0.0, 1.0)
            Mrec[j] .* (1 - f) .+ Mrec[j + 1] .* f
        end
    end
    x0 = rec.state[:, i0]
    Wrep = min(Wstar, tw[end])
    tr, V0r, st0 = replay_nd(p, x0, M_ff_fun, t -> zero(SVector{3,Float64}), Wrep, lam_star)
    vrec = reduce(hcat, [[rec.state[k, i0 + searchsortedlast(tw, tt) - 1] for k in 1:3] for tt in tr])
    fid = sqrt(mean((V0r .- vrec) .^ 2)) / max(1e-9, sqrt(mean(vrec .^ 2)))

    A, Bv = lin_AB_nd(p, x0, rec.Vstar[:, i0])
    glin, fstar = gamma_lin_nd(p, A, Bv, lam_star)

    probes = vcat(make_probes(),
                  [ProbeND(:multisine, [fstar], [0.0], a, ax)
                   for a in (0.01, 0.05) for ax in ([1], [2], [3], [1, 2, 3])])
    ride(s) = s.nslew + s.nvolt + s.ncurr
    S_col = reshape([1.0, 1.0, 1.0 + p.Lambda], 3, 1)   # yaw as (h+l) psidot, column for broadcast
    dt_rep = 1.0 / (FS_REP * p.t_x)
    # the 46+ probe replays are embarrassingly parallel; per-probe results are
    # collected and reduced after, so the outcome is thread-schedule-independent
    ratios = zeros(length(probes))
    rejected = falses(length(probes))
    Threads.@threads for ip in eachindex(probes)
        pr = probes[ip]
        _, Vd, stp = replay_nd(p, x0, M_ff_fun,
                               t -> SVector{3}(probe_signal_nd(p, pr, t, V0w_star, Wrep)), Wrep, lam_star)
        if ride(stp) > ride(st0) + 0.02 * st0.ntick
            rejected[ip] = true
            continue
        end
        m = min(size(Vd, 2), size(V0r, 2))
        dsig = reduce(hcat, [SVector{3}(probe_signal_nd(p, pr, tt, V0w_star, Wrep)) for tt in tr[1:m]])
        lq = reduce(vcat, [lowpass_lam(dsig[k, :], lam_star[k], dt_rep)' for k in 1:3])
        DT = ((Vd[:, 1:m] .- V0r[:, 1:m]) .- lq) .* S_col
        ratios[ip] = sqrt(mean(DT .^ 2)) / max(1e-15, sqrt(mean((dsig .* S_col) .^ 2)))
    end
    best = maximum([ratios[ip] for ip in eachindex(probes) if !rejected[ip]]; init=0.0)
    nrej = count(rejected)
    nrun = length(probes)
    return (ghat=best, glin=glin, fid=fid, nrej=nrej, nprobe=nrun)
end

"Per-wheel measured friction utilisation and physical slip at one ND state."
function contact_util_nd(p::NDParams, x::AbstractVector)
    Vx = x[1]; Vy = x[2]; Om = x[3]
    ti = SVector(x[5], x[6], x[7], x[8])
    wi = SVector(x[9], x[10], x[11], x[12])
    gi = SVector(x[13], x[14], x[15], x[16])
    zhx = SVector(x[19], x[20], x[21], x[22])
    zhy = SVector(x[23], x[24], x[25], x[26])
    zhs = SVector(x[27], x[28], x[29], x[30])
    ef = MVector{4,Float64}(undef); slip = MVector{4,Float64}(undef)
    @inbounds for i in 1:4
        tt = sawtooth_nd(ti[i])
        Ah, Bh, Ch, Dy = roller_levers_nd(p, i, tt)
        Fx, Fy, Mz, _, _, _, Vpx, Vpy, _ =
            contact_forces_nd(p, Vx, Vy, Om, wi[i], gi[i], Ah, Bh, Ch, Dy, zhx[i], zhy[i], zhs[i], i)
        ef[i] = hypot(Fx, Fy) / (p.mu * p.N_star[i])
        slip[i] = hypot(Vpx, Vpy) * p.V_ref
    end
    return SVector{4}(ef), SVector{4}(slip)
end


# =============================================================================
# Rest-window protocol (port of nd_sim_claude/REST_GAMMA_SPEC.md)
#
# Probe amplitudes are fractions of the Stribeck speed v_str (ND p.v_hat; at
# rest body speed = contact slip speed to first order), swept over REST_AMPS.
# The fit metric is absolute: rms(V_replay - V_rec)/v_str. Same replay and the
# same actuator-riding rejection rule as gamma_hat_nd; rejection causes are
# counted per limit (slew / voltage / current).
# =============================================================================

"Probe amplitudes of the rest protocol, as fractions of the Stribeck speed."
const REST_AMPS = (0.01, 0.03, 0.1, 0.3, 1.0)

"One rest amplitude's probe set: 3 bands x 4 axis sets multisine + step + chirp, all at amplitude `a`."
function make_rest_probes(a::Float64; seed::Int=11)
    rng = Random.Xoshiro(seed)
    probes = ProbeND[]
    for (f0, f1) in ((0.1, 3.0), (3.0, 10.0), (10.0, 30.0))
        fr = collect(range(f0, f1; length=10)[1:2:end])
        for axes in ([1], [2], [3], [1, 2, 3])
            push!(probes, ProbeND(:multisine, fr, 2π .* rand(rng, length(fr)), a, axes))
        end
    end
    push!(probes, ProbeND(:step, [0.0], [0.0], a, [1, 2, 3]))
    push!(probes, ProbeND(:chirp, [0.1, 12.0], [0.0], a, [1, 2, 3]))
    return probes
end

"""
    gamma_hat_rest_nd(p, rec, t0star, Wstar, lam_star; amps=REST_AMPS)
    -> (ghat, g_amp, glin, fid_abs, nrej, nprobe, rej)

Rest-window gamma-hat: amplitude sweep over `amps` (fractions of v_str),
absolute fit error, per-amplitude sup `g_amp`, ghat = sup over amplitudes.
`rej` counts rejected probes by the limit whose tick count triggered them.
"""
function gamma_hat_rest_nd(p::NDParams, rec, t0star::Float64, Wstar::Float64,
                           lam_star::SVector{3,Float64}; amps=REST_AMPS)
    i0 = searchsortedfirst(rec.t, t0star); i1 = searchsortedlast(rec.t, t0star + Wstar)
    nrej0 = (slew=0, volt=0, curr=0)
    i1 - i0 < 100 && return (ghat=NaN, g_amp=fill(NaN, length(amps)), glin=NaN,
                             fid_abs=NaN, nrej=0, nprobe=0, rej=nrej0)
    tw = rec.t[i0:i1] .- rec.t[i0]
    om = rec.state[9:12, i0:i1]
    Mrec = [T2W_ND * SVector{4}(motor_torque_nd(p, rec.Vstar[i, i0 + j - 1], om[i, j]) for i in 1:4)
            for j in 1:length(tw)]
    M_ff_fun = let tw=tw, Mrec=Mrec
        t -> begin
            j = clamp(searchsortedlast(tw, t), 1, length(tw) - 1)
            f = clamp((t - tw[j]) / (tw[j + 1] - tw[j]), 0.0, 1.0)
            Mrec[j] .* (1 - f) .+ Mrec[j + 1] .* f
        end
    end
    x0 = rec.state[:, i0]
    Wrep = min(Wstar, tw[end])
    V0 = p.v_hat
    tr, V0r, st0 = replay_nd(p, x0, M_ff_fun, t -> zero(SVector{3,Float64}), Wrep, lam_star)
    vrec = reduce(hcat, [[rec.state[k, i0 + searchsortedlast(tw, tt) - 1] for k in 1:3] for tt in tr])
    fid_abs = sqrt(mean((V0r .- vrec) .^ 2)) / V0

    A, Bv = lin_AB_nd(p, x0, rec.Vstar[:, i0])
    glin, fstar = gamma_lin_nd(p, A, Bv, lam_star)

    # (amplitude, probe) job list: the standard rest set plus 4 f* multisines per amplitude
    jobs = Tuple{Int,ProbeND}[]
    for (ia, a) in enumerate(amps)
        for pr in vcat(make_rest_probes(a),
                       [ProbeND(:multisine, [fstar], [0.0], a, ax)
                        for ax in ([1], [2], [3], [1, 2, 3])])
            push!(jobs, (ia, pr))
        end
    end
    ride(s) = s.nslew + s.nvolt + s.ncurr
    S_col = reshape([1.0, 1.0, 1.0 + p.Lambda], 3, 1)
    dt_rep = 1.0 / (FS_REP * p.t_x)
    ratios = zeros(length(jobs))
    rejected = falses(length(jobs))
    rej_slew = zeros(Int, length(jobs)); rej_volt = zeros(Int, length(jobs)); rej_curr = zeros(Int, length(jobs))
    Threads.@threads for ij in eachindex(jobs)
        ia, pr = jobs[ij]
        _, Vd, stp = replay_nd(p, x0, M_ff_fun,
                               t -> SVector{3}(probe_signal_nd(p, pr, t, V0, Wrep)), Wrep, lam_star)
        if ride(stp) > ride(st0) + 0.02 * st0.ntick
            rejected[ij] = true
            rej_slew[ij] = stp.nslew > st0.nslew
            rej_volt[ij] = stp.nvolt > st0.nvolt
            rej_curr[ij] = stp.ncurr > st0.ncurr
            continue
        end
        m = min(size(Vd, 2), size(V0r, 2))
        dsig = reduce(hcat, [SVector{3}(probe_signal_nd(p, pr, tt, V0, Wrep)) for tt in tr[1:m]])
        lq = reduce(vcat, [lowpass_lam(dsig[k, :], lam_star[k], dt_rep)' for k in 1:3])
        DT = ((Vd[:, 1:m] .- V0r[:, 1:m]) .- lq) .* S_col
        ratios[ij] = sqrt(mean(DT .^ 2)) / max(1e-15, sqrt(mean((dsig .* S_col) .^ 2)))
    end
    g_amp = fill(NaN, length(amps))
    for ia in eachindex(amps)
        acc = [ratios[ij] for ij in eachindex(jobs) if jobs[ij][1] == ia && !rejected[ij]]
        isempty(acc) || (g_amp[ia] = maximum(acc))
    end
    ok = filter(!isnan, g_amp)
    ghat = isempty(ok) ? NaN : maximum(ok)
    return (ghat=ghat, g_amp=g_amp, glin=glin, fid_abs=fid_abs,
            nrej=count(rejected), nprobe=length(jobs),
            rej=(slew=sum(rej_slew), volt=sum(rej_volt), curr=sum(rej_curr)))
end
