# Eker-Nikolaou incremental gain on one window (ND form of the S3 construction) and the
# local-Jacobian bound gamma_lin (ND form of S2 gamma_lin). No early exit.
#
# Probe families keep S3's physical frequency bands (Hz) and times (s), converted to t*
# with t_x. Probe amplitudes are fractions of V0w* (yaw: V0w* h/(h+l)).

const ROWS23 = SVector{23,Int}(1, 2, 3, 9, 10, 11, 12, 13, 14, 15, 16,
                               19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30)
const FGRID_HZ = exp10.(range(log10(0.05), log10(30.0); length = 40))

"Rows (v, omega, gamma, z) of the RHS as a function of those 23 states."
function mech_rows_nd(p::NDParams, y::AbstractVector{T}, theta, V) where {T}
    u = zeros(T, 30); du = zeros(T, 30)
    u[1:3] = y[1:3]; u[5:8] = theta
    u[9:12] = y[4:7]; u[13:16] = y[8:11]; u[19:30] = y[12:23]
    plant_rhs_nd!(du, u, PlantInput(p, V), 0.0)
    return du[ROWS23]
end

"""Velocity-dependent Coriolis / centrifugal wrench that the PID-CT feedforward adds from the measured velocity
(`cor_x`, `cor_y` and the velocity part of `com_psi` in `step!`). It cancels the same terms of the plant."""
@inline function cancel_wrench(p::NDParams, v)
    vx, vy, w = v[1], v[2], v[3]
    return SVector(-p.K * (w * vy + p.r_m * p.eps_X * w^2),
                    p.K * (w * vx - p.r_m * p.Lambda * p.eps_Y * w^2),
                    p.K * p.r_m * w * (p.lam_h * p.eps_X * vx + p.lam_l * p.eps_Y * vy))
end

"Components in body axes of a fixed world vector (x, y) after the heading has grown by dpsi; yaw unchanged."
@inline function rot_cmd(v, dpsi)
    s, c = sincos(dpsi)
    return SVector(c * v[1] + s * v[2], -s * v[1] + c * v[2], v[3])
end

"""Command part of the feedforward in `step!`: m a_c + d v_cmd + COM inertial terms of a_c, with
a_c = a_ref + K psidot J v_cmd. Together with `cancel_wrench` it is the whole feedforward."""
@inline function command_wrench(p::NDParams, vcmd, aref, psidot)
    m, d = design_model(p)
    ac = SVector(aref[1] + p.K * psidot * vcmd[2], aref[2] - p.K * psidot * vcmd[1], aref[3])
    com = SVector(-p.r_m * p.Lambda * p.eps_Y * ac[3], p.r_m * p.eps_X * ac[3],
                  -p.r_m * p.lam_l * p.eps_Y * ac[1] + p.r_m * p.lam_h * p.eps_X * ac[2])
    return m .* ac .+ d .* vcmd .+ com
end

"Recorded velocity command and reference acceleration (body axes) at time t; zero before the first controller update."
function recorded_command(rec, t, dt_mix)
    j = searchsortedlast(rec.diag.t, t + 1e-6 * dt_mix)
    j == 0 && return (zeros(SVector{3,Float64}), zeros(SVector{3,Float64}))
    return (rec.diag.vcmd[j], rec.diag.aref[j])
end

"""
Add the heading change as a state and let the command v_cmd (body axes) follow it: A, B, C of the plant (velocity in
states 1:3) -> A, B, C from u' to the tracking error v - v_cmd. The linearisation is frozen in time, so the command is
frozen too (a_c = 0); then a no-slip plant with centred COM gives exactly L.
"""
function follow_augment(p::NDParams, A, B, C3, vc, psidot)
    arf = SVector(-p.K * psidot * vc[2], p.K * psidot * vc[1], 0.0)     # a_ref giving a_c = 0
    J = ForwardDiff.jacobian(q -> Vector(command_wrench(p, rot_cmd(vc, q[1]), rot_cmd(arf, q[1]), q[2])), [0.0, psidot])
    n = size(A, 1)
    Aa = [A B * J[:, 1]; zeros(1, n) 0.0]
    Aa[1:n, 3] .+= B * J[:, 2]
    Aa[n+1, 3] = p.K                                                   # heading change' = K * yaw rate
    return Aa, [B; zeros(1, size(B, 2))], [C3 [-vc[2]; vc[1]; 0.0]]
end

"""
    gamma_lin_nd(p, x, Vop, lam; cancel = true, cmd = nothing) -> (gamma_lin, fstar)

`cancel = true` (default since 2026-12-08) closes the Coriolis cancellation `cancel_wrench` around the linearised
plant, i.e. the plant the PI actually sees. `cancel = false` gives the earlier definition.

`cmd = v_cmd` at the window start lets the command follow the heading (see `follow_augment`); the output is then the
tracking error v - v_cmd instead of v.

sup over frequency of sigma_max(S (G_w - L) Q / S), S = diag(1, 1, 1+Lambda), linearised at
state x and voltage Vop. fstar is returned in cycles per t*.
"""
function gamma_lin_nd(p::NDParams, x::AbstractVector, Vop::SVector{4}, lam::SVector{3}; cancel::Bool = true, cmd = nothing)
    y = x[collect(ROWS23)]; theta = x[5:8]
    A = ForwardDiff.jacobian(yy -> mech_rows_nd(p, yy, theta, Vop), y)
    Bv = zeros(23, 4); Kc = zeros(4, 23)
    for j in 1:4
        Bv[3+j, j] = p.tau_V / p.jw
        Kc[j, 3+j] = p.beta_m / p.tau_V           # motor inverse folded in: V = tau/tauV + beta_m w/tauV
    end
    Km = Matrix(W2T) ./ p.tau_V
    Aeff = A + Bv * Kc; Beff = Bv * Km
    C3 = [Matrix{Float64}(I, 3, 3) zeros(3, 20)]
    cancel && (Aeff += Beff * ForwardDiff.jacobian(v -> Vector(cancel_wrench(p, v)), Vector(x[1:3])) * C3)
    S = Diagonal([1.0, 1.0, 1 + p.Lambda])
    m, d = design_model(p)
    cmd === nothing || ((Aeff, Beff, C3) = follow_augment(p, Aeff, Beff, C3, cmd, x[3]))
    best = 0.0; fstar = 0.0
    for fhz in FGRID_HZ
        f = fhz * p.t_x_s; w = 2pi * f
        Gw = C3 * (((im * w) * I - Aeff) \ Beff)
        M = zeros(ComplexF64, 3, 3)
        for k in 1:3
            Lk = 1 / (im * w * m[k] + d[k])
            Qk = (m[k] * im * w + d[k]) / (lam[k] * (im * w) + 1)
            for i in 1:3
                M[i, k] = (Gw[i, k] - (i == k ? Lk : 0.0)) * Qk
            end
        end
        g = opnorm(S * M / S)
        g > best && (best = g; fstar = f)
    end
    return best, fstar
end

# ---- probes ----------------------------------------------------------------------------
struct Probe
    kind::Symbol
    freqs::Vector{Float64}      # Hz (converted at evaluation), or cycles/t* when nd=true
    phases::Vector{Float64}
    amp::Float64
    axes::Vector{Int}
    nd::Bool
end

function make_probes()
    rng = Random.Xoshiro(7); probes = Probe[]
    for (f0, f1) in ((0.1, 3.0), (3.0, 10.0), (10.0, 30.0))
        fr = collect(range(f0, f1; length = 10)[1:2:end])
        for amp in (0.01, 0.05, 0.2), axes in ([1], [2], [3], [1, 2, 3])
            push!(probes, Probe(:multisine, fr, 2pi .* rand(rng, length(fr)), amp, axes, false))
        end
    end
    push!(probes, Probe(:step, [0.0], [0.0], 0.05, [1, 2, 3], false))
    push!(probes, Probe(:chirp, [0.1, 12.0], [0.0], 0.05, [1, 2, 3], false))
    return probes
end
const PROBES = make_probes()
const W_CHIRP_S = 2.0          # chirp sweep duration (s), as in S3, independent of the window

"Probe signal delta*(t*) on the three velocity channels."
function probe_signal(p::NDParams, pr::Probe, t::Float64, V0::Float64)
    scale = SVector(V0, V0, V0 * p.lam_h)
    tx = p.t_x_s
    s = 0.0
    if pr.kind === :multisine
        @inbounds for j in eachindex(pr.freqs)
            f = pr.nd ? pr.freqs[j] : pr.freqs[j] * tx
            s += pr.amp / sqrt(length(pr.freqs)) * sin(2pi * f * t + pr.phases[j])
        end
    elseif pr.kind === :step
        s = t >= 0.1 / tx ? pr.amp : 0.0
    else
        f0 = pr.freqs[1] * tx; f1 = pr.freqs[2] * tx; Wc = W_CHIRP_S / tx
        s = pr.amp * sin(2pi * (f0 * t + (f1 - f0) * t^2 / (2Wc)))
    end
    return SVector(1 in pr.axes ? scale[1] * s : 0.0, 2 in pr.axes ? scale[2] * s : 0.0,
                   3 in pr.axes ? scale[3] * s : 0.0)
end

# ---- replay ----------------------------------------------------------------------------
struct Interp
    t::Vector{Float64}
    M::Vector{SVector{3,Float64}}
end
@inline function (itp::Interp)(t)
    j = clamp(searchsortedlast(itp.t, t), 1, length(itp.t) - 1)
    f = clamp((t - itp.t[j]) / (itp.t[j+1] - itp.t[j]), 0.0, 1.0)
    return itp.M[j] .* (1 - f) .+ itp.M[j+1] .* f
end

"""Replay the recorded total applied wrench M_tot (feedforward + feedback) from x0, with probe delta pushed through
Q(s) = (m s + d)/(lambda s + 1). Returns (velocity at saveat, ride counts, linear reference, command change).

`follow = (t -> (v_cmd, a_ref, psi, psidot) recorded)`: the command is kept fixed in the world frame, so it is re-rotated
with the replayed heading and the command wrench is re-evaluated. The fourth return value is v_cmd(replay) - v_cmd(recorded)
at saveat; subtracting it turns velocity changes into tracking-error changes.

`q_exact = true`: Q is discretised exactly for an input held over one mixer period, and the linear reference is the
design model L (also exact) driven by the very same Q*delta samples that are added to M_tot, so discretisation of Q
and L adds no residual (torque still drifts slightly within a period through back-EMF).
`q_exact = false` reproduces the earlier forward-Euler update (all results before 2026-12-08); the third return value is
then unused and the caller filters delta with `lowpass`. `saveat` must be every 2nd mixer tick."""
function replay(p::NDParams, lam, x0, M_tot, delta::F, W::Float64, saveat; reltol, abstol, q_exact::Bool = true,
                vref::R = nothing, follow::C = nothing) where {F,R,C}
    m, d = design_model(p)
    a0 = 1 ./ lam; b1 = m ./ lam; b0 = d ./ lam
    inp = PlantInput(p)
    xq = Ref(zeros(SVector{3,Float64})); Mnow = Ref(M_tot(0.0) .+ b1 .* delta(0.0))
    tprev = Ref(0.0); Vprev = Ref(zeros(SVector{4,Float64}))
    cnt = zeros(Int, 4)                               # slew, volt, current, ticks
    cq = b0 .- b1 .* a0                               # Q(s) = b1 + cq / (s + a0)
    phi_q = exp.(.-a0 .* p.dt_mix); gam_q = (1 .- phi_q) ./ a0
    phi_l = exp.(.-d ./ m .* p.dt_mix); gam_l = (1 .- phi_l) ./ d      # L(s) = 1 / (m s + d)
    yl = Ref(zeros(SVector{3,Float64})); ylog = SVector{3,Float64}[]   # L*Q*delta at each tick
    drlog = SVector{3,Float64}[]                                       # command change at each tick
    function tick!(integ)
        t = integ.t; dt = t - tprev[]
        if q_exact
            e = delta(t)
            wq = cq .* xq[] .+ b1 .* e                 # Q output, held over [t, t + dt_mix]
            Mnow[] = M_tot(t) .+ wq
            push!(ylog, yl[])
            yl[] = phi_l .* yl[] .+ gam_l .* wq
            xq[] = phi_q .* xq[] .+ gam_q .* e
        elseif dt > 0
            e = delta(t)
            xq[] = xq[] .+ dt .* (.-a0 .* xq[] .+ e)
            Mnow[] = M_tot(t) .+ (b0 .- b1 .* a0) .* xq[] .+ b1 .* e
        end
        tprev[] = t; cnt[4] += 1
        u = integ.u
        om = SVector(u[9], u[10], u[11], u[12])
        # vref given: the Coriolis cancellation follows the replayed velocity instead of staying as recorded
        Mcmd = vref === nothing ? Mnow[] :
               Mnow[] .+ cancel_wrench(p, SVector(u[1], u[2], u[3])) .- cancel_wrench(p, vref(t))
        if follow !== nothing
            vc, ar, psi_r, w_r = follow(t)
            dpsi = u[4] - psi_r
            vcn = rot_cmd(vc, dpsi)
            Mcmd = Mcmd .+ command_wrench(p, vcn, rot_cmd(ar, dpsi), u[3]) .- command_wrench(p, vc, ar, w_r)
            push!(drlog, vcn .- vc)
        end
        Vdes = motor_inverse_nd(p, W2T * Mcmd, om)
        dmax = p.slew * dt
        V = dt > 0 ? Vprev[] .+ clamp.(Vdes .- Vprev[], -dmax, dmax) : Vdes
        inp.V = V
        maximum(abs.(V)) > 0.98 && (cnt[2] += 1)
        maximum(abs.(p.tau_V .* V .- p.beta_m .* om)) > 0.98 * p.tau_i && (cnt[3] += 1)
        (dt > 0 && maximum(abs.(V .- Vprev[])) > 0.98 * dmax) && (cnt[1] += 1)
        Vprev[] = V
        return nothing
    end
    cb = PeriodicCallback(tick!, p.dt_mix; initial_affect = true, save_positions = (false, false))
    prob = ODEProblem(plant_rhs_nd!, copy(x0), (0.0, W), inp)
    sol = solve(prob, FBDF(); reltol = reltol, abstol = abstol, saveat = saveat, callback = cb,
                dtmax = p.dt_mix, maxiters = 10_000_000, save_idxs = [1, 2, 3])
    SciMLBase_success(sol) && length(sol.u) == length(saveat) || error("replay failed: $(sol.retcode)")
    V = Matrix{Float64}(undef, 3, length(saveat))
    @inbounds for j in eachindex(saveat)
        V[:, j] .= sol.u[j]
    end
    lin = zeros(3, length(saveat))
    if q_exact
        push!(ylog, yl[])                             # value one period after the last tick
        @inbounds for j in eachindex(saveat)
            lin[:, j] .= ylog[2j-1]
        end
    end
    dr = zeros(3, length(saveat))
    if follow !== nothing
        @inbounds for j in eachindex(saveat)
            dr[:, j] .= drlog[min(2j - 1, length(drlog))]
        end
    end
    return V, (nslew = cnt[1], nvolt = cnt[2], ncurr = cnt[3], ntick = cnt[4]), lin, dr
end

function lowpass(sig::Vector{Float64}, lam::Float64, dt::Float64)
    a = dt / (lam + dt); out = similar(sig); y = 0.0
    for n in eachindex(sig)
        y += a * (sig[n] - y); out[n] = y
    end
    return out
end

"""
Total applied wrench M_tot (feedforward + feedback, as realised at the motors) for samples i0:i1. simulate_nd logs at t_j the voltage that was applied over the PREVIOUS
period; the command issued at t_j (held over [t_j, t_j+1]) is therefore rec.Vstar[:, j+1], computed from omega(t_j).
`ff_align = false` reproduces the earlier construction (voltage lagging by one mixer period), used for all results
produced before 2026-12-07.
"""
function recorded_wrench(p::NDParams, rec, i0::Int, i1::Int, ff_align::Bool)
    n = size(rec.Vstar, 2); k = ff_align ? 1 : 0
    return [T2W * motor_torque_nd(p, SVector{4}(view(rec.Vstar, :, min(j + k, n))), SVector{4}(view(rec.state, 9:12, j)))
            for j in i0:i1]
end

"""
    gamma_hat_nd(p, rec, lam, t0star, Wstar, V0w_star; reltol, abstol)

rec: RunRecord from simulate_nd (logged at the mixer rate). V0w* is floored at 0.05 m/s / V.
`psign` flips probe channels
(180 deg body rotation = (-1,-1,1)). Returns (ghat, glin, fid, ride0, nrej, nprobe, ibest). A probe that increases actuator riding by
more than 2 % of ticks over the unprobed replay is rejected.
"""
function gamma_hat_nd(p::NDParams, rec, lam::SVector{3}, t0star, Wstar, V0w_star;
                      reltol = 1e-9, abstol = abstol_nd(), probes = PROBES,
                      psign::SVector{3,Float64} = SVector(1.0, 1.0, 1.0), ff_align::Bool = true, q_exact::Bool = true,
                      cancel::Bool = true, follow_cmd::Bool = cancel)
    V0 = max(V0w_star, 0.05 / p.scales.V)
    i0 = searchsortedfirst(rec.t, t0star - 1e-9 * p.dt_mix)
    i1 = searchsortedlast(rec.t, t0star + Wstar + 1e-9 * p.dt_mix)
    nanres = (ghat = NaN, glin = NaN, fid = NaN, ride0 = NaN, nrej = 0, nprobe = 0, ibest = 0)
    i1 - i0 < 100 && return nanres
    tw = rec.t[i0:i1] .- rec.t[i0]
    M_tot = Interp(tw, recorded_wrench(p, rec, i0, i1, ff_align))
    x0 = rec.state[:, i0]
    vref = cancel ? Interp(tw, [SVector(rec.state[1, j], rec.state[2, j], rec.state[3, j]) for j in i0:i1]) : nothing
    follow, cmd0 = nothing, nothing
    if follow_cmd
        isempty(rec.diag.t) && error("follow_cmd needs a closed-loop record")
        follow = let t0 = rec.t[i0]
            function (t)
                j = clamp(i0 + round(Int, t / p.dt_mix), i0, i1)
                vc, ar = recorded_command(rec, t0 + t, p.dt_mix)
                return (vc, ar, rec.state[4, j], rec.state[3, j])
            end
        end
        cmd0 = recorded_command(rec, rec.t[i0], p.dt_mix)[1]
    end
    W = min(Wstar, tw[end])
    dt_rep = 2 * p.dt_mix                              # 500 Hz comparison grid
    saveat = collect(0.0:dt_rep:W)
    z3 = zeros(SVector{3,Float64})
    V0r, st0, _, dr0 = replay(p, lam, x0, M_tot, t -> z3, W, saveat; reltol, abstol, q_exact, vref, follow)
    vrec = reduce(hcat, [rec.state[1:3, i0 + searchsortedlast(tw, tt + 1e-9 * p.dt_mix) - 1] for tt in saveat])
    fid = sqrt(mean((V0r .- vrec) .^ 2)) / max(1e-9 / p.scales.V, sqrt(mean(vrec .^ 2)))
    glin, fstar = gamma_lin_nd(p, x0, SVector{4}(view(rec.Vstar, :, i0)), lam; cancel, cmd = cmd0)
    all_probes = vcat(probes, [Probe(:multisine, [fstar], [0.0], a, ax, true)
                               for a in (0.01, 0.05) for ax in ([1], [2], [3], [1, 2, 3])])
    ride(s) = s.nslew + s.nvolt + s.ncurr
    S = SVector(1.0, 1.0, 1 + p.Lambda)
    best = 0.0; ibest = 0; nrej = 0; nrun = 0; n = length(saveat)
    for pr in all_probes
        sig = let pr = pr
            t -> psign .* probe_signal(p, pr, t, V0)
        end
        Vd, stp, ylin, drd = replay(p, lam, x0, M_tot, sig, W, saveat; reltol, abstol, q_exact, vref, follow)
        nrun += 1
        if ride(stp) > ride(st0) + 0.02 * st0.ntick
            nrej += 1; continue
        end
        dsig = [sig(tt) for tt in saveat]
        num = 0.0; den = 0.0
        for k in 1:3
            d = [dsig[j][k] for j in 1:n]
            lq = q_exact ? ylin[k, :] : lowpass(d, lam[k], dt_rep)
            for j in 1:n
                num += ((Vd[k, j] - V0r[k, j] - (drd[k, j] - dr0[k, j]) - lq[j]) * S[k])^2
                den += (d[j] * S[k])^2
            end
        end
        ratio = sqrt(num / (3n)) / max(1e-15 / p.scales.V, sqrt(den / (3n)))
        ratio > best && (best = ratio; ibest = nrun)
    end
    nrej == nrun && (best = NaN)
    return (ghat = best, glin = glin, fid = fid, ride0 = ride(st0) / st0.ntick, nrej = nrej, nprobe = nrun, ibest = ibest)
end


# ---- rest protocol (REST_GAMMA_SPEC.md) --------------------------------------------------
"Probe amplitudes of the rest protocol, as fractions of the Stribeck speed v_hat."
const REST_AMPS = (0.01, 0.03, 0.1, 0.3, 1.0)

"One amplitude's probe set: 3 bands x 4 axis sets multisine, a step and a chirp, all at amplitude `a`."
function make_rest_probes(a::Float64; seed = 11)
    rng = Random.Xoshiro(seed); probes = Probe[]
    for (f0, f1) in ((0.1, 3.0), (3.0, 10.0), (10.0, 30.0))
        fr = collect(range(f0, f1; length = 10)[1:2:end])
        for axes in ([1], [2], [3], [1, 2, 3])
            push!(probes, Probe(:multisine, fr, 2pi .* rand(rng, length(fr)), a, axes, false))
        end
    end
    push!(probes, Probe(:step, [0.0], [0.0], a, [1, 2, 3], false))
    push!(probes, Probe(:chirp, [0.1, 12.0], [0.0], a, [1, 2, 3], false))
    return probes
end

"""
    gamma_hat_rest_nd(p, rec, lam, t0star, Wstar; amps = REST_AMPS, reltol, abstol)

Rest-window gamma-hat: probe amplitudes are fractions of the Stribeck speed p.v_hat (body speed,
= contact slip speed to first order at rest), swept over `amps`; the fit metric is absolute,
rms(V_replay - V_rec) / v_hat. Same replay, same rejection rule as `gamma_hat_nd`.
Returns (ghat = sup over amps, g_amp = per amplitude, glin, fid_abs, nrej, nprobe,
rej = (slew, volt, curr) counts of rejected probes by the tick count that triggered them).
"""
function gamma_hat_rest_nd(p::NDParams, rec, lam::SVector{3}, t0star, Wstar;
                           amps = REST_AMPS, reltol = 1e-9, abstol = abstol_nd(), ff_align::Bool = true,
                           q_exact::Bool = true, cancel::Bool = true,
                           follow_cmd::Bool = cancel)
    V0 = p.v_hat
    i0 = searchsortedfirst(rec.t, t0star - 1e-9 * p.dt_mix)
    i1 = searchsortedlast(rec.t, t0star + Wstar + 1e-9 * p.dt_mix)
    nanres = (ghat = NaN, g_amp = fill(NaN, length(amps)), glin = NaN, fid_abs = NaN, nrej = 0, nprobe = 0,
              rej = (slew = 0, volt = 0, curr = 0))
    i1 - i0 < 100 && return nanres
    tw = rec.t[i0:i1] .- rec.t[i0]
    M_tot = Interp(tw, recorded_wrench(p, rec, i0, i1, ff_align))
    x0 = rec.state[:, i0]
    vref = cancel ? Interp(tw, [SVector(rec.state[1, j], rec.state[2, j], rec.state[3, j]) for j in i0:i1]) : nothing
    follow, cmd0 = nothing, nothing
    if follow_cmd
        isempty(rec.diag.t) && error("follow_cmd needs a closed-loop record")
        follow = let t0 = rec.t[i0]
            function (t)
                j = clamp(i0 + round(Int, t / p.dt_mix), i0, i1)
                vc, ar = recorded_command(rec, t0 + t, p.dt_mix)
                return (vc, ar, rec.state[4, j], rec.state[3, j])
            end
        end
        cmd0 = recorded_command(rec, rec.t[i0], p.dt_mix)[1]
    end
    W = min(Wstar, tw[end])
    dt_rep = 2 * p.dt_mix
    saveat = collect(0.0:dt_rep:W)
    z3 = zeros(SVector{3,Float64})
    V0r, st0, _, dr0 = replay(p, lam, x0, M_tot, t -> z3, W, saveat; reltol, abstol, q_exact, vref, follow)
    vrec = reduce(hcat, [rec.state[1:3, i0 + searchsortedlast(tw, tt + 1e-9 * p.dt_mix) - 1] for tt in saveat])
    fid_abs = sqrt(mean((V0r .- vrec) .^ 2)) / V0
    glin, fstar = gamma_lin_nd(p, x0, SVector{4}(view(rec.Vstar, :, i0)), lam; cancel, cmd = cmd0)
    ride(s) = s.nslew + s.nvolt + s.ncurr
    S = SVector(1.0, 1.0, 1 + p.Lambda)
    n = length(saveat); nrej = 0; nrun = 0; rs = rv = rc = 0
    g_amp = zeros(length(amps)); nacc = zeros(Int, length(amps))
    for (ia, a) in enumerate(amps)
        probes = vcat(make_rest_probes(a), [Probe(:multisine, [fstar], [0.0], a, ax, true) for ax in ([1], [2], [3], [1, 2, 3])])
        for pr in probes
            sig = let pr = pr
                t -> probe_signal(p, pr, t, V0)
            end
            Vd, stp, ylin, drd = replay(p, lam, x0, M_tot, sig, W, saveat; reltol, abstol, q_exact, vref, follow)
            nrun += 1
            if ride(stp) > ride(st0) + 0.02 * st0.ntick
                nrej += 1
                rs += stp.nslew > st0.nslew; rv += stp.nvolt > st0.nvolt; rc += stp.ncurr > st0.ncurr
                continue
            end
            dsig = [sig(tt) for tt in saveat]
            num = 0.0; den = 0.0
            for k in 1:3
                d = [dsig[j][k] for j in 1:n]
                lq = q_exact ? ylin[k, :] : lowpass(d, lam[k], dt_rep)
                for j in 1:n
                    num += ((Vd[k, j] - V0r[k, j] - (drd[k, j] - dr0[k, j]) - lq[j]) * S[k])^2
                    den += (d[j] * S[k])^2
                end
            end
            g_amp[ia] = max(g_amp[ia], sqrt(num / (3n)) / max(1e-15 / p.scales.V, sqrt(den / (3n))))
            nacc[ia] += 1
        end
    end
    for ia in eachindex(amps); nacc[ia] == 0 && (g_amp[ia] = NaN); end
    ghat = all(isnan, g_amp) ? NaN : maximum(filter(!isnan, g_amp))
    return (ghat = ghat, g_amp = g_amp, glin = glin, fid_abs = fid_abs, nrej = nrej, nprobe = nrun,
            rej = (slew = rs, volt = rv, curr = rc))
end
