# PID-CT cascade (linear probe controller) in ND form.
# Ported logic: lib/controllers_v2.jl (pose_outer_loop_v2, four-wheel vcmd_limits,
# imc_gains, imax_from_measured, PID v2 inner loop) and hybrid_ctrl/mixer.jl.
#
# ND wrench w = (Wx/(mu ms g R), Wy/(mu ms g R), Wpsi/(mu ms g (h+l))), where the legacy
# task wrench W is in wheel-torque units. Wheel torque: tau* = T_W2 w.

const W2T = SMatrix{4,3,Float64}(0.25 .* [1 -1 -1; 1 1 1; 1 1 -1; 1 -1 1])        # wrench -> wheel
const T2W = SMatrix{3,4,Float64}([1.0 1 1 1; -1 1 1 -1; -1 1 -1 1])               # wheel -> wrench

"Design model of the no-slip reduction: m*_eff, d*_eff per axis."
function design_model(p::NDParams)
    m = SVector(1 + 4p.jw, 1 + 4p.jw, p.iota_aug * (1 + p.Lambda))
    d = SVector(4p.beta1, 4p.beta1 + 8p.beta2, 4p.beta1 * (1 + p.Lambda) + 8p.beta2 * p.lam_h)
    return m, d
end

mutable struct PIDCT_ND{A}
    const lam::SVector{3,Float64}      # lambda* = lambda / t_x
    const m::SVector{3,Float64}
    const d::SVector{3,Float64}
    const Kp::SVector{3,Float64}
    const Ki::SVector{3,Float64}
    const Kp_pos::SVector{3,Float64}
    const I_max::SVector{3,Float64}
    const vclamp::Float64
    const feedforward::Bool
    const alloc::A
    I::SVector{3,Float64}
    W::SVector{3,Float64}              # latest wrench command
    V_prev::SVector{4,Float64}         # mixer slew memory
end

"Controller state with gains from the ND design model; lambda kept in seconds (converted to lambda/t_x)."
function PIDCT_ND(p::NDParams, tuning::AbstractDict)
    lam = SVector(Float64(tuning["lam_inner_x"]), Float64(tuning["lam_inner_y"]),
                  Float64(tuning["lam_inner_psi"])) ./ p.scales.t_x
    N = Float64(tuning["N"]); ff = Bool(tuning["feedforward"])
    m, d = design_model(p)
    Kp = m ./ lam; Ki = d ./ lam
    Kp_pos = 1 ./ (N .* lam .* p.K)                       # position error in units of h
    # anti-windup: p95 per-wheel torque, split on the capability ratio
    cap = m .* p.a_cap
    ratio = cap ./ cap[1]
    c = (ff ? p.p95_ct : p.p95_fb) / (0.25 * sum(ratio))
    I_max = (c .* ratio) ./ Ki
    z3 = zeros(SVector{3,Float64})
    al = alloc_matrices(p)
    return PIDCT_ND{typeof(al)}(lam, m, d, Kp, Ki, Kp_pos, I_max, p.vclamp_vnl * vnl_star(p), ff, al,
                                z3, z3, zeros(SVector{4,Float64}))
end

"""Four-wheel friction-circle governor: scales only the position correction so that the
binding wheel stays at <= safety * N_i. Returns (Vcmd, g, guard_hit)."""
function governor(c::PIDCT_ND, p::NDParams, v, V_ff, corr)
    pinvA, kperp, Phi_y, Phi_psi = c.alloc
    a_corr = corr ./ c.lam
    F0 = pinvA * demand_nd(p, v, SVector(0.0, 0.0, 0.0), Phi_y, Phi_psi)
    dF = pinvA * demand_nd(p, v, a_corr, Phi_y, Phi_psi) .- F0
    g = 1.0
    for i in 1:4
        Fperp = kperp[i] * (v[2] + v[3] * p.sx[i])
        budget = (p.safety * p.N[i])^2 - Fperp^2
        (budget < 0.0 || abs(F0[i]) > sqrt(max(budget, 0.0))) && return V_ff, 0.0, true
        target = sqrt(budget)
        gi = dF[i] == 0.0 ? 1.0 : dF[i] > 0.0 ? (target - F0[i]) / dF[i] : (-target - F0[i]) / dF[i]
        g = min(g, clamp(gi, 0.0, 1.0))
    end
    return V_ff .+ g .* corr, g, g < 1.0 - 1e-9
end

_wrap(a) = atan(sin(a), cos(a))

"""
    step!(c, p, xstar, ref_sample, tstar) -> (g, guard, vcmd, W, aref)

One PID-CT update from the oracle ND state (noise free). Stores the wrench in c.W.
"""
function step!(c::PIDCT_ND, p::NDParams, x, r, tstar)
    v = SVector(x[1], x[2], x[3]); psi = _wrap(x[4])
    s, cs = sincos(psi)
    ex = x[17] - r.x; ey = x[18] - r.y
    e_body = SVector(ex * cs + ey * s, -ex * s + ey * cs, _wrap(psi - r.psi))
    V_ff = SVector(r.vxw * cs + r.vyw * s, -r.vxw * s + r.vyw * cs, r.wz)
    corr = .-c.Kp_pos .* e_body
    Vcmd, g, guard = governor(c, p, v, V_ff, corr)
    Vcmd = clamp.(Vcmd, -c.vclamp, c.vclamp)

    e = v .- Vcmd
    c.I = clamp.(c.I .+ p.dt_pid .* e, .-c.I_max, c.I_max)
    fb = .-(c.Kp .* e .+ c.Ki .* c.I)
    W = fb
    aref = SVector(r.axw * cs + r.ayw * s, -r.axw * s + r.ayw * cs, r.al)   # reference acceleration, body axes
    if c.feedforward
        # inertial -> body-component derivative (rotating-frame term, uses V_cmd)
        ac = SVector(aref[1] + p.K * v[3] * Vcmd[2], aref[2] - p.K * v[3] * Vcmd[1], aref[3])
        rm, L, eX, eY, K = p.r_m, p.Lambda, p.eps_X, p.eps_Y, p.K
        w = v[3]
        cor_x = -K * (w * v[2] + rm * eX * w^2)
        cor_y =  K * (w * v[1] - rm * L * eY * w^2)
        com_x = -rm * L * eY * ac[3]
        com_y =  rm * eX * ac[3]
        com_psi = -rm * p.lam_l * eY * (ac[1] - K * w * v[2]) + rm * p.lam_h * eX * (ac[2] + K * w * v[1])
        Meq = SVector(c.m[1] * ac[1] + c.d[1] * Vcmd[1] + cor_x + com_x,
                      c.m[2] * ac[2] + c.d[2] * Vcmd[2] + cor_y + com_y,
                      c.m[3] * ac[3] + c.d[3] * Vcmd[3] + com_psi)
        W = Meq .+ fb
    end
    c.W = W
    return (g = g, guard = guard, vcmd = Vcmd, W = W, aref = aref)
end

@inline smooth_sat(M, L, n::Int) = M / (1 + (M / L)^(2n))^(1 / (2n))

"Mixer: wrench -> wheel torque (smooth cap) -> ND voltage (motor inverse) -> slew limit. legacy: hybrid_ctrl/mixer.jl"
function mix_step!(c::PIDCT_ND, p::NDParams, om::SVector{4})
    tau = smooth_sat.(W2T * c.W, p.tau_sat, 4)
    V = motor_inverse_nd(p, tau, om)
    dmax = p.slew * p.dt_mix
    V = c.V_prev .+ clamp.(V .- c.V_prev, -dmax, dmax)
    c.V_prev = V
    return V
end
