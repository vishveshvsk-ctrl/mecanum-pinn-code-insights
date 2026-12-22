# =============================================================================
# nd_sim/src/controller.jl — PIDCT_ND: archived PID-CT cascade in ND form
#
# Port of NonDimensionalAnalysis/lib/controllers_v2.jl
# (pose_outer_loop_v2 + pid_wrench! (V2, feedforward) + hybrid_ctrl/mixer.jl)
# and the four-wheel governor (_vcmd_limits_4w), rescaled to ND:
#   lam*_k = lam_k / t_x (archived seconds values kept, brief §4)
#   IMC pole cancellation Ki*/Kp* = d_eff*/m_eff* = t_x/tau_open  (unchanged)
#   pose correction gains carry the 1/Gamma position-scale factor
# Design model m_eff*/d_eff* from NDParams for the set's own case-2 damping.
# Rates: controller and mixer periods in t* = (1/rate_hz)/t_x, matching the
# legacy scheduler (f_pid = f_mix = 1000 Hz).
# =============================================================================

@inline _wrap_angle(a) = atan(sin(a), cos(a))   # EstimatorMod._wrap_angle (estimators.jl:52)

@inline smooth_sat_nd(m, L, n=4) = m / (1 + (m / L)^(2n))^(1 / (2n))

"Inverse of motor_torque_nd: desired wheel torque -> ND voltage (legacy plant.jl:66)."
@inline function motor_torque_inverse_nd(p::NDParams, tau_star, om_star)
    tau_wheel = tau_star * p.TqW_ref
    om = om_star * p.W_ref
    wm = p.motor.G * om
    i_des = (tau_wheel / (p.motor.G * p.motor.eta) + p.motor.tau_f * _smoothsign(wm)) / p.motor.Kt
    i_cl = clamp(i_des, -p.motor.i_max, p.motor.i_max)
    V = p.motor.Ra * i_cl + p.motor.Kb * wm
    return clamp(V / p.motor.V_max, -1.0, 1.0)
end

mutable struct PIDCT_ND
    lam_star::SVector{3,Float64}
    N::Float64
    feedforward::Bool
    Kp::SVector{3,Float64}
    Ki::SVector{3,Float64}
    Kp_pos::SVector{3,Float64}
    I_max::SVector{3,Float64}
    vcmd_clamp::SVector{3,Float64}
    use_rate_limit::Bool
    dt_ctl_star::Float64                 # controller period in t*
    I_pid::MVector{3,Float64}
    # mixer state
    v_cmd_prev::MVector{4,Float64}
    dt_mix_star::Float64                 # mixer period in t*
    # diagnostics
    log_diag::Bool
    gamma_log::Vector{Float64}
    guard_hit_log::Vector{Bool}
    i_sat_log::Vector{Bool}
    vcmd_log::Vector{SVector{3,Float64}}
    W_log::Vector{SVector{3,Float64}}
end

"""
    PIDCT_ND(p::NDParams, tuning::Dict) -> PIDCT_ND

`tuning` carries the archived dimensional lambda (s), N and feedforward flag
(nd_sim/data/pid_tuning.json). Gains from the ND design model; anti-windup
bound from imax_from_measured (p95 4.778 N m/wheel, CT, controllers_v2.jl:257);
vcmd_clamp = (2 v_nl, 2 v_nl, 2 v_nl/h)/V_ref as overridden in s3_closed_loop.jl:69.
"""
function PIDCT_ND(p::NDParams, tuning)
    lam = SVector(parse(Float64, string(tuning["lam_inner_x"])),
                  parse(Float64, string(tuning["lam_inner_y"])),
                  parse(Float64, string(tuning["lam_inner_psi"])))
    lam_star = lam ./ p.t_x
    N = parse(Float64, string(tuning["N"]))
    ff = tuning["feedforward"] in (true, "true")
    Kp = p.m_eff_star ./ lam_star
    Ki = p.d_eff_star ./ lam_star
    Kp_pos = 1.0 ./ (N .* lam_star)
    # anti-windup: c = p95/alloc_const, budget = c .* alloc_ratio, I_max = budget/Ki
    cap = p.m_eff_star .* p.a_cap_star            # ND capability wrench
    alloc_ratio = cap ./ cap[1]
    alloc_const = 0.25 * (alloc_ratio[1] + alloc_ratio[2] + alloc_ratio[3])
    p95 = 4.778                                    # N m per wheel (CT), controllers_v2.jl:257
    c = (p95 / p.TqW_ref) / alloc_const            # p95 in ND wheel-torque units
    I_max = (c .* alloc_ratio) ./ Ki
    vcmd_clamp = SVector(2 * p.v_hat_nl, 2 * p.v_hat_nl, 2 * p.v_hat_nl)
    return PIDCT_ND(lam_star, N, ff, Kp, Ki, Kp_pos, I_max, vcmd_clamp, true,
                    1e-3 / p.t_x,                    # dt_ctl_star
                    MVector(0.0, 0.0, 0.0),          # I_pid
                    MVector(0.0, 0.0, 0.0, 0.0),     # v_cmd_prev
                    1e-3 / p.t_x,                    # dt_mix_star
                    true,
                    Float64[], Bool[], Bool[], SVector{3,Float64}[], SVector{3,Float64}[])
end

"""
    step!(c::PIDCT_ND, p::NDParams, xstar::AbstractVector, ref, tstar)
    -> (Vstar::SVector{4}, g::Float64, guard::Bool, vcmd::SVector{3})

One full controller tick on the oracle state `xstar` (30-state ND): pose outer
loop with the four-wheel governor, inner IMC-PI with computed-torque
feedforward, mixer (allocation + torque saturation + motor inversion + slew).
`ref` is an NDRef (see refs.jl). Returns the ND wheel voltage to apply.
"""
function step!(c::PIDCT_ND, p::NDParams, xstar::AbstractVector, ref, tstar::Float64)
    psi = xstar[4]
    psr = ref.psi(tstar)
    d = psi - psr
    cd, sd = cos(d), sin(d)

    # ---- pose outer loop (pose_outer_loop_v2) ----
    e_xo = xstar[17] - ref.xw(tstar)
    e_yo = xstar[18] - ref.yw(tstar)
    e_x = e_xo * cos(psi) + e_yo * sin(psi)
    e_y = -e_xo * sin(psi) + e_yo * cos(psi)
    e_psi = _wrap_angle(d)
    e_body = SVector(e_x, e_y, e_psi)

    # feedforward rotated from the reference heading to the current heading
    V_ff = SVector(cd * ref.Vx(tstar) + sd * ref.Vy(tstar),
                   -sd * ref.Vx(tstar) + cd * ref.Vy(tstar),
                   ref.Om(tstar))
    a_ref = SVector(cd * ref.dVx(tstar) + sd * ref.dVy(tstar),
                    -sd * ref.dVx(tstar) + cd * ref.dVy(tstar),
                    ref.al(tstar))

    correction = -(c.Kp_pos ./ p.Gamma) .* e_body
    a_corr = correction ./ c.lam_star

    V_cmd, g, guard = if c.use_rate_limit
        vcmd_limits_4w_nd(p, xstar[1], xstar[2], xstar[3], a_corr, V_ff, correction)
    else
        (V_ff .+ correction, 1.0, false)
    end
    V_cmd = clamp.(V_cmd, .-c.vcmd_clamp, c.vcmd_clamp)
    c.log_diag && (push!(c.gamma_log, g); push!(c.guard_hit_log, guard))

    # ---- inner IMC-PI with CT feedforward (pid_wrench! V2) ----
    e = SVector(xstar[1] - V_cmd[1], xstar[2] - V_cmd[2], xstar[3] - V_cmd[3])
    dt = c.dt_ctl_star
    I_new = clamp.(c.I_pid .+ dt .* e, .-c.I_max, c.I_max)
    c.log_diag && push!(c.i_sat_log, any(abs.(I_new) .>= abs.(c.I_max) .- 1e-9))
    c.I_pid .= I_new
    fb = -(c.Kp .* e .+ c.Ki .* c.I_pid)

    Om_hat = xstar[3]; Vx_hat = xstar[1]; Vy_hat = xstar[2]
    if c.feedforward
        a_cmd = SVector(a_ref[1] + p.Gamma * Om_hat * V_cmd[2],
                        a_ref[2] - p.Gamma * Om_hat * V_cmd[1],
                        a_ref[3])
        coriolis_x = -p.mu * (p.Gamma * Om_hat * Vy_hat + p.r_m * p.eps_X * p.Gamma * Om_hat^2)
        coriolis_y = p.mu * (p.Gamma * Om_hat * Vx_hat - p.r_m * p.eps_Y * p.Lambda * p.Gamma * Om_hat^2)
        com_alpha_x = -p.mu * p.r_m * p.eps_Y * p.Lambda * a_cmd[3]
        com_alpha_y = p.mu * p.r_m * p.eps_X * a_cmd[3]
        com_cross_psi = p.mu * (-p.r_m * p.eps_Y * p.lambda_l * (a_cmd[1] - p.Gamma * Om_hat * Vy_hat) +
                                p.r_m * p.eps_X * p.lambda_h * (a_cmd[2] + p.Gamma * Om_hat * Vx_hat))
        W = SVector(
            p.m_eff_star[1] * a_cmd[1] + p.d_eff_star[1] * V_cmd[1] + coriolis_x + com_alpha_x,
            p.m_eff_star[2] * a_cmd[2] + p.d_eff_star[2] * V_cmd[2] + coriolis_y + com_alpha_y,
            p.m_eff_star[3] * a_cmd[3] + p.d_eff_star[3] * V_cmd[3] + com_cross_psi) .+ fb
    else
        W = fb
    end
    c.log_diag && push!(c.W_log, W)

    # ---- mixer (hybrid_ctrl/mixer.jl): allocation, torque sat, inversion, slew ----
    tau = SVector(0.25 * (W[1] - W[2] - W[3]),
                  0.25 * (W[1] + W[2] + W[3]),
                  0.25 * (W[1] + W[2] - W[3]),
                  0.25 * (W[1] - W[2] + W[3]))
    tau_max_star = p.Max_torque / p.TqW_ref
    tau_sat = smooth_sat_nd.(tau, tau_max_star, 4)
    om_w = SVector(xstar[9], xstar[10], xstar[11], xstar[12])
    V_des = SVector{4}(motor_torque_inverse_nd(p, tau_sat[i], om_w[i]) for i in 1:4)
    slew = p.slew_hat * c.dt_mix_star
    V4 = SVector{4}(c.v_cmd_prev[i] + clamp(V_des[i] - c.v_cmd_prev[i], -slew, slew) for i in 1:4)
    c.v_cmd_prev .= V4
    c.log_diag && push!(c.vcmd_log, V_cmd)
    return (Vstar = V4, g = g, guard = guard, vcmd = V_cmd)
end
