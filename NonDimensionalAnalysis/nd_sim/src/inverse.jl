# =============================================================================
# nd_sim/src/inverse.jl — inverse_util_nd: no-slip rigid inverse dynamics
#
# ND form of s_series/s1_utilisation.jl `utilisation`/`util_max` (four-wheel,
# COM-dependent N_i, drag-relocation terms), used by the calibration, the
# a-priori features and the governor (via `demand_b_nd` + `vcmd_limits_4w_nd`).
#
# Scaling (V0 = V_ref, Pi_t = 1): with a* = a t_x/V_ref (alpha* = alpha t_x/Om_ref)
#   b_x* = mu a_x* - mu r_m eps_Y Lambda al* - Gamma Om Vy* - r_m eps_X Gamma Om^2
#   b_y* = mu a_y* + mu r_m eps_X al* + Gamma Om Vx* - r_m eps_Y Lambda Gamma Om^2
#          - Phi_y* Vy*
#   b_O* = mu iota(1+Lambda) al* + mu r_m lambda_h eps_X a_y* - mu r_m lambda_l eps_Y a_x*
#          + r_m Gamma Om (lambda_h eps_X Vx* + lambda_l eps_Y Vy*) - Phi_psi* Om
# (tex eqs xnd/ynd/yawnd rearranged; the same b the four-wheel governor builds,
# controllers_v2.jl _vcmd_limits_4w.)
# =============================================================================

"""
    demand_b_nd(p, Vx, Vy, Om, ax, ay, al) -> SVector{3}

ND demand vector b* at body velocity v*=(Vx,Vy,Om) and acceleration
a*=(ax,ay,al) (per-axis ND units, d/dt*).
"""
@inline function demand_b_nd(p::NDParams, Vx, Vy, Om, ax, ay, al)
    # every term carries mu (tex eqs xnd/ynd/yawnd rearranged to demand form);
    # the drag-relocation Phi terms are actual forces (no mu).
    bx = p.mu * ax - p.mu * p.r_m * p.eps_Y * p.Lambda * al -
         p.mu * p.Gamma * Om * Vy - p.mu * p.r_m * p.eps_X * p.Gamma * Om^2
    by = p.mu * ay + p.mu * p.r_m * p.eps_X * al +
         p.mu * p.Gamma * Om * Vx - p.mu * p.r_m * p.eps_Y * p.Lambda * p.Gamma * Om^2 -
         p.Phi_y_star * Vy
    # NOTE: the dimensionless Apar (moment arm row in units of h) pairs with
    # the moment row normalized by m_s g h, i.e. the tex b_O* times (1+Lambda).
    bo = (1 + p.Lambda) * (
         p.mu * p.iota * (1 + p.Lambda) * al +
         p.mu * p.r_m * p.lambda_h * p.eps_X * ay -
         p.mu * p.r_m * p.lambda_l * p.eps_Y * ax +
         p.mu * p.r_m * p.Gamma * Om * (p.lambda_h * p.eps_X * Vx + p.lambda_l * p.eps_Y * Vy) -
         p.Phi_psi_star * Om)
    return SVector(bx, by, bo)
end

"""
    wheel_torque_demand_nd(p, Vx, Vy, Om, ax, ay, al, Fpar, Fperp, i)

No-slip wheel-speed kinematics (roller phase 0) + torque demand, ND form of
s1_utilisation.jl:71-75. Returns (om*, omd*, tau*).
"""
@inline function wheel_torque_demand_nd(p::NDParams, Vx, Vy, Om, ax, ay, al,
                                        Fpar, Fperp, i)
    td = tan(p.delta[i])
    # no-slip wheel speed in ND: omega* = (Vx - psidot*py + tan(delta)*(Vy + psidot*px))/R
    # scaled by R/V_ref -> exactly the body-velocity combination (no rho).
    om = Vx - p.Lambda * p.s_y[i] * Om + td * (Vy + p.s_x[i] * Om)
    omd = ax - p.Lambda * p.s_y[i] * al + td * (ay + p.s_x[i] * al)
    Fx = Fpar * cos(p.delta[i]) - Fperp * sin(p.delta[i])
    tau = p.mu * p.j_w * omd + p.mu * p.beta1 * om + Fx
    return om, omd, tau
end

"""
    current_voltage_nd(p, tau_star, om_star) -> (i, V, eta_I, eta_V)

Quasi-static motor map on the torque demand (s1_utilisation.jl:76-80), using the
dimensional motor constants carried in NDParams. Returns current [A], voltage [V]
and the ND utilisations eta_I = |i|/i_max, eta_V = |V|/V_max.
"""
@inline function current_voltage_nd(p::NDParams, tau_star, om_star)
    tau_wheel = tau_star * p.TqW_ref
    om = om_star * p.W_ref
    wm = p.motor.G * om
    i = (tau_wheel / (p.motor.G * p.motor.eta) + p.motor.tau_f * sign(wm)) / p.motor.Kt
    V = p.motor.Ra * i + p.motor.Kb * wm
    return (i = i, V = V, eta_I = abs(i) / p.motor.i_max, eta_V = abs(V) / p.motor.V_max)
end

"""
    inverse_util_nd(p, v, a) -> NamedTuple

No-slip inverse dynamics at body velocity v=(Vx*,Vy*,Om*) and acceleration
a=(dVx*/dt*, dVy*/dt*, al*). Returns
  (eta, eta_f::SVector{4}, eta_V::SVector{4}, eta_I::SVector{4}, binding_wheel, mechanism)
with eta_f the friction-circle utilisation per wheel, eta_V/eta_I the
voltage/current utilisations (back-EMF included), and mechanism in
("friction","voltage","current").
"""
function inverse_util_nd(p::NDParams, v::SVector{3,Float64}, a::SVector{3,Float64})
    Vx, Vy, Om = v
    ax, ay, al = a
    b = demand_b_nd(p, Vx, Vy, Om, ax, ay, al)
    Fpar = p.Apar_pinv * b
    ef = MVector{4,Float64}(undef); eV = MVector{4,Float64}(undef); eI = MVector{4,Float64}(undef)
    @inbounds for i in 1:4
        Fperp = p.kperp_star[i] * (Vy + Om * p.s_x[i])
        ef[i] = hypot(Fpar[i], Fperp) / (p.mu * p.N_star[i])
        om, omd, tau = wheel_torque_demand_nd(p, Vx, Vy, Om, ax, ay, al, Fpar[i], Fperp, i)
        cv = current_voltage_nd(p, tau, om)
        eV[i] = cv.eta_V; eI[i] = cv.eta_I
    end
    mf, mV, mI = maximum(ef), maximum(eV), maximum(eI)
    eta = max(mf, mV, mI)
    mech, wh = mf >= max(mV, mI) ? ("friction", argmax(ef)) :
               mV >= mI ? ("voltage", argmax(eV)) : ("current", argmax(eI))
    return (eta = eta, eta_f = SVector{4}(ef), eta_V = SVector{4}(eV),
            eta_I = SVector{4}(eI), binding_wheel = wh, mechanism = mech)
end

"""
    vcmd_limits_4w_nd(p, Vx, Vy, Om, a_corr, V_ff, correction)
    -> (V_cmd, gamma, guard_hit)

Four-wheel friction-circle governor, ND form of controllers_v2.jl
`_vcmd_limits_4w`: scales ONLY the correction so the binding wheel stays at
<= 0.9 mu N_i*. Safe floor V_ff + gamma=0 + guard_hit when the state alone
exceeds the margined circle.
"""
function vcmd_limits_4w_nd(p::NDParams, Vx, Vy, Om,
                           a_corr::SVector{3,Float64}, V_ff::SVector{3,Float64},
                           correction::SVector{3,Float64})
    Fpar0 = p.Apar_pinv * demand_b_nd(p, Vx, Vy, Om, 0.0, 0.0, 0.0)
    dF = p.Apar_pinv * demand_b_nd(p, Vx, Vy, Om, a_corr[1], a_corr[2], a_corr[3]) .- Fpar0

    gamma = 1.0
    for i in 1:4
        Fperp = p.kperp_star[i] * (Vy + Om * p.s_x[i])
        budget = (0.9 * p.mu * p.N_star[i])^2 - Fperp^2
        if budget < 0.0 || abs(Fpar0[i]) > sqrt(max(budget, 0.0))
            return V_ff, 0.0, true
        end
        target = sqrt(budget)
        gi = if dF[i] == 0.0
            1.0
        elseif dF[i] > 0.0
            (target - Fpar0[i]) / dF[i]
        else
            (-target - Fpar0[i]) / dF[i]
        end
        gamma = min(gamma, clamp(gi, 0.0, 1.0))
    end
    return V_ff .+ gamma .* correction, gamma, gamma < 1.0 - 1e-9
end
