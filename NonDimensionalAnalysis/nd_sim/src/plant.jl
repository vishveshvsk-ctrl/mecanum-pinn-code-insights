# =============================================================================
# nd_sim/src/plant.jl — plant_rhs_nd!: 30-state ND LuGre--Adamov mecanum plant
#
# Equations: nd_analysis.tex §§2-8 at V0 = V_ref (Pi_t = 1, Pi_c = Pi_om =
# Gamma, nu = 1). Coefficients all come from NDParams. Each ND expression is
# the rescaling of a legacy line, cited inline.
#
# Quirk flags (brief §4):
#   fix_roller_sign : roller balance uses +kappa_s*Chat*Mz* (virtual-power
#                     consistent with omegaz); legacy PlantMod.plant_rhs! uses
#                     -kappa_s*Chat*Mz*  (hybrid_ctrl/plant.jl:169).
#   fix_yaw_arm     : RETAINED FOR SCHEMA. The voltage-input legacy plant
#                     already uses the p_y + DY arm (hybrid_ctrl/plant.jl:159);
#                     only run_one.jl:716 uses p_y. The ND plant always uses
#                     p_y + DY, so toggling this flag does not change the RHS
#                     (asserted in validation v_a). See VALIDATION.md.
# =============================================================================

# Smooth sawtooth — tanh-peak version, run_one.jl:212-218 (TANH_K = 60).
# theta is dimensionless (rad); identical formula.
@inline sawtooth_nd(theta) = atan(60.0 * sin(12 * theta), 60.0 * cos(12 * theta) + 1) / 12

@inline _smoothsign(x, k=200.0) = tanh(k * x)

"ND quasi-static DC-motor map, tex motor paragraph; legacy hybrid_ctrl/plant.jl:53."
@inline function motor_torque_nd(p::NDParams, Vstar, omstar)
    imax_v = p.motor.i_max * p.motor.Ra / p.motor.V_max   # current limit in voltage units
    # tanh(200 * omega_m) with omega_m = G * omstar * W_ref (physical rad/s)
    return p.tau_hat_V * clamp(Vstar - p.kbemf * omstar, -imax_v, imax_v) -
           p.tau_hat_f * tanh(200.0 * p.motor.G * p.W_ref * omstar)
end

"""
    roller_levers_nd(p, i, tt) -> (Ahat, Bhat, Chat, dy_arm)

ND lever arms of the roller balance and contact kinematics, tex §5/§8:
  Ahat   = sin(delta) (1 - rho_a/cos tt)/(1 - rho_a)
  Bhat   = -cos(delta) (cos tt - rho_a)/(1 - rho_a)
  Chat   = sin tt cos(delta)
  dy_arm = DY/h = rho rho_a tan(delta) tan tt
"""
@inline function roller_levers_nd(p::NDParams, i, tt)
    sd = sin(p.delta[i]); cd = cos(p.delta[i])
    den = 1 - p.rho_a
    ct = cos(tt)
    return (sd * (1 - p.rho_a / ct) / den,
            -cd * (ct - p.rho_a) / den,
            sin(tt) * cd,
            p.rho * p.rho_a * sd / cd * sin(tt) / ct)
end

"""
    contact_forces_nd(p, Vx, Vy, Om, om, gdot, Ahat, Bhat, Chat, dy_arm, zhx, zhy, zhs, i)
    -> (Fx*, Fy*, Mz*, dzhx, dzhy, dzhs, Vpx*, Vpy*, omz*)

Per-wheel dynamic LuGre (Adamov coupling on, Mindlin f_sl, eps_reg), ND form of
run_one.jl `lugre_dyn_rates` + hybrid_ctrl/plant.jl contact kinematics
(lines 127-141). Sliding speeds and Stribeck shapes per tex §7.
"""
@inline function contact_forces_nd(p::NDParams, Vx, Vy, Om, om, gdot,
                                   Ahat, Bhat, Chat, dy_arm,
                                   zhx, zhy, zhs, i)
    # contact-slip kinematics, tex §8 (nu = 1)
    Vpx = Vx - (p.Lambda * p.s_y[i] + dy_arm) * Om - om - Ahat * gdot
    Vpy = Vy + p.s_x[i] * Om - Bhat * gdot
    omz = p.rho * (1 - p.rho_a) * Om + Chat * gdot

    er = p.lugre.eps_reg / p.V_ref            # eps_reg in ND translational-velocity units
    er_s = p.lugre.eps_reg / p.G_ref          # legacy adds eps_reg [m/s] to omega_z [rad/s]
    Vp = sqrt(Vpx^2 + Vpy^2 + er^2)
    awz = sqrt(omz^2 + er_s^2)

    c_t = (8 / (3π)) * awz * p.kappa_chi      # spin->translation coupling (ND)
    znorm = sqrt(zhx^2 + zhy^2 + 1e-18)
    sfrac = clamp(znorm / p.r_s, 0.0, 1.0)    # Mindlin f_sl, run_one.jl:304-309
    b = max(1 - sfrac, 1e-9)
    fsl = 1 - b^(2 / 3)
    s_t = fsl * c_t + Vp
    s_s = (16 / (3π)) * awz * p.kappa_chi + 5 * Vp

    g_t = 1 + (p.r_s - 1) * exp(-(s_t / p.v_hat)^2)   # Stribeck shape (mu-free), tex §7
    g_s = 1 + (p.r_s - 1) * exp(-(s_s / p.w_hat)^2)

    # bristle rates, tex eq (bristlend/bristlesnd)
    dzhx = (Vpx - (s_t / g_t) * zhx) / p.Pi_b
    dzhy = (Vpy - (s_t / g_t) * zhy) / p.Pi_b
    dzhs = (p.kappa_chi * omz - (s_s / g_s) * zhs) / (p.kappa_sigma * p.Pi_b)

    # friction laws with micro-damping, tex §8
    Ns = p.N_star[i]
    Fx = -p.mu * Ns * (zhx + p.Pi_sigma * (Vpx - (s_t / g_t) * zhx))
    Fy = -p.mu * Ns * (zhy + p.Pi_sigma * (Vpy - (s_t / g_t) * zhy))
    Mz = -p.mu * Ns * p.lambda_h * p.chi_hat *
         (zhs + p.Pi_sigma_s * (p.kappa_chi * omz - (s_s / g_s) * zhs))
    return Fx, Fy, Mz, dzhx, dzhy, dzhs, Vpx, Vpy, omz
end

"""
    plant_rhs_nd!(du, u, inp, tstar)

ND derivative of the 30-state vector w.r.t. t* = t/t_x. `inp::NDPlantInput`
carries the NDParams and the current ND wheel voltages V*[4] (ZOH per mixer
tick), exactly as `bus.v_cmd` does in legacy PlantMod.plant_rhs!.
"""
function plant_rhs_nd!(du::AbstractVector, u::AbstractVector, inp::NDPlantInput{<:NDParams}, tstar::Float64)::Nothing
    p = inp.p
    Vx = u[1]; Vy = u[2]; Om = u[3]; psi = u[4]
    ti = SVector(u[5], u[6], u[7], u[8])
    wi = SVector(u[9], u[10], u[11], u[12])
    gi = SVector(u[13], u[14], u[15], u[16])
    zhx = SVector(u[19], u[20], u[21], u[22])
    zhy = SVector(u[23], u[24], u[25], u[26])
    zhs = SVector(u[27], u[28], u[29], u[30])

    # ---- per-wheel levers + contact (tex §5,7,8; legacy plant.jl:127-147) ----
    Td = promote_type(Float64, typeof(Vx), typeof(Om), eltype(u))
    Fx = MVector{4,Td}(undef); Fy = MVector{4,Td}(undef)
    Mz = MVector{4,Td}(undef)
    dzx = MVector{4,Td}(undef); dzy = MVector{4,Td}(undef)
    dzs = MVector{4,Td}(undef)
    Ah = MVector{4,Td}(undef); Bh = MVector{4,Td}(undef)
    Ch = MVector{4,Td}(undef); Dy = MVector{4,Td}(undef)
    tt_i = MVector{4,Td}(undef)
    @inbounds for i in 1:4
        tt = sawtooth_nd(ti[i])
        tt_i[i] = tt
        Ah[i], Bh[i], Ch[i], Dy[i] = roller_levers_nd(p, i, tt)
        Fx[i], Fy[i], Mz[i], dzx[i], dzy[i], dzs[i], _, _, _ =
            contact_forces_nd(p, Vx, Vy, Om, wi[i], gi[i], Ah[i], Bh[i], Ch[i], Dy[i],
                              zhx[i], zhy[i], zhs[i], i)
    end

    # ---- actuator: ND motor map (tex §4; legacy plant.jl:53,156) ----
    tau_sat = SVector{4}(motor_torque_nd(p, inp.Vstar[i], wi[i]) for i in 1:4)

    # ---- body balances (tex eqs xnd/ynd/yawnd; legacy plant.jl:159-163) ----
    yaw_arm = sum(p.lambda_h * p.s_x[i] * Fy[i] -
                  (p.lambda_l * p.s_y[i] + p.lambda_h * Dy[i]) * Fx[i] + Mz[i] for i in 1:4)
    RHS0 = sum(Fx[i] for i in 1:4) + p.mu * (p.Gamma * Om * Vy + p.r_m * p.eps_X * p.Gamma * Om^2)
    RHS1 = sum(Fy[i] for i in 1:4) + p.mu * (-p.Gamma * Om * Vx + p.r_m * p.eps_Y * p.Lambda * p.Gamma * Om^2)
    RHS2 = yaw_arm - p.mu * p.r_m * p.Gamma * Om * (p.lambda_h * p.eps_X * Vx + p.lambda_l * p.eps_Y * Vy)
    dv = p.M_nd_inv * SVector(RHS0, RHS1, RHS2) ./ p.mu

    # ---- wheel spin (tex eq wheelnd; legacy plant.jl:165) ----
    dwi = SVector{4}((tau_sat[i] - Fx[i] - p.mu * p.beta1 * wi[i]) / (p.mu * p.j_w) for i in 1:4)

    # ---- roller spin (tex eq rollernd; legacy plant.jl:166-169, quirk flag) ----
    sgn_mz = p.fix_roller_sign ? 1.0 : -1.0
    dgi = SVector{4}((
        -p.mu * p.beta2 * gi[i]
        - Ah[i] * Fx[i]
        - Bh[i] * Fy[i]
        + sgn_mz * p.kappa_s * Ch[i] * Mz[i]
        ) / (p.mu * p.j_r) for i in 1:4)

    du[1] = dv[1]; du[2] = dv[2]; du[3] = dv[3]
    du[4] = p.Gamma * Om                                     # d(psi)/dt*
    @inbounds for i in 1:4
        du[4 + i] = (p.Gamma / p.rho) * wi[i]                # d(theta)/dt* = t_x omega
        du[8 + i] = dwi[i]
        du[12 + i] = dgi[i]
    end
    du[17] = p.Gamma * (Vx * cos(psi) - Vy * sin(psi))
    du[18] = p.Gamma * (Vx * sin(psi) + Vy * cos(psi))
    @inbounds for i in 1:4
        du[18 + i] = dzx[i]
        du[22 + i] = dzy[i]
        du[26 + i] = dzs[i]
    end
    return nothing
end
