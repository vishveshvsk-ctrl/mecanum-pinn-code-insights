# Non-dimensional plant. d/dt* of the 30-state ND vector (t* = t/t_x).
# "legacy:" comments name the line of hybrid_ctrl/plant.jl (HP) or run_one.jl (RO) reproduced.

"Parameters plus the current ND wheel voltages V*_i in [-1, 1] (zero-order hold)."
mutable struct PlantInput
    const p::NDParams
    V::SVector{4,Float64}
end
PlantInput(p::NDParams) = PlantInput(p, zeros(SVector{4,Float64}))

# Smoothed sawtooth, period pi/6, range +-pi/12.   legacy: RO sawtooth_tanh, TANH_K = 60
@inline sawtooth(th) = atan(60.0 * sin(12th), 60.0 * cos(12th) + 1) / 12

# ND motor map. tau* = clamp(tauV V* - beta_m w*, +-tau_i) - tau_f tanh(k w*)
# legacy: HP motor_torque
@inline motor_torque_nd(p::NDParams, V::SVector{4}, w::SVector{4}) =
    clamp.(p.tau_V .* V .- p.beta_m .* w, -p.tau_i, p.tau_i) .- p.tau_f .* tanh.(p.k_sign .* w)

# V* = clamp((clamp(tau* + tau_f tanh, +-tau_i) + beta_m w*)/tauV, +-1)
# legacy: HP motor_torque_inverse
@inline function motor_inverse_nd(p::NDParams, tau::SVector{4}, w::SVector{4})
    i = clamp.(tau .+ p.tau_f .* tanh.(p.k_sign .* w), -p.tau_i, p.tau_i)
    return clamp.((i .+ p.beta_m .* w) ./ p.tau_V, -1.0, 1.0)
end

# Stribeck shape (mu factored out): g^ = 1 + (r_s-1) exp(-(s/v^)^2)      legacy: RO stribeck_g
@inline stribeck(s, rs, vs) = 1 + (rs - 1) * exp(-(s / vs)^2)

"""
One dynamic LuGre-Adamov contact (legacy: RO lugre_dyn_rates, coupling = :adamov, Mindlin ramp on).
Returns (fx, fy, mz, dzx, dzy, dzs): f = F/(mu ms g), mz = M_z/(mu ms g (h+l)), bristle d/dt*.
"""
@inline function contact_nd(p::NDParams, N, wz, vx, vy, zx, zy, zs)
    Vp  = sqrt(vx^2 + vy^2 + p.eps_v^2)                    # legacy: Vp (eps_reg on slip speed)
    awz = sqrt(wz^2 + p.eps_w^2)                           # legacy: awz (eps_reg on contact spin)
    ct  = (8 / (3π)) * p.kappa_chi * awz                   # legacy: c_t
    zn  = sqrt(zx^2 + zy^2 + p.eps_z^2)                    # legacy: znorm
    b   = max(1 - clamp(zn / p.r_s, 0.0, 1.0), 1e-9)
    fsl = 1 - cbrt(b)^2                                    # f_sl = 1 - (1 - |z^|/r_s)^(2/3)
    st  = fsl * ct + Vp                                    # s_t*
    ss  = (16 / (3π)) * p.kappa_chi * awz + 5 * Vp         # s_s*
    rx  = vx - st / stribeck(st, p.r_s, p.v_hat) * zx      # Pi_b z^x' = rx
    ry  = vy - st / stribeck(st, p.r_s, p.v_hat) * zy
    rsp = p.kappa_chi * wz - ss / stribeck(ss, p.r_s, p.w_hat) * zs   # kappa_sigma Pi_b z^s' = rsp
    fx = -N * (zx + p.Pi_sig * rx)                         # legacy: Fx = -N(s0 z + s1 zdot)
    fy = -N * (zy + p.Pi_sig * ry)
    mz = -N * p.chi_hat * p.lam_h * (zs + p.Pi_sigs * rsp) # legacy: Mz = -N chi^2 (...)
    return fx, fy, mz, rx / p.Pi_b, ry / p.Pi_b, rsp / p.Pi_bs
end

"Contact kinematics and roller levers of the four wheels."
@inline function kinematics_nd(p::NDParams, v1, v2, wpsi, th::SVector{4}, om::SVector{4}, gm::SVector{4})
    tt = sawtooth.(th); st = sin.(tt); ct = cos.(tt); tn = tan.(tt)
    sd = sin.(p.delta); cd_ = cos.(p.delta); td = tan.(p.delta)
    DY = (p.rho * p.rho_a) .* td .* tn                                  # DY_i / h
    A = sd .* (1 .- p.rho_a ./ ct) ./ (1 - p.rho_a)                     # A^ = A/r_r
    B = .-cd_ .* (ct .- p.rho_a) ./ (1 - p.rho_a)                       # B^
    C = st .* cd_                                                       # C^
    vpx = @. v1 - wpsi * (p.Lambda * p.sy + DY) - om - A * gm           # legacy: HP Vpi_x
    vpy = @. v2 + wpsi * p.sx - B * gm                                  # legacy: HP Vpi_y
    # Contact spin rate (Adamov & Saypulaev 2021): the roller contributes -C gdot. fix_spin_sign = false is the legacy +.
    wz  = p.fix_spin_sign ? (@. wpsi * p.rho * (1 - p.rho_a) - C * gm) :
                            (@. wpsi * p.rho * (1 - p.rho_a) + C * gm)  # legacy: HP wzi
    return vpx, vpy, wz, A, B, C, DY
end

"""
    plant_rhs_nd!(du, u, inp::PlantInput, tstar)

legacy: hybrid_ctrl/plant.jl plant_rhs!
"""
function plant_rhs_nd!(du, u, inp::PlantInput, tstar)
    return _rhs!(du, u, inp.p, inp.V)
end

@inline function _rhs!(du, u, p::NDParams, V::SVector{4,Float64})
    @inbounds begin
        v1, v2, wpsi, psi = u[1], u[2], u[3], u[4]
        th = SVector(u[5], u[6], u[7], u[8])
        om = SVector(u[9], u[10], u[11], u[12])
        gm = SVector(u[13], u[14], u[15], u[16])
        zx = SVector(u[19], u[20], u[21], u[22])
        zy = SVector(u[23], u[24], u[25], u[26])
        zs = SVector(u[27], u[28], u[29], u[30])
    end
    vpx, vpy, wz, A, B, C, DY = kinematics_nd(p, v1, v2, wpsi, th, om, gm)
    c(i) = @inbounds contact_nd(p, p.N[i], wz[i], vpx[i], vpy[i], zx[i], zy[i], zs[i])
    fr = (c(1), c(2), c(3), c(4))
    fx = SVector(fr[1][1], fr[2][1], fr[3][1], fr[4][1])
    fy = SVector(fr[1][2], fr[2][2], fr[3][2], fr[4][2])
    mz = SVector(fr[1][3], fr[2][3], fr[3][3], fr[4][3])

    tau = motor_torque_nd(p, V, om)

    # Body (divided by mu ms g; yaw by mu ms g (h+l)):  M v' = rhs
    arm = p.fix_yaw_arm ? (@. p.lam_l * p.sy + p.lam_h * DY) : p.lam_l .* p.sy      # (p_y [+ DY])/(h+l)
    b1 = sum(fx) + p.K * (wpsi * v2 + p.r_m * p.eps_X * wpsi^2)                     # legacy: HP RHS0
    b2 = sum(fy) - p.K * (wpsi * v1 - p.r_m * p.Lambda * p.eps_Y * wpsi^2)          # legacy: HP RHS1
    b3 = sum(@. p.lam_h * p.sx * fy - arm * fx + mz) -                              # legacy: HP Mz_rolleri
         p.K * p.r_m * wpsi * (p.lam_h * p.eps_X * v1 + p.lam_l * p.eps_Y * v2)     # legacy: HP RHS2
    dv = p.M_inv * SVector(b1, b2, b3)

    # Wheels:  jw w' = tau - fx - beta1 w                                            legacy: HP dwi
    dom = @. (tau - fx - p.beta1 * om) / p.jw
    # Rollers: jr g'' = -beta2 g - A fx - B fy - kappa_s C mz                        legacy: HP dgi
    # (+ C mz only with roller_mz_plus = true, the pre-2026-12-08 setting that paired with the legacy spin sign)
    sgn = p.roller_mz_plus ? 1.0 : -1.0
    r(i) = @inbounds (-p.beta2 * gm[i] - A[i] * fx[i] - B[i] * fy[i] + sgn * p.kappa_s * C[i] * mz[i]) / p.jr
    dgm = SVector(r(1), r(2), r(3), r(4))

    s, c = sincos(psi)
    @inbounds begin
        du[1] = dv[1]; du[2] = dv[2]; du[3] = dv[3]
        du[4] = p.K * wpsi
        for i in 1:4
            du[4+i]  = p.K / p.rho * om[i]           # theta' = Om_wheel t_x w*
            du[8+i]  = dom[i]
            du[12+i] = dgm[i]
            du[18+i] = fr[i][4]
            du[22+i] = fr[i][5]
            du[26+i] = fr[i][6]
        end
        du[17] = p.K * (v1 * c - v2 * s)             # position in units of h
        du[18] = p.K * (v1 * s + v2 * c)
    end
    return nothing
end
