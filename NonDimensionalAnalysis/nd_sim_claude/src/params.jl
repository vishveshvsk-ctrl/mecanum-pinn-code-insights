# NDParams: the single source of truth for every coefficient in the equations.
#
# Reference scales (plant set, independent of the COM offset):
#   t_x = m~ R^2 / (4 p1),  m~ = ms (1 + 4 jw)          time
#   V   = mu g t_x                                       body velocity
#   Om  = V / h                                          yaw rate
#   V/R (wheel), V/r_r (roller, contact spin), h (length)
#   mu ms g (force), mu ms g R (wheel torque), mu ms g r_r (roller), mu ms g (h+l) (yaw moment)
#   mu/sigma0, mu/(chi sigma0_s) (bristles),  V_max (voltage)
#
# Forces and torques are scaled WITH mu (the tex divides by weight only), so mu drops
# out of every equation and similar plant sets have identical NDParams.
# tex symbols: tau_hat = mu * tau (stored reduced); beta1, beta2, beta_m as in the tex.
# With V0 = V: Pi_t = 1, nu = 1, Pi_c = Pi_omega = K = mu g t_x^2 / h.

"Dimensional scales and informational constants. Used only to convert in and out."
Base.@kwdef struct NDScales
    mu::Float64; g::Float64; t_x::Float64; V::Float64; Om::Float64
    h::Float64; l::Float64; R::Float64; r_r::Float64; ms::Float64; m::Float64
    aX::Float64; aY::Float64; Is::Float64; chi::Float64
    sigma0::Float64; sigma0_s::Float64; V_max::Float64; v_str::Float64
    t_y_over_t_x::Float64; t_psi_over_t_x::Float64
    zeta_b::Float64; zeta_bs::Float64; omega_b_hat::Float64
    friction_case::Int
end

struct NDParams
    # tex constants
    r_m::Float64; Lambda::Float64; eps_X::Float64; eps_Y::Float64
    iota::Float64; iota_aug::Float64; jw::Float64; jr::Float64
    rho::Float64; rho_a::Float64; chi_hat::Float64; kappa_chi::Float64; kappa_sigma::Float64
    r_s::Float64; lam_h::Float64; lam_l::Float64; kappa_s::Float64
    # equation coefficients at V = mu g t_x
    K::Float64                       # kinematic group mu g t_x^2 / h
    beta1::Float64; beta2::Float64; beta_m::Float64
    tau_V::Float64; tau_i::Float64; tau_f::Float64      # motor torques / (mu ms g R)
    k_sign::Float64                  # tanh steepness on omega*
    tau_sat::Float64                 # mixer smooth torque cap
    Pi_b::Float64; Pi_bs::Float64    # bristle storage (translation, spin = kappa_sigma Pi_b)
    Pi_sig::Float64; Pi_sigs::Float64
    v_hat::Float64; w_hat::Float64   # Stribeck speeds / V
    eps_v::Float64; eps_w::Float64; eps_z::Float64
    N::SVector{4,Float64}            # static normal loads / (ms g)
    delta::SVector{4,Float64}; sx::SVector{4,Float64}; sy::SVector{4,Float64}
    n_r::Int
    M::SMatrix{3,3,Float64,9}; M_inv::SMatrix{3,3,Float64,9}
    # actuator and controller rates
    slew::Float64                    # dV_max t_x / V_max
    dt_mix::Float64; dt_pid::Float64 # controller periods in t*
    t_x_s::Float64                   # seconds per t* unit, ONLY to convert physical-time conventions (probe bands, windows)
    # controller design constants
    a_cap::SVector{3,Float64}        # a/(mu g), yaw h*alpha/(mu g)
    safety::Float64; p95_ct::Float64; p95_fb::Float64; vclamp_vnl::Float64
    # quirk flags
    fix_spin_sign::Bool; roller_mz_plus::Bool; fix_yaw_arm::Bool
    scales::NDScales
end

load_base(path::AbstractString = joinpath(@__DIR__, "..", "data", "base.toml")) = TOML.parsefile(path)
load_tuning(path::AbstractString = joinpath(@__DIR__, "..", "data", "pid_tuning.json")) = JSON.parsefile(path)

"""
    NDParams(base; mu, friction_case, aX, aY, fix_spin_sign=true, roller_mz_plus=false, fix_yaw_arm=true)

All ND coefficients of one plant set. Is follows the parallel-axis theorem with I_G fixed.
Friction case only selects the viscous coefficients; Adamov coupling is always on.

`fix_yaw_arm=true`  : yaw moment arm p_y + DY (consistent with the contact velocity).
                      The legacy voltage plant (hybrid_ctrl/plant.jl) already does this,
                      so "legacy mode" for validation is fix_spin_sign=false, roller_mz_plus=false, fix_yaw_arm=true.
`fix_yaw_arm=false` : arm p_y (the run_one.jl quirk).
`fix_spin_sign=true`: contact spin rate wz = psidot - C gdot, matching the source paper and the -C mz roller term.
`roller_mz_plus`    : +C mz in the roller balance. Results before 2026-12-08 (v3, *_aligned) used
                      fix_spin_sign=false, roller_mz_plus=true.
"""
function NDParams(base::AbstractDict; mu::Float64, friction_case::Int,
                  aX::Float64 = base["platform"]["com_offset"]["aX"],
                  aY::Float64 = base["platform"]["com_offset"]["aY"],
                  fix_spin_sign::Bool = true, roller_mz_plus::Bool = false, fix_yaw_arm::Bool = true)
    friction_case in (1, 2) || error("friction_case must be 1 or 2")
    g = base["environment"]["g"]
    geo = base["platform"]["geometry"]; mas = base["platform"]["mass"]
    vis = base["platform"]["viscous"]; con = base["platform"]["contact"]
    fr = base["friction"]; mo = base["motor"]; ct = base["controller"]
    com0 = base["platform"]["com_offset"]
    h, l, R, Ra = geo["h"], geo["l"], geo["R"], geo["Ra"]
    m, mw, Jw, Jr = mas["m"], mas["m_wheel"], mas["J_wheel"], mas["J_roller"]
    ms = m + 4mw
    Is = (aX == com0["aX"] && aY == com0["aY"]) ? mas["Is"] :
         mas["Is"] - m * (com0["aX"]^2 + com0["aY"]^2) + m * (aX^2 + aY^2)
    p1 = vis["p1_case$(friction_case)"]; p2 = vis["p2_case$(friction_case)"]
    chi = con["chi"]; n_r = Int(con["rollers_per_wheel"])
    rr = R - Ra

    r_m = m / ms; Lam = l / h; eX = aX / h; eY = aY / l
    lam_h = 1 / (1 + Lam); lam_l = Lam / (1 + Lam)
    iota = Is / (ms * h^2 * (1 + Lam)^2)
    jw = Jw / (ms * R^2); iota_aug = iota + 4jw
    jr = n_r * Jr / (ms * rr^2)
    rho = R / h; rho_a = Ra / R
    t_x = ms * (1 + 4jw) * R^2 / (4p1)
    V = mu * g * t_x; Om = V / h
    K = mu * g * t_x^2 / h

    beta1 = p1 * V / (mu * ms * g * R^2)
    beta2 = p2 * V / (mu * ms * g * rr^2)
    G, eta, Kt, Kb, Rm = mo["G"], mo["eta"], mo["Kt"], mo["Kb"], mo["Ra"]
    Tq = mu * ms * g * R
    beta_m = G^2 * eta * Kt * Kb * V / (Rm * mu * ms * g * R^2)
    tau_V = G * eta * Kt * mo["V_max"] / (Rm * Tq)
    tau_i = G * eta * Kt * mo["i_max"] / Tq
    tau_f = G * eta * mo["tau_f"] / Tq
    k_sign = mo["sign_steepness"] * G * V / R
    tau_sat = con["Max_torque"] / Tq

    s0, s1, s0s, s1s = fr["sigma0"], fr["sigma1"], fr["sigma0_s"], fr["sigma1_s"]
    Pi_b = mu / (s0 * V * t_x)
    kappa_sigma = s0 / s0s
    Pi_sig = s1 * V / mu; Pi_sigs = s1s * V / mu

    N4 = m * g / 4
    sx = SVector(1.0, 1.0, -1.0, -1.0); sy = SVector(1.0, -1.0, 1.0, -1.0)
    delta = SVector(-π / 4, π / 4, π / 4, -π / 4)
    N = (N4 .* (1 .+ (aX / h) .* sx .+ (aY / l) .* sy) .+ mw * g) ./ (ms * g)

    M = SMatrix{3,3}(1.0, 0.0, -r_m * lam_l * eY,
                     0.0, 1.0, r_m * lam_h * eX,
                     -r_m * Lam * eY, r_m * eX, iota * (1 + Lam))

    scale_a = mu / 0.5
    ac = ct["a_cap_mu05"] .* scale_a
    a_cap = SVector(ac[1] / (mu * g), ac[2] / (mu * g), ac[3] * h / (mu * g))

    q = (p2 / p1) * (R / rr)^2
    scales = NDScales(; mu, g, t_x, V, Om, h, l, R, r_r = rr, ms, m, aX, aY, Is, chi,
                      sigma0 = s0, sigma0_s = s0s, V_max = mo["V_max"], v_str = fr["v_str"],
                      t_y_over_t_x = 1 / (1 + 2q),
                      t_psi_over_t_x = iota_aug / ((1 + 4jw) * (1 + 2q * lam_h^2)),
                      zeta_b = s1 / 2 * sqrt(g / s0), zeta_bs = s1s / 2 * sqrt(g / s0s),
                      omega_b_hat = t_x * sqrt(s0 * g), friction_case)

    NDParams(r_m, Lam, eX, eY, iota, iota_aug, jw, jr, rho, rho_a, chi / h, chi / rr,
             kappa_sigma, fr["stiction_ratio"], lam_h, lam_l, (1 + Lam) / (rho * (1 - rho_a)),
             K, beta1, beta2, beta_m, tau_V, tau_i, tau_f, k_sign, tau_sat,
             Pi_b, kappa_sigma * Pi_b, Pi_sig, Pi_sigs,
             fr["v_str"] / V, fr["w_str"] / V, fr["eps_reg_v"] / V, fr["eps_reg_w"] * rr / V,
             fr["eps_z"] * s0 / mu,
             N, delta, sx, sy, n_r, M, inv(M),
             mo["dV_max"] * t_x / mo["V_max"], 1 / (ct["f_mix_hz"] * t_x), 1 / (ct["f_pid_hz"] * t_x), t_x,
             a_cap, ct["safety_margin"], ct["p95_ct"] / Tq, ct["p95_fb"] / Tq, ct["vcmd_clamp_vnl"],
             fix_spin_sign, roller_mz_plus, fix_yaw_arm, scales)
end

"No-load rim speed in units of V."
vnl_star(p::NDParams) = p.tau_V / p.beta_m

"""Physical value of one ND unit for each of the 30 states
[Vx,Vy,psidot | psi | theta(4) | omega(4) | gamma(4) | x,y | zx(4) | zy(4) | zs(4)]."""
function state_scales(p::NDParams)
    s = p.scales
    z = s.mu / s.sigma0; zs = s.mu / (s.chi * s.sigma0_s)
    return vcat([s.V, s.V, s.Om, 1.0], ones(4), fill(s.V / s.R, 4), fill(s.V / s.r_r, 4),
                [s.h, s.h], fill(z, 8), fill(zs, 4))
end

"ND state (30) -> physical state (30), same ordering as the legacy voltage plant."
to_physical_state(p::NDParams, xs::AbstractVector) = Vector(xs) .* state_scales(p)
"Inverse of to_physical_state."
to_nd_state(p::NDParams, x::AbstractVector) = Vector(x) ./ state_scales(p)
