# =============================================================================
# nd_sim/src/params.jl — NDParams: the single source of truth for one plant set
#
# Built from nd_sim/data/base.toml + (mu, friction_case, aX, aY). Every ND
# coefficient in nd_analysis.tex is computed here once. Reference scales:
#   t_x  = m_tilde R^2 / (4 p1)          (x-axis open-loop time constant)
#   V_ref = mu g t_x ;  Om_ref = V_ref / h
#   wheel speed V_ref/R ; roller spin V_ref/r_r ; contact spin V_ref/r_r
#   force m_s g ; torques m_s g R (wheel), m_s g r_r (roller), m_s g (h+l) (yaw)
#   length h ; bristles mu/sigma0 (translational), mu/(chi sigma0_s) (spin)
#   voltage V_max.
# With V0 := V_ref the motion groups of the tex become Pi_t = 1, Pi_c = Pi_om
# = Gamma (= mu g t_x^2 / h), Pi_al = nu = 1 for the kinematic coupling.
# Yaw inertia follows the parallel-axis theorem with I_G fixed (iota_G const).
# =============================================================================

using StaticArrays, LinearAlgebra, TOML

struct NDParams{Mot<:NamedTuple,Lug<:NamedTuple}
    # ---- frozen dimensional inputs ----
    mu::Float64
    friction_case::Int
    h::Float64; l::Float64; R::Float64; Ra::Float64; rr::Float64; chi::Float64
    m::Float64; ms::Float64; mw::Float64
    Jw::Float64; Jr::Float64; nr::Int
    aX::Float64; aY::Float64; Is::Float64; IG::Float64
    p1::Float64; p2::Float64
    g::Float64
    motor::Mot          # Kt,Kb,G,Ra,i_max,V_max,dV_max,eta,tau_f
    lugre::Lug          # sigma0,sigma1,sigma0_s,sigma1_s,rs,v_str,w_str,eps_reg
    Max_torque::Float64
    # ---- dimensional reference scales ----
    t_x::Float64; V_ref::Float64; Om_ref::Float64
    W_ref::Float64      # wheel-speed scale V_ref/R
    G_ref::Float64      # roller-spin scale V_ref/r_r
    F_ref::Float64      # m_s g
    TqW_ref::Float64    # m_s g R
    TqG_ref::Float64    # m_s g r_r
    TqY_ref::Float64    # m_s g (h+l)
    L_ref::Float64      # h
    Z_ref::Float64      # mu/sigma0  (translational bristle)
    Zs_ref::Float64     # mu/(chi sigma0_s) (spin bristle)
    Vmax::Float64
    v_nl::Float64       # no-load rim speed R V_max/(Kb G)
    # ---- tex dimensionless plant constants ----
    r_m::Float64; Lambda::Float64; iota::Float64; iota_aug::Float64
    j_w::Float64; j_r::Float64; rho::Float64; rho_a::Float64
    kappa_chi::Float64; kappa_sigma::Float64; r_s::Float64
    zeta_b::Float64; zeta_bs::Float64; chi_hat::Float64
    eps_X::Float64; eps_Y::Float64
    tau_hat_V::Float64; tau_hat_i::Float64; tau_hat_f::Float64
    q::Float64
    lambda_h::Float64; lambda_l::Float64
    t_y_over_t_x::Float64; t_psi_over_t_x::Float64
    kappa_s::Float64    # (h+l)/r_r : yaw->roller torque scale
    # ---- coefficients evaluated at V_ref (Pi_t = 1) ----
    Pi_t::Float64; beta1::Float64; beta2::Float64; beta_m::Float64
    Pi_b::Float64; v_hat::Float64; w_hat::Float64; omega_hat_b::Float64
    slew_hat::Float64   # dV_max * t_x / V_max (full-swing voltage time in t*)
    Gamma::Float64      # mu g t_x^2 / h
    kbemf::Float64      # Kb G V_ref/(R V_max)
    v_hat_nl::Float64   # v_nl / V_ref
    Pi_sigma::Float64; Pi_sigma_s::Float64
    # ---- static normal loads (ND, sum = 1) and geometry ----
    N_star::SVector{4,Float64}
    delta::SVector{4,Float64}; s_x::SVector{4,Float64}; s_y::SVector{4,Float64}
    # ---- body mass matrix (ND) and its inverse ----
    M_nd_inv::SMatrix{3,3,Float64,9}
    # ---- controller design model (ND) ----
    m_eff_star::SVector{3,Float64}; d_eff_star::SVector{3,Float64}
    tau_open_star::SVector{3,Float64}
    a_cap_star::SVector{3,Float64}
    # ---- four-wheel governor / inverse-utilisation coefficients (ND) ----
    Apar_pinv::SMatrix{4,3,Float64,12}
    kperp_star::SVector{4,Float64}
    Phi_y_star::Float64; Phi_psi_star::Float64
    # ---- quirk flags ----
    fix_roller_sign::Bool
    fix_yaw_arm::Bool
end

"Container for the current ND wheel voltages, passed as the ODE parameter."
mutable struct NDPlantInput{P<:NDParams}
    p::P
    Vstar::MVector{4,Float64}
end
NDPlantInput(p::NDParams) = NDPlantInput{typeof(p)}(p, MVector(0.0, 0.0, 0.0, 0.0))

const DATA_DIR = joinpath(@__DIR__, "..", "data")

"Load the frozen dimensional base as a nested Dict."
load_base_toml() = TOML.parsefile(joinpath(DATA_DIR, "base.toml"))

function load_pid_tuning()
    o = JSON.parsefile(joinpath(DATA_DIR, "pid_tuning.json"))
    return Dict{String,Any}(String(k) => o[k] for k in keys(o))
end

"""
    NDParams(base::AbstractDict; mu, friction_case, aX, aY,
             fix_roller_sign=true, fix_yaw_arm=true) -> NDParams

Build all ND coefficients for one plant set. t_x and V_ref are independent of
(aX, aY); Is follows the parallel-axis theorem with I_G fixed.
"""
function NDParams(base::AbstractDict; mu::Float64, friction_case::Int,
                  aX::Float64, aY::Float64, fix_roller_sign::Bool=true,
                  fix_yaw_arm::Bool=true)::NDParams
    geo = base["platform"]["geometry"]; mas = base["platform"]["mass"]
    com = base["platform"]["com_offset"]; vis = base["platform"]["viscous"]
    con = base["platform"]["contact"]; phy = base["physics"]
    lug = base["lugre"]; mot = base["motor"]; stx = base["platform"]["structural"]

    h = geo["h"]; l = geo["l"]; R = geo["R"]; Ra = geo["Ra"]
    m = mas["m"]; mw = mas["m_wheel"]; Jw = mas["J_wheel"]; Jr = mas["J_roller"]
    ms = m + 4.0 * mw
    g = stx["gravity"]
    rr = R - Ra
    chi = phy["chi"]
    p1 = friction_case == 1 ? vis["p1_case1"] : vis["p1_case2"]
    p2 = friction_case == 1 ? vis["p2_case1"] : vis["p2_case2"]

    # parallel axis, I_G fixed (PROVENANCE.md)
    aX0 = com["aX"]; aY0 = com["aY"]
    IG = mas["Is"] - m * (aX0^2 + aY0^2)
    Is = IG + m * (aX^2 + aY^2)

    motor = (Kt = mot["Kt"], Kb = mot["Kb"], G = mot["G"], Ra = mot["Ra"],
             i_max = mot["i_max"], V_max = mot["V_max"], dV_max = mot["dV_max"],
             eta = mot["eta"], tau_f = mot["tau_f"])
    lugre = (sigma0 = lug["sigma0"], sigma1 = lug["sigma1"],
             sigma0_s = lug["sigma0_s"], sigma1_s = lug["sigma1_s"],
             rs = lug["stiction_ratio"], v_str = lug["v_str"], w_str = lug["w_str"],
             eps_reg = lug["eps_reg"])
    Max_torque = stx["Max_torque"]
    nr = Int(con["rollers_per_wheel"])

    # ---- reference scales ----
    j_w = Jw / (ms * R^2)
    m_tilde = ms * (1 + 4 * j_w)
    t_x = m_tilde * R^2 / (4 * p1)
    V_ref = mu * g * t_x
    Om_ref = V_ref / h
    v_nl = R * motor.V_max / (motor.Kb * motor.G)

    # ---- tex constants ----
    r_m = m / ms
    Lambda = l / h
    iota = Is / (ms * h^2 * (1 + Lambda)^2)
    iota_aug = iota + 4 * j_w
    j_r = nr * Jr / (ms * rr^2)
    rho = R / h
    rho_a = Ra / R
    kappa_chi = chi / rr
    kappa_sigma = lugre.sigma0 / lugre.sigma0_s
    r_s = lugre.rs
    zeta_b = lugre.sigma1 / 2 * sqrt(g / lugre.sigma0)
    zeta_bs = lugre.sigma1_s / 2 * sqrt(g / lugre.sigma0_s)
    chi_hat = chi / h
    eps_X = aX / h
    eps_Y = aY / l
    tau_hat_V = motor.G * motor.eta * motor.Kt * motor.V_max / (motor.Ra * ms * g * R)
    tau_hat_i = motor.G * motor.eta * motor.Kt * motor.i_max / (ms * g * R)
    tau_hat_f = motor.G * motor.eta * motor.tau_f / (ms * g * R)
    q = (p2 / p1) * (R / rr)^2
    lambda_h = 1 / (1 + Lambda)
    lambda_l = Lambda / (1 + Lambda)
    kappa_s = (h + l) / rr
    t_y_over_t_x = 1 / (1 + 2q)
    t_psi_over_t_x = iota_aug / ((1 + 4 * j_w) * (1 + 2 * q * lambda_h^2))

    # ---- coefficients at V_ref ----
    Pi_t = 1.0
    beta1 = p1 * V_ref / (mu * ms * g * R^2)
    beta2 = p2 * V_ref / (mu * ms * g * rr^2)
    beta_m = motor.G^2 * motor.eta * motor.Kt * motor.Kb * V_ref /
             (motor.Ra * mu * ms * g * R^2)
    Pi_b = mu / (lugre.sigma0 * V_ref * t_x)
    v_hat = lugre.v_str / V_ref
    w_hat = lugre.w_str / V_ref
    omega_hat_b = t_x * sqrt(lugre.sigma0 * g)
    slew_hat = motor.dV_max * t_x / motor.V_max
    Gamma = mu * g * t_x^2 / h
    kbemf = motor.Kb * motor.G * V_ref / (R * motor.V_max)
    v_hat_nl = v_nl / V_ref
    Pi_sigma = lugre.sigma1 * V_ref / mu
    Pi_sigma_s = lugre.sigma1_s * V_ref / mu

    # static normal loads (run_one.jl:110-115 normalized by m_s g)
    N_star = SVector(
        r_m / 4 * (1 + eps_X + eps_Y) + (1 - r_m) / 4,
        r_m / 4 * (1 + eps_X - eps_Y) + (1 - r_m) / 4,
        r_m / 4 * (1 - eps_X + eps_Y) + (1 - r_m) / 4,
        r_m / 4 * (1 - eps_X - eps_Y) + (1 - r_m) / 4)

    delta_v = SVector{4,Float64}(stx["delta"])
    s_x = SVector(1.0, 1.0, -1.0, -1.0)
    s_y = SVector(1.0, -1.0, 1.0, -1.0)

    # body mass matrix (ND) — tex eqs (xnd,ynd,yawnd), system matrix of
    # [Vxd*, Vyd*, Omegad*] = M_nd_inv * RHS / mu
    M_nd = @SMatrix [1.0                0.0               -r_m * Lambda * eps_Y;
                     0.0                1.0                r_m * eps_X;
                    -r_m * lambda_l * eps_Y  r_m * lambda_h * eps_X  iota * (1 + Lambda)]
    M_nd_inv = SMatrix{3,3,Float64,9}(inv(Matrix(M_nd)))

    # ---- controller design model (ND): m_eff, d_eff on the tex wrench scales
    m_eff_star = SVector((1 + 4 * j_w) * mu, (1 + 4 * j_w) * mu,
                         iota_aug * (1 + Lambda) * mu)
    d_eff_star = SVector(4 * mu * beta1, 4 * mu * beta1 + 8 * mu * beta2,
                         4 * mu * beta1 * (1 + Lambda) + 8 * mu * beta2 * lambda_h)
    tau_open_star = m_eff_star ./ d_eff_star
    # friction-circle accel caps (controllers_v2.jl:141), scaled
    a_cap0 = SVector(2.93, 2.86, 9.62) .* (mu / 0.5)
    a_cap_star = SVector(a_cap0[1] * t_x / V_ref, a_cap0[2] * t_x / V_ref,
                         a_cap0[3] * t_x / Om_ref)

    # ---- four-wheel governor coefficients (PhysicalLimits, controllers_v2.jl)
    dl = delta_v; px = s_x; py = s_y .* Lambda
    Apar = SMatrix{3,4,Float64}(vcat(cos.(dl)', sin.(dl)', (px .* sin.(dl) .- py .* cos.(dl))'))
    Apar_pinv = SMatrix{4,3,Float64,12}(pinv(Matrix(Apar)))
    kperp_star = SVector{4,Float64}(p2 ./ (abs.(cos.(dl)) .* rr^2) .* (V_ref / (ms * g)))
    An = vcat((-sin.(dl))', cos.(dl)', (px .* cos.(dl) .+ py .* sin.(dl))')
    Phi_y_star = sum(An[2, i] * kperp_star[i] for i in 1:4)
    # b_O is normalized by m_s g (h+l): the moment arm row carries one more 1/(1+Lambda)
    Phi_psi_star = lambda_h * sum(An[3, i] * kperp_star[i] * px[i] for i in 1:4)

    NDParams(mu, friction_case, h, l, R, Ra, rr, chi, m, ms, mw, Jw, Jr, nr,
             aX, aY, Is, IG, p1, p2, g, motor, lugre, Max_torque,
             t_x, V_ref, Om_ref, V_ref / R, V_ref / rr, ms * g, ms * g * R,
             ms * g * rr, ms * g * (h + l), h, mu / lugre.sigma0,
             mu / (chi * lugre.sigma0_s), motor.V_max, v_nl,
             r_m, Lambda, iota, iota_aug, j_w, j_r, rho, rho_a, kappa_chi,
             kappa_sigma, r_s, zeta_b, zeta_bs, chi_hat, eps_X, eps_Y,
             tau_hat_V, tau_hat_i, tau_hat_f, q, lambda_h, lambda_l,
             t_y_over_t_x, t_psi_over_t_x, kappa_s,
             Pi_t, beta1, beta2, beta_m, Pi_b, v_hat, w_hat, omega_hat_b,
             slew_hat, Gamma, kbemf, v_hat_nl, Pi_sigma, Pi_sigma_s,
             N_star, delta_v, s_x, s_y, M_nd_inv,
             m_eff_star, d_eff_star, tau_open_star, a_cap_star,
             Apar_pinv, kperp_star, Phi_y_star, Phi_psi_star,
             fix_roller_sign, fix_yaw_arm)
end

# Convenience: build from the shipped data files.
NDParams(; mu::Float64=0.5, friction_case::Int=2, aX::Float64=0.0, aY::Float64=0.0,
         fix_roller_sign::Bool=true, fix_yaw_arm::Bool=true) =
    NDParams(load_base_toml(); mu=mu, friction_case=friction_case, aX=aX, aY=aY,
             fix_roller_sign=fix_roller_sign, fix_yaw_arm=fix_yaw_arm)

# =============================================================================
# State conversions. ND state layout mirrors the legacy 30-state order:
#   [1:3] Vx*, Vy*, Om*  [4] psi  [5:8] theta  [9:12] omega*  [13:16] gammad*
#   [17:18] xw*, yw* (world, units of h)  [19:22] zhx  [23:26] zhy  [27:30] zhs
# =============================================================================

"Per-state scale factors ND -> physical (legacy 30-state units)."
function nd_to_phys_scales(p::NDParams)::Vector{Float64}
    vcat(fill(p.V_ref, 2), p.Om_ref, 1.0,
         fill(1.0, 4), fill(p.W_ref, 4), fill(p.G_ref, 4),
         fill(p.L_ref, 2),
         fill(p.Z_ref, 4), fill(p.Z_ref, 4), fill(p.Zs_ref, 4))
end

"ND state (30) -> legacy physical state (30), same ordering."
to_physical_state(p::NDParams, xs::AbstractVector) = nd_to_phys_scales(p) .* Vector(xs)

"Legacy physical state (30) -> ND state (30)."
to_nd_state(p::NDParams, x::AbstractVector) = Vector(x) ./ nd_to_phys_scales(p)

"ND derivative (per t*) -> physical derivative (per s), for RHS validation."
function to_physical_du(p::NDParams, du::AbstractVector)::Vector{Float64}
    return nd_to_phys_scales(p) ./ p.t_x .* Vector(du)
end

"Absolute-tolerance vector (30) in ND units: body/wheel speeds 1e-9, bristles 1e-7."
abstol_nd(::NDParams) = vcat(fill(1e-9, 18), fill(1e-7, 12))
