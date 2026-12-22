#!/usr/bin/env julia
# =============================================================================
# v_d_similarity.jl — validation (d): P4 similarity by construction
#
# Two dimensionally different plant sets with IDENTICAL NDParams must give
# identical ND trajectories. Geometric similarity transform (set B, scale s):
#   lengths (h,l,R,Ra,chi,aX,aY)      x s
#   masses (m, m_wheel)               x 1/s        (ms = m + 4 m_wheel)
#   inertias (Jw, Jr, Is)             x s
#   p1, p2                            x sqrt(s)    (t_x ~ sqrt(s), q const)
#   sigma0, sigma0_s                  x 1/s
#   sigma1, sigma1_s                  x 1/sqrt(s)
#   v_str, w_str                      x sqrt(s)
#   motor: Kb x sqrt(s), dV_max x 1/sqrt(s); G, Kt, Ra, Vmax, i_max, tau_f, eta fixed
# (Derived by requiring every tex constant and every V_ref-evaluated
# coefficient — including Gamma = mu g t_x^2/h and Pi_b — to be invariant.)
# The same ND open-loop voltage sequence from the same ND state then produces
# identical ND trajectories (to the solver tolerance).
# =============================================================================
include(joinpath(@__DIR__, "_legacy_env.jl"))
using Printf, Random

const S = 2.0
const MU = 0.5
const CASE = 2

base_a = load_base_toml()
com_a = ASBUILT_COM

function scaled_base(base, s)
    b = deepcopy(base)
    g = b["platform"]["geometry"]; m = b["platform"]["mass"]; v = b["platform"]["viscous"]
    c = b["platform"]["com_offset"]; lg = b["lugre"]; mo = b["motor"]
    for k in ("h", "l", "R", "Ra"); g[k] *= s; end
    m["m"] /= s; m["m_wheel"] /= s
    m["J_wheel"] *= s; m["J_roller"] *= s; m["Is"] *= s
    v["p1_case1"] *= sqrt(s); v["p2_case1"] *= sqrt(s)
    v["p1_case2"] *= sqrt(s); v["p2_case2"] *= sqrt(s)
    c["aX"] *= s; c["aY"] *= s
    b["physics"]["chi"] *= s
    lg["sigma0"] /= s; lg["sigma0_s"] /= s
    lg["sigma1"] /= sqrt(s); lg["sigma1_s"] /= sqrt(s)
    lg["v_str"] *= sqrt(s); lg["w_str"] *= sqrt(s)
    lg["eps_reg"] *= sqrt(s)
    mo["Kb"] *= sqrt(s); mo["dV_max"] /= sqrt(s)
    return b
end

function main()
pA = NDParams(base_a; mu=MU, friction_case=CASE, aX=com_a[1], aY=com_a[2],
              fix_roller_sign=true, fix_yaw_arm=true)
pB = NDParams(scaled_base(base_a, S); mu=MU, friction_case=CASE,
              aX=com_a[1] * S, aY=com_a[2] * S, fix_roller_sign=true, fix_yaw_arm=true)

# ---- every PLANT ND constant must be invariant ----
# (v_nl is a dimensional output scale, correctly x sqrt(s); a_cap_star[3] is a
# controller design input in rad/s^2 whose physical value must itself be scaled
# by 1/s under similarity — neither enters the plant RHS.)
consts = (:r_m, :Lambda, :iota, :iota_aug, :j_w, :j_r, :rho, :rho_a, :kappa_chi,
          :kappa_sigma, :r_s, :zeta_b, :zeta_bs, :chi_hat, :eps_X, :eps_Y,
          :tau_hat_V, :tau_hat_i, :tau_hat_f, :q, :lambda_h, :lambda_l,
          :t_y_over_t_x, :t_psi_over_t_x, :kappa_s, :Pi_t, :beta1, :beta2, :beta_m,
          :Pi_b, :v_hat, :w_hat, :omega_hat_b, :slew_hat, :Gamma, :kbemf, :v_hat_nl,
          :Pi_sigma, :Pi_sigma_s)
worst = 0.0; worstc = Symbol()
for cname in consts
    d = abs(getfield(pA, cname) - getfield(pB, cname)) / max(abs(getfield(pA, cname)), 1e-30)
    if d > worst; worst = d; worstc = cname; end
end
dn = maximum(abs.(pA.N_star .- pB.N_star) ./ pA.N_star)
dm = maximum(abs.(pA.M_nd_inv .- pB.M_nd_inv) ./ max.(abs.(pA.M_nd_inv), 1e-30))
@printf("V-D constants: worst rel diff = %.3g (%s), N* = %.3g, M_nd_inv = %.3g\n",
        worst, worstc, dn, dm)
@printf("V-D scales: t_x %.4f -> %.4f (ratio %.4f, sqrt(s)=%.4f); V_ref %.4f -> %.4f\n",
        pA.t_x, pB.t_x, pB.t_x / pA.t_x, sqrt(S), pA.V_ref, pB.V_ref)
okc = worst <= 1e-12 && dn <= 1e-12 && dm <= 1e-12

# ---- identical ND trajectories from the same ND state + voltage sequence ----
rng = MersenneTwister(11)
fr = [0.15, 0.5, 1.3]      # in 1/t* — physical Hz scale with 1/t_x
ph = [2π * rand(rng, 3) for _ in 1:4]
Vopen(tstar) = SVector{4}(0.35 * sum(sin(2π * f * tstar + ph[i][j]) for (j, f) in enumerate(fr)) / 3 for i in 1:4)
ref = (psi = t -> 0.0, tstops_star = Float64[])
Tstar = 3.0
# Identical ND coefficients => identical ODEs. Drive both from the SAME
# fixed-t* ZOH grid and solver settings (per-set t* grids would make the
# voltage sequences and step patterns diverge at the stick/grazing startup,
# the same sensitivity documented in v_b), over a horizon before 1e-16
# coefficient rounding can amplify (grazing Coulomb events, see v_b).
DT = 2e-4
function run_fixed(pnd, Tstar)
    inp = NDPlantInput(pnd)
    cb = PeriodicCallback(integ -> (inp.Vstar .= Vopen(integ.t)), DT; initial_affect=true)
    u0 = zeros(30); u0[5:8] .= 0.1
    solve(ODEProblem(plant_rhs_nd!, u0, (0.0, Tstar), inp), FBDF();
          reltol=1e-9, abstol=abstol_nd(pnd), saveat=0.0:DT:Tstar,
          callback=cb, dtmax=DT, maxiters=100_000_000)
end
Tshort = 0.6
sA = run_fixed(pA, Tshort)
sB = run_fixed(pB, Tshort)
dtraj = maximum(maximum(abs.(sA(tv) .- sB(tv))) for tv in range(0.05, Tshort; length=200))
@printf("V-D trajectories: max abs state deviation over t* in [0.05, %.2f] = %.3g\n", Tshort, dtraj)
okt = dtraj <= 1e-3
ok = okc && okt
println(ok ? "V-D: PASS" : "V-D: FAIL")
exit(ok ? 0 : 1)
end

main()
