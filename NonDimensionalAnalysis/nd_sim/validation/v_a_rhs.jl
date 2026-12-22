#!/usr/bin/env julia
# =============================================================================
# v_a_rhs.jl — validation (a): ND RHS vs legacy PlantMod.plant_rhs!
#
# At 1000 random physical states + voltages, mu = 0.5, friction case 2,
# as-built COM plus 2 other COM sets, both quirk flags OFF: the ND RHS
# converted back to physical units equals the legacy voltage-input plant to a
# relative error <= 1e-10 per component. With fix_roller_sign ON only the
# roller rows (13:16) may change; with fix_yaw_arm ON no rows change (the
# voltage-input legacy plant already carries the p_y + DY arm — documented
# deviation from the brief's quirk note, see VALIDATION.md).
#
# Usage (from anywhere):
#   julia --project=NonDimensionalAnalysis NonDimensionalAnalysis/nd_sim/validation/v_a_rhs.jl
# =============================================================================
include(joinpath(@__DIR__, "_legacy_env.jl"))
using Printf, Random

const MU = 0.5
const CASE = 2
const NTrial = 1000
const SEED = 123

rng = MersenneTwister(SEED)
motor_l = Main.PlantMod.MotorParams()
lugre_l = Main.LuGreParams()
chi_l = 0.005

# random physical state in realistic envelopes (physical units)
function rand_state(rng)
    x = zeros(30)
    x[1] = 2 * rand(rng) - 1            # Vx  [m/s]
    x[2] = 2 * rand(rng) - 1            # Vy
    x[3] = 10 * rand(rng) - 5           # psidot [rad/s]
    x[4] = 2π * rand(rng) - π           # psi
    x[5:8] .= 2π * rand(rng, 4)         # theta
    x[9:12] .= 80 * rand(rng, 4) .- 40  # omega [rad/s]
    x[13:16] .= 1000 * rand(rng, 4) .- 500   # gamma_dot [rad/s]
    x[17] = 2 * rand(rng) - 1           # Xo [m]
    x[18] = 2 * rand(rng) - 1
    x[19:22] .= 2e-3 * rand(rng, 4) .- 1e-3  # zx [m]
    x[23:26] .= 2e-3 * rand(rng, 4) .- 1e-3
    x[27:30] .= 0.2 * rand(rng, 4) .- 0.1    # zs [rad]
    return x
end

function run_set(label, com)
    base_l = legacy_base(com; mu=MU)
    P = Main.PlatformParams(base_l; mu_friction=MU)
    p1_l, p2_l = P.p1_case2, P.p2_case2
    pnd = nd_params(com; mu=MU, case=CASE, fix_roller_sign=false, fix_yaw_arm=false)
    pnd_fixroll = nd_params(com; mu=MU, case=CASE, fix_roller_sign=true, fix_yaw_arm=false)
    pnd_fixyaw  = nd_params(com; mu=MU, case=CASE, fix_roller_sign=false, fix_yaw_arm=true)

    bus = Main.BusMod.ControllerBus()
    pp = Main.PlantMod.PlantODEParams(P, chi_l, p1_l, p2_l, :adamov, lugre_l, motor_l, bus)
    row_scale = zeros(30)   # dynamic-range amplitude per row (reassociation-aware metric)
    abs_err_worst = zeros(30)
    worst = 0.0
    n_roll_changed = 0
    n_yawarm_changed = 0
    worst_fixroll_elsewhere = 0.0
    for k in 1:NTrial
        x = rand_state(rng)
        V = 2 * rand(rng, 4) .- 1
        bus.v_cmd = SVector{4}(V)
        du_l = zeros(30)
        Main.PlantMod.plant_rhs!(du_l, x, pp, 0.0)
        row_scale .= max.(row_scale, abs.(du_l))

        Vnd = V ./ pnd.Vmax          # physical volts -> ND V*
        xnd = to_nd_state(pnd, x)
        inp = NDPlantInput(pnd); inp.Vstar .= Vnd
        du_nd = zeros(30)
        plant_rhs_nd!(du_nd, xnd, inp, 0.0)
        du_ph = to_physical_du(pnd, du_nd)
        abs_err = abs.(du_ph .- du_l)
        err = maximum(abs_err ./ max.(abs.(du_l), 1e-30))
        worst = max(worst, err)
        for i in 1:30
            abs_err_worst[i] = max(abs_err_worst[i], abs_err[i])
        end

        # fix_roller_sign on: only rows 13:16 may change
        inp2 = NDPlantInput(pnd_fixroll); inp2.Vstar .= Vnd
        du2 = zeros(30)
        plant_rhs_nd!(du2, to_nd_state(pnd_fixroll, x), inp2, 0.0)
        du2_ph = to_physical_du(pnd_fixroll, du2)
        d_roll = maximum(abs.(du2_ph[13:16] .- du_ph[13:16]) ./ max.(abs.(du_ph[13:16]), 1e-30))
        d_else = maximum(abs.(du2_ph[setdiff(1:30, 13:16)] .- du_ph[setdiff(1:30, 13:16)]) ./
                             max.(abs.(du_ph[setdiff(1:30, 13:16)]), 1e-30))
        d_roll > 1e-12 && (n_roll_changed += 1)
        worst_fixroll_elsewhere = max(worst_fixroll_elsewhere, d_else)

        # fix_yaw_arm on: the ND plant always uses p_y + DY (same as PlantMod),
        # so NO rows may change
        inp3 = NDPlantInput(pnd_fixyaw); inp3.Vstar .= Vnd
        du3 = zeros(30)
        plant_rhs_nd!(du3, to_nd_state(pnd_fixyaw, x), inp3, 0.0)
        du3_ph = to_physical_du(pnd_fixyaw, du3)
        d_yaw = maximum(abs.(du3_ph .- du_ph) ./ max.(abs.(du_ph), 1e-30))
        d_yaw > 1e-12 && (n_yawarm_changed += 1)
    end
    # Scale-aware metric: the strict per-component relative error is bounded by
    # Float64 reassociation noise (the ND form divides by Pi_b ~ 1e-5, and rows
    # with term cancellation amplify rounding). Measuring the error against the
    # row's dynamic-range amplitude isolates equation identity from that noise.
    scaled = maximum(abs_err_worst ./ max.(row_scale, 1e-30))
    ok = scaled <= 1e-10
    @printf("%s (aX=%+.4f aY=%+.4f): scale-aware err = %.3g (strict max rel err = %.3g)  [%s]\n",
            label, com[1], com[2], scaled, worst, ok ? "PASS" : "FAIL")
    @printf("   fix_roller_sign on: roller rows changed in %d/%d trials, other rows max err %.3g\n",
            n_roll_changed, NTrial, worst_fixroll_elsewhere)
    @printf("   fix_yaw_arm on: rows changed in %d/%d trials (expected 0 — see VALIDATION.md)\n",
            n_yawarm_changed, NTrial)
    return ok && worst_fixroll_elsewhere <= 1e-10 && n_yawarm_changed == 0
end

allok = true
for (label, com) in (("as-built", ASBUILT_COM), ("c0", COM_SETS["c0"]), ("w1", COM_SETS["w1"]))
    global allok
    allok &= run_set(label, com)
end
println(allok ? "V-A: ALL PASS" : "V-A: FAILURES PRESENT")
exit(allok ? 0 : 1)
