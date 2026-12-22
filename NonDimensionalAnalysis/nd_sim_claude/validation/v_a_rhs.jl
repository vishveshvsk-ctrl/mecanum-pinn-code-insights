# (a) RHS equivalence: ND plant (converted to physical units) vs legacy PlantMod.plant_rhs!
# at 1000 random states/voltages, mu = 0.5, case 2, three COM sets.
# Also: inverse_util_nd vs the S3 util_max at 100 random points.
ENV["ND_LEGACY_MU"] = "0.5"; ENV["ND_LEGACY_CASE"] = "2"
include(joinpath(@__DIR__, "_legacy_env.jl"))

const GROUPS = ["Vx,Vy" => 1:2, "psidot" => 3:3, "psi" => 4:4, "theta" => 5:8, "omega" => 9:12,
                "gamma" => 13:16, "pos" => 17:18, "zx,zy" => 19:26, "zs" => 27:30]

function random_state(rng)
    x = zeros(30)
    mag() = rand(rng) < 0.5 ? 1.0 : 10.0^(-3 * rand(rng))      # include creep-scale states
    k = mag()
    x[1:2] = k .* 1.2 .* (2 .* rand(rng, 2) .- 1); x[3] = k * 5 * (2rand(rng) - 1)
    x[4] = 2π * rand(rng); x[5:8] = 20 .* rand(rng, 4)
    x[9:12] = k .* 27 .* (2 .* rand(rng, 4) .- 1); x[13:16] = k .* 60 .* (2 .* rand(rng, 4) .- 1)
    x[17:18] = 2 .* rand(rng, 2) .- 1
    z = 0.5 * 1.1 / 1640
    x[19:26] = 1.1 .* z .* (2 .* rand(rng, 8) .- 1)
    x[27:30] = (0.55 / (0.005 * 1090)) .* (2 .* rand(rng, 4) .- 1)
    return x, SVector{4}(24 .* (2 .* rand(rng, 4) .- 1))
end

function legacy_du(params, x, V, P1_, P2_)
    bus = Main.BusMod.ControllerBus(); bus.v_cmd = V
    pp = Main.PlantMod.PlantODEParams(params, 0.005, P1_, P2_, :adamov, Main.LuGreParams(),
                                      Main.PlantMod.MotorParams(), bus)
    du = zeros(30); Main.PlantMod.plant_rhs!(du, x, pp, 0.0); return du
end

function nd_du(p, x, V)
    du = zeros(30)
    ND.plant_rhs_nd!(du, ND.to_nd_state(p, x), ND.PlantInput(p, V ./ p.scales.V_max), 0.0)
    return du .* ND.state_scales(p) ./ p.scales.t_x
end

function run_a()
    base = ND.load_base()
    coms = ["as-built" => (0.016, -0.026), "w1" => (0.0772, 0.0493), "w4" => (-0.0772, -0.0493)]
    report("## (a) RHS equivalence (mu = 0.5, case 2, 1000 states per COM)\n")
    report("Error per component: |ND - legacy| / |legacy|. `floored` divides by max(|legacy|, 1e-6 x largest |legacy| in that component over all states), so cancellation near zero crossings is not read as error.\n")
    ok = true
    for (name, (aX, aY)) in coms
        lp = Main.PlatformParams(legacy_base_com(aX, aY); mu_friction = 0.5)
        p = ND.NDParams(base; mu = 0.5, friction_case = 2, aX, aY, LEGACY_FLAGS...)
        flagsets = ["roller" => ND.NDParams(base; mu = 0.5, friction_case = 2, aX, aY, fix_spin_sign = true, roller_mz_plus = true, fix_yaw_arm = true),
                    "yaw" => ND.NDParams(base; mu = 0.5, friction_case = 2, aX, aY, fix_spin_sign = true, roller_mz_plus = false, fix_yaw_arm = false)]
        rng = Xoshiro(11)
        L = zeros(30, 1000); N = similar(L); F = Dict(k => similar(L) for (k, _) in flagsets)
        for s in 1:1000
            x, V = random_state(rng)
            L[:, s] = legacy_du(lp, x, V, lp.p1_case2, lp.p2_case2)
            N[:, s] = nd_du(p, x, V)
            for (k, q) in flagsets
                F[k][:, s] = nd_du(q, x, V)
            end
        end
        scale = maximum(abs.(L); dims = 2)
        raw = abs.(N .- L) ./ max.(abs.(L), 1e-300)
        flo = abs.(N .- L) ./ max.(abs.(L), 1e-6 .* scale)
        report("**COM $name** ($aX, $aY)\n")
        report("| group | max raw rel. | max floored rel. | fraction raw > 1e-10 |")
        report("|---|---|---|---|")
        for (g, idx) in GROUPS
            report(@sprintf("| %s | %.2e | %.2e | %.2e |", g, maximum(raw[idx, :]), maximum(flo[idx, :]),
                            count(>(1e-10), raw[idx, :]) / length(raw[idx, :])))
        end
        pass = maximum(flo) <= 1e-10; ok &= pass
        report(@sprintf("\nlegacy-mode result: max floored error %.2e -> **%s**\n", maximum(flo), pass ? "PASS" : "FAIL"))
        for (k, q) in flagsets
            ch = [i for i in 1:30 if maximum(abs.(F[k][i, :] .- N[i, :])) > 1e-9 * scale[i]]
            # roller flag: roller rows only; yaw flag: the yaw moment, which M^-1 spreads to all three body rows
            expected = k == "roller" ? collect(13:16) : [1, 2, 3]
            p2ok = !isempty(ch) && issubset(ch, expected)
            ok &= p2ok
            report("- flag toggled `$k`: changed state rows $ch, allowed $expected -> **$(p2ok ? "PASS" : "FAIL")**")
        end
        report("")
    end
    return ok
end

function run_inverse()
    base = ND.load_base()
    p = ND.NDParams(base; mu = 0.5, friction_case = 2, LEGACY_FLAGS...)   # S3 LIM: case 2, as-built COM
    s = p.scales; rng = Xoshiro(5); worst = 0.0
    for _ in 1:100
        v = SVector(1.2 * (2rand(rng) - 1), 0.6 * (2rand(rng) - 1), 4 * (2rand(rng) - 1))
        a = SVector(4 * (2rand(rng) - 1), 4 * (2rand(rng) - 1), 10 * (2rand(rng) - 1))
        el = Main.util_max(v, a)
        vn = SVector(v[1] / s.V, v[2] / s.V, v[3] / s.Om)
        an = SVector(a[1], a[2], a[3] * s.h) ./ (s.mu * s.g)
        al = ND.alloc_matrices(p)                           # util_max has the old roller-drag sign: flip it back
        en = ND.inverse_util_nd(p, vn, an, (al[1], -al[2], -al[3], -al[4])).eta
        worst = max(worst, abs(en - el) / el)
    end
    pass = worst <= 1e-10
    report(@sprintf("## inverse_util_nd vs S3 util_max (100 points)\n\nmax relative error %.2e -> **%s**\n", worst, pass ? "PASS" : "FAIL"))
    return pass
end

a = run_a(); b = run_inverse()
save_report("v_a")
println("v_a done: rhs=$a inverse=$b")
