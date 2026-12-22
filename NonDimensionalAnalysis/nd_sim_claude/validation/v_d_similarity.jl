# (d) P4 similarity by construction: two dimensionally different plant sets with identical
# NDParams give identical ND trajectories. Standalone (no legacy code needed).
include(joinpath(@__DIR__, "..", "src", "NDSim.jl"))
using .NDSim, StaticArrays, Printf
const NDROOT = abspath(joinpath(@__DIR__, "..", ".."))
const VOUT = joinpath(NDROOT, "results", "m_series_claude", "validation"); mkpath(VOUT)

"Scale lengths by a, masses by b, mu by c (gravity fixed). Returns (base', mu', tuning', V0, T factors)."
function similar_plant(base, tuning, mu, a, b, c)
    d = deepcopy(base)
    t = sqrt(a / c)                 # time factor
    v = sqrt(a * c)                 # velocity factor
    tq = b * a * c                  # torque factor
    for k in ("h", "l", "R", "Ra"); d["platform"]["geometry"][k] *= a; end
    for k in ("m", "m_wheel"); d["platform"]["mass"][k] *= b; end
    for k in ("J_wheel", "J_roller", "Is"); d["platform"]["mass"][k] *= b * a^2; end
    for k in ("aX", "aY"); d["platform"]["com_offset"][k] *= a; end
    for k in keys(d["platform"]["viscous"]); d["platform"]["viscous"][k] *= b * a^2 / t; end
    d["platform"]["contact"]["chi"] *= a
    d["platform"]["contact"]["Max_torque"] *= tq
    f = d["friction"]
    f["sigma0"] *= c / a; f["sigma0_s"] *= c / a
    f["sigma1"] *= sqrt(c / a); f["sigma1_s"] *= sqrt(c / a)
    f["v_str"] *= v; f["w_str"] *= v
    f["eps_reg_v"] *= v; f["eps_reg_w"] /= t; f["eps_z"] *= a
    mo = d["motor"]
    k = sqrt(b * a^1.5 * sqrt(c))
    mo["Kt"] *= k; mo["Kb"] *= k
    mo["V_max"] *= tq / k
    mo["i_max"] *= tq / k
    mo["tau_f"] *= tq
    mo["dV_max"] *= tq / k / t
    mo["sign_steepness"] *= t                      # multiplies a motor speed (1/time)
    ct = d["controller"]
    # a_cap_mu05 is rescaled by mu/0.5 inside NDParams
    ac = ct["a_cap_mu05"]
    ct["a_cap_mu05"] = [ac[1], ac[2], ac[3] / a]
    ct["p95_ct"] *= tq; ct["p95_fb"] *= tq
    ct["f_mix_hz"] /= t; ct["f_pid_hz"] /= t
    tu = deepcopy(tuning)
    for k2 in ("lam_inner_x", "lam_inner_y", "lam_inner_psi"); tu[k2] *= t; end
    return d, mu * c, tu
end

function run_d()
    base = load_base(); tun = load_tuning()
    a, b, c = 1.7, 2.3, 1.4
    base2, mu2, tun2 = similar_plant(base, tun, 0.5, a, b, c)
    p1 = NDParams(base; mu = 0.5, friction_case = 2)
    p2 = NDParams(base2; mu = mu2, friction_case = 2)
    lines = String["## (d) similarity (length x$a, mass x$b, mu x$c)\n"]
    worst = 0.0; wf = :none
    for f in fieldnames(NDParams)
        f in (:scales, :t_x_s) && continue
        x, y = getfield(p1, f), getfield(p2, f)
        x isa Bool && (@assert x == y; continue)
        e = maximum(abs.(x .- y) ./ max.(abs.(x), 1e-30))
        e > worst && (worst = e; wf = f)
    end
    push!(lines, @sprintf("NDParams fields (excluding scales and the unit conversion t_x_s): max relative difference %.2e (field %s).", worst, wf))
    push!(lines, @sprintf("Dimensional: t_x %.4f vs %.4f s, V %.3f vs %.3f m/s, mu %.2f vs %.2f.\n", p1.scales.t_x, p2.scales.t_x, p1.scales.V, p2.scales.V, 0.5, mu2))
    k = Dict{String,Any}("a" => 0.85, "ratio" => 0.5, "worbit" => 2.0 * p1.scales.t_x, "n_laps" => 1,
                         "Twarp" => 1.5 / p1.scales.t_x, "theta_e" => 0.7, "psi_mode" => "tangent", "psi0" => 0.0)
    T = 4.0 / p1.scales.t_x
    ok = worst <= 1e-12
    push!(lines, "Closed-loop tangent ellipse, 4 s of set 1. Relative difference = max |x1 - x2| / max |x1|; abstol scaled with reltol.")
    push!(lines, "Pass limits (at the tightest reltol): 1e-6 velocities and voltage, 1e-4 bristles.\n")
    push!(lines, "| reltol | body velocity | wheel speed | bristles | wheel voltage |"); push!(lines, "|---|---|---|---|---|")
    for rt in (1e-9, 1e-11, 1e-12, 1e-13)
        recs = map(((p1, tun), (p2, tun2))) do (p, tu)
            r = make_ref(:tangent_ellipse, k, p)
            simulate_nd(p, r, T; controller = PIDCT_ND(p, tu), reltol = rt, abstol = abstol_nd() .* (rt / 1e-9))
        end
        n = min(length(recs[1].t), length(recs[2].t))
        e = [maximum(abs.(m1 .- m2)) / maximum(abs.(m1)) for (m1, m2) in
             ((recs[1].state[1:3, 1:n], recs[2].state[1:3, 1:n]), (recs[1].state[9:12, 1:n], recs[2].state[9:12, 1:n]),
              (recs[1].state[19:30, 1:n], recs[2].state[19:30, 1:n]), (recs[1].Vstar[:, 1:n], recs[2].Vstar[:, 1:n]))]
        push!(lines, @sprintf("| %.0e | %.2e | %.2e | %.2e | %.2e |", rt, e...))
        rt == 1e-13 && (ok &= e[1] <= 1e-6 && e[2] <= 1e-6 && e[3] <= 1e-4 && e[4] <= 1e-6)
    end
    push!(lines, "\n(d) -> **$(ok ? "PASS" : "FAIL")**")
    foreach(println, lines)
    write(joinpath(VOUT, "v_d.md"), join(lines, "\n") * "\n")
end
run_d()
