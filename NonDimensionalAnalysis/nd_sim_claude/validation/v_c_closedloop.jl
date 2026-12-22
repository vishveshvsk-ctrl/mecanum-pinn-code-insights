# (c) closed loop + gamma-hat against a NOISE-FREE re-run of one S3 transient point
# (mu = 0.5, case 1, as-built COM, legacy flags). The legacy encoder noise in the mixer is
# switched off in this process only; no legacy file is edited. The archived (noisy,
# early-exit, rounded) CSV row is printed for information.
ENV["ND_LEGACY_MU"] = "0.5"; ENV["ND_LEGACY_CASE"] = "1"
include(joinpath(@__DIR__, "_legacy_env.jl"))

# noise-free sensor model (overrides the legacy method in this process)
@eval Main.SensorMod function simulate_measurement(u::AbstractVector, du::AbstractVector, sm::SensorModel, t::Real)
    return (; θ = SVector(u[5], u[6], u[7], u[8]), ω = SVector(u[9], u[10], u[11], u[12]),
            a_x = du[1] - u[3] * u[2], a_y = du[2] + u[3] * u[1], g_z = u[3])
end

const PT = (u = 0.2, nu = 0.5, beta = 225, Pia = 0.1)

"ND version of the S3 transient motion."
function nd_transient(p)
    s = p.scales; vnl = ND.vnl_star(p)
    V0 = PT.u * vnl; Om = PT.nu * V0; b = deg2rad(PT.beta)
    tx = s.t_x
    T = 1.875 * V0 / PT.Pia; H = 2.5 / tx; Tpre = 0.3 / tx; Ttot = Tpre + T + H
    S(x) = 10x^3 - 15x^4 + 6x^5; SI(x) = 2.5x^4 - 3x^5 + x^6
    c01(x) = clamp(x, 0.0, 1.0)
    sf = t -> S(c01((t - Tpre) / T))
    psi = t -> p.K * Om * (t <= Tpre ? zero(t) : t <= Tpre + T ? T * SI((t - Tpre) / T) : 0.5T + (t - Tpre - T))
    ref = ND.ref_from_body(t -> SVector(V0 * cos(b) * sf(t), V0 * sin(b) * sf(t)), psi, Float64[], Ttot, p)
    wins = [(Tpre, "ramp")]
    T * tx > 2.0 && push!(wins, (Tpre + T - 2.0 / tx, "ramp_end"))
    push!(wins, (Ttot - 2.0 / tx, "cruise"))
    return ref, V0, wins, Tpre
end

const TOL_L = Ref(1e-9)          # legacy solver reltol (abstol scales with it)
lat(rt) = (at = fill(1e-7, 30); at[1:3] .= 1e-8; at[5:8] .= 1e-8; at[19:26] .= 1e-10; at .* (rt / 1e-9))

"S3 run_closed_loop with the solver tolerance exposed (otherwise identical)."
function legacy_run(vr)
    rt = TOL_L[]
    pr = Main.Profiles.velref_to_posref(vr); Main.Profiles.publish!(pr)
    cfg = Main.HybridConfig(tracking = :pose, estimator = :oracle, use_dhat = false, use_asmc = false,
                            use_mpc = false, use_pid = true, fuzzy = false,
                            fixed_weights = Main.weights_for(:pid), use_pose_fix = false, sensor_seed = 4,
                            reltol = rt, abstol = lat(rt))
    oracle = Main.OracleEstimator(:clean; seed = 4, scale = 1.0); po = Main.make_pid()
    _, _, bus = Main.SchedulerMod.run_hybrid(cfg, Main.PARAMS_RUN, :s3; chi = Main.CHI, friction_case = 1,
                                             return_bus = true, est = oracle, ref = pr, pid_override = po)
    probe = get(Main.SchedulerMod.ESTIMATOR_PROBE_LOG, objectid(bus), NamedTuple[])
    t = [q.t for q in probe]; U = reduce(hcat, [Vector(q.u) for q in probe])
    VC = reduce(hcat, [Vector(q.v_cmd) for q in probe])
    Main.SchedulerMod.clear_probe_log!(bus)
    return (t = t, state = U, v_cmd = VC, gam = copy(po.gamma_log), guard = copy(po.guard_hit_log), ref = pr)
end

# S3 replay copied verbatim except that the solver tolerance follows TOL_L (default = S3's 1e-9)
using OrdinaryDiffEq, DiffEqCallbacks
function replay(x0, M_tot_fun, delta_fun, W)
    rt = TOL_L[]
    qc = qco.(1:3); xq = zeros(3)
    d0 = delta_fun(0.0); M0 = M_tot_fun(0.0)
    M_now = [M0[k] + qc[k].b1 * d0[k] for k in 1:3]
    t_prev = 0.0; V_prev = zeros(4)
    nslew = nvolt = ncurr = ntick = 0
    bus = Main.BusMod.ControllerBus()
    pp = Main.PlantMod.PlantODEParams(PARAMS, CHI, P1, P2, :adamov, LUGRE, MOTOR, bus)
    function tick!(integ)
        t = integ.t; dt = t - t_prev
        if dt > 0
            for k in 1:3
                e = delta_fun(t)[k]
                xq[k] += dt * (-qc[k].a0 * xq[k] + e)
                M_now[k] = M_tot_fun(t)[k] + (qc[k].b0 - qc[k].b1 * qc[k].a0) * xq[k] + qc[k].b1 * e
            end
        end
        t_prev = t; ntick += 1
        omw = integ.u[9:12]
        V_des = Main.PlantMod.motor_torque_inverse(W2T * SVector{3}(M_now), SVector{4}(omw), MOTOR)
        V4 = dt > 0 ? SVector{4}(V_prev .+ clamp.(Vector(V_des) .- V_prev, -MOTOR.dV_max * dt, MOTOR.dV_max * dt)) :
                      V_des
        bus.v_cmd = V4
        i_now = (Vector(V4) .- MOTOR.Kb .* MOTOR.G .* omw) ./ MOTOR.Ra
        nvolt += maximum(abs.(Vector(V4))) > 0.98 * MOTOR.V_max ? 1 : 0
        ncurr += maximum(abs.(i_now)) > 0.98 * MOTOR.i_max ? 1 : 0
        (dt > 0 && maximum(abs.(Vector(V4) .- V_prev)) > 0.98 * MOTOR.dV_max * dt) && (nslew += 1)
        V_prev .= V4
        return nothing
    end
    cb = PeriodicCallback(tick!, 1 / FS_CB; initial_affect = true)
    saveat = collect(0.0:1 / FS_REP:W)
    prob = ODEProblem(Main.PlantMod.plant_rhs!, copy(x0[1:30]), (0.0, W), pp)
    sol = solve(prob, FBDF(); reltol = rt, abstol = abstol30() .* (rt / 1e-9), saveat = saveat, callback = cb,
                dtmax = 1e-3, maxiters = 10_000_000)
    V = reduce(hcat, [sol(tt)[1:3] for tt in saveat])
    return saveat, V, (nslew = nslew, nvolt = nvolt, ncurr = ncurr, ntick = ntick)
end

rd(a, b) = abs(a - b) / max(abs(b), 1e-300)
function ev_nd_of(p, rec, ref, V0, Tpre)
    sel = findall(>(Tpre), rec.t)
    ev = [begin v = ref.vel(rec.t[k]); sqrt((rec.state[1, k] - v[1])^2 + (rec.state[2, k] - v[2])^2 +
                ((1 + p.Lambda) * (rec.state[3, k] - v[3]))^2) end for k in sel]
    return sqrt(mean(ev .^ 2)) / V0
end

function run_c()
    vr, V0l, winsl = Main.motion("transient", PT.u, PT.nu, PT.beta, PT.Pia)
    r = legacy_run(vr)
    m = Main.run_metrics(r, vr, V0l)
    gl = [(lab, Main.window_gamma(r, t0, V0l; early = false)) for (t0, lab) in winsl]
    p = ND.NDParams(ND.load_base(); mu = 0.5, friction_case = 1, LEGACY_FLAGS...)
    tun = ND.load_tuning(); sc = ND.state_scales(p); tx = p.scales.t_x; Vm = p.scales.V_max
    ref, V0, wins, Tpre = nd_transient(p)
    @assert isapprox(V0 * p.scales.V, V0l; rtol = 1e-12)
    report("## (c) closed loop + gamma-hat (mu = 0.5, case 1, legacy flags)\n")
    report("Point: transient u=$(PT.u), nu=$(PT.nu), beta=$(PT.beta), Pi_a=$(PT.Pia). Reference = legacy S3 re-run with the mixer encoder noise zeroed, no gamma early exit.\n")

    # ---- c1: controller + mixer, teacher forced on the legacy states (no solver involved)
    c = ND.PIDCT_ND(p, tun); n = length(r.t); errV = 0.0
    for k in 1:n-1
        x = r.state[:, k] ./ sc; t = r.t[k] / tx
        k > 1 && ND.step!(c, p, x, ND.sample(ref, p, t), t)
        V = ND.mix_step!(c, p, SVector{4}(x[9:12]))
        errV = max(errV, maximum(abs.(V .* Vm .- r.v_cmd[:, k+1])))
    end
    c1 = errV / maximum(abs.(r.v_cmd)) <= 1e-9
    report(@sprintf("### c1. Controller + mixer, fed the legacy states tick by tick (%d ticks)\nmax voltage difference %.2e V (relative %.2e) -> **%s**\n", n - 1, errV, errV / maximum(abs.(r.v_cmd)), c1 ? "PASS" : "FAIL"))

    # ---- c2: gamma machinery on the identical (legacy) record
    recL = (t = r.t ./ tx, state = r.state ./ sc, Vstar = r.v_cmd ./ Vm)
    c = ND.PIDCT_ND(p, tun)
    report("### c2. gamma-hat code on the identical legacy record\n")
    report(@sprintf("ev_nd on that record: legacy %.12f, ND %.12f (rel %.1e)\n", m.ev_nd, ev_nd_of(p, recL, ref, V0, Tpre), rd(ev_nd_of(p, recL, ref, V0, Tpre), m.ev_nd)))
    report("| window | quantity | legacy | ND | rel. diff |"); report("|---|---|---|---|---|")
    worst_lin = rd(ev_nd_of(p, recL, ref, V0, Tpre), m.ev_nd); worst_g = 0.0
    for ((t0, lab), (_, a)) in zip(wins, gl)
        b = ND.gamma_hat_nd(p, recL, c.lam, t0, 2.0 / tx, V0; abstol = legacy_abstol(p), ff_align = false, q_exact = false, cancel = false)
        for (q, av, bv) in (("gamma_hat", a.ghat, b.ghat), ("gamma_lin", a.glin, b.glin), ("fid", a.fid, b.fid))
            report(@sprintf("| %s | %s | %.10f | %.10f | %.2e |", lab, q, av, bv, rd(bv, av)))
        end
        report(@sprintf("| %s | rejected / probes | %d / %d | %d / %d | |", lab, a.nrej, a.nprobe, b.nrej, b.nprobe))
        worst_lin = max(worst_lin, rd(b.glin, a.glin)); worst_g = max(worst_g, rd(b.ghat, a.ghat))
    end
    report(@sprintf("\nsolver-free quantities (ev_nd, gamma_lin): worst %.2e vs 1e-6 -> **%s**; gamma_hat (two independent replay solves at reltol 1e-9): worst %.2e vs 1e-6 -> **%s**\n",
                    worst_lin, worst_lin <= 1e-6 ? "PASS" : "FAIL", worst_g, worst_g <= 1e-6 ? "PASS" : "FAIL"))

    # ---- c2b: gamma_hat refinement on the identical record
    report("### c2b. gamma-hat refinement (same record; both replay solvers tightened, abstol scaled)\n")
    report("| reltol | window | legacy gamma_hat | ND gamma_hat | rel. diff |"); report("|---|---|---|---|---|")
    for rt in (1e-11, 1e-12)
        TOL_L[] = rt
        for (t0, lab) in winsl
            a = Main.window_gamma(r, t0, V0l; early = false)
            c = ND.PIDCT_ND(p, tun)
            t0n = wins[findfirst(w -> w[2] == lab, wins)][1]
            b = ND.gamma_hat_nd(p, recL, c.lam, t0n, 2.0 / tx, V0; reltol = rt, abstol = legacy_abstol(p) .* (rt / 1e-9), ff_align = false, q_exact = false, cancel = false)
            report(@sprintf("| %.0e | %s | %.10f | %.10f | %.2e |", rt, lab, a.ghat, b.ghat, rd(b.ghat, a.ghat)))
        end
    end
    report("")
    TOL_L[] = 1e-9

    # ---- c3: free-running closed loop, both solvers, refined
    report("### c3. Free-running closed loop, each with its own solver (abstol scaled with reltol)\n")
    report("| reltol | max rel. body-velocity diff | max rel. voltage diff | ev_nd legacy | ev_nd ND | rel. diff |"); report("|---|---|---|---|---|---|")
    for rt in (1e-9, 1e-11, 1e-12)
        TOL_L[] = rt
        rl = rt == 1e-9 ? r : legacy_run(vr)
        ml = Main.run_metrics(rl, vr, V0l)
        c = ND.PIDCT_ND(p, tun)
        rec = ND.simulate_nd(p, ref, ref.T; controller = c, reltol = rt, abstol = legacy_abstol(p) .* (rt / 1e-9))
        k = min(length(rec.t), length(rl.t))
        dv = maximum(abs.(rec.state[1:3, 1:k] .* sc[1:3] .- rl.state[1:3, 1:k])) / maximum(abs.(rl.state[1:3, 1:k]))
        du = maximum(abs.(rec.Vstar[:, 1:k] .* Vm .- rl.v_cmd[:, 1:k])) / maximum(abs.(rl.v_cmd[:, 1:k]))
        e = ev_nd_of(p, rec, ref, V0, Tpre)
        report(@sprintf("| %.0e | %.2e | %.2e | %.10f | %.10f | %.2e |", rt, dv, du, ml.ev_nd, e, rd(e, ml.ev_nd)))
    end
    TOL_L[] = 1e-9
    gmax = maximum(g.ghat for (_, g) in gl)
    report(@sprintf("\nArchived S3 row (noisy mixer, early exit, rounded), for information: ev_nd 0.00681, gamma_hat 0.4194, gamma_lin 1.4311. Noise-free legacy re-run: ev_nd %.5f, gamma_hat %.4f.\n", m.ev_nd, gmax))
    # ---- campaign configuration: completion only ----
    q = ND.NDParams(ND.load_base(); mu = 0.5, friction_case = 2)
    ref2, V02, wins2, _ = nd_transient(q)
    c = ND.PIDCT_ND(q, tun)
    rec = ND.simulate_nd(q, ref2, ref2.T; controller = c)
    g = ND.gamma_hat_nd(q, rec, c.lam, wins2[1][1], 2.0 / q.scales.t_x, V02)
    report(@sprintf("Same point, case 2, both fixes on: completed (%d samples), ramp gamma_hat %.4f, gamma_lin %.4f, fid %.2e.", length(rec.t), g.ghat, g.glin, g.fid))
end
run_c(); save_report("v_c")
