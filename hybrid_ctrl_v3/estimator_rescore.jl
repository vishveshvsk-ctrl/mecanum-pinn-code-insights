# Checks the regenerated replay files and scores the saved (adopted) ESKF gains on them.
#   1. which contact spin-rate sign each file set was made with
#   2. how far the corrected trajectories are from the old-sign ones
#   3. seed4 gains on both sets, scored as in cross_eval_mu0p5_v4.jl (noise seeds 101-103)
#      and as in tuning (noise seed 4, train12; saved value 2.5818)
#
#   julia --project=. hybrid_ctrl_v3/estimator_rescore.jl
include(joinpath(@__DIR__, "..", "hybrid_ctrl_v2", "estimator_tuning", "run_estimator_replay_mu0p5_v4.jl"))
using Arrow, Printf
using Statistics: mean

const DATA = Dict("old" => joinpath(ROOT, "..", "data", "replay_spin_old"),
                  "corrected" => joinpath(ROOT, "..", "data", "replay_spin_corrected"))

# sawtooth_approx comes from run_one.jl, loaded by the include above

files = sort(filter(f -> endswith(f, ".arrow"), readdir(DATA["old"])))
delta = [-pi/4, pi/4, pi/4, -pi/4]
println("columns: ", join(propertynames(Arrow.Table(joinpath(DATA["old"], files[1])))[1:20], " "))

println("\n--- spin sign in the files (max |residual| of stored wz, rad/s)")
for v in ("old", "corrected")
    r = Dict(+1 => 0.0, -1 => 0.0)
    for f in files, k in 1:4
        t = Arrow.Table(joinpath(DATA[v], f))
        th = sawtooth_approx.(collect(getproperty(t, Symbol("theta$k"))))
        g = collect(getproperty(t, Symbol("gamma$k")))
        wz = collect(getproperty(t, Symbol("wz_$k")))
        for s in (+1, -1)
            r[s] = max(r[s], maximum(abs.(wz .- t.psi_dot .- s .* g .* sin.(th) .* cos(delta[k]))))
        end
    end
    @printf("%-10s psi+g*s*c: %.2e    psi-g*s*c: %.2e\n", v, r[+1], r[-1])
end

println("\n--- corrected minus old trajectory (RMS)")
for f in files
    a = Arrow.Table(joinpath(DATA["old"], f)); b = Arrow.Table(joinpath(DATA["corrected"], f))
    n = min(length(a.time), length(b.time))
    d(c) = sqrt(mean(abs2, getproperty(b, c)[1:n] .- getproperty(a, c)[1:n]))
    @printf("%-32s Vx %.2e  Vy %.2e m/s   yaw rate %.2e rad/s   pos %.2e m\n",
            split(f, "_mu_")[1], d(:Vx), d(:Vy), d(:psi_dot), hypot(d(:Xo), d(:Yo)))
end

keys_ = (:P0_vel, :P0_yaw, :P0_heading, :P0_bias_acc, :P0_bias_gyro, :P0_slip, :P0_pos, :P0_alpha,
         :pose_Qn_heading, :pose_Qn_pos, :alpha_acc, :alpha_yaw, :grip_slip_scale, :r_boost,
         :slip_R_inflate, :q_alpha)
gains = JSON.parsefile(joinpath(ROOT, "hybrid_ctrl_v2", "runs_estimator_v4_mu0p5_train12",
                                "seed4", "best_config.json"))["best_gains"]
est_cfg = merge(NamedTuple{keys_}(Tuple(Float64(gains[string(k)]) for k in keys_)), (use_dhat = false,))

function score(dir, tier, ns)
    logs = map(trajset(tier, "trajectory_files_run_0p5_main")) do tr
        tr2 = merge(tr, (profile = HarnessV2Mod._toml_to_profile(tr.profile_toml),))
        suite = build_suite(:realistic; seed = ns, flow = true, fix_tier = :docking)
        run_and_log_replay_v2(est_cfg, tr2, suite; seed = ns, data_dir = dir, builder = BUILDER)
    end
    return estimator_objective_abs_v2(logs)
end

println("\n--- saved seed4 gains")
for v in ("old", "corrected")
    for tier in (:train12, :test)
        m = [score(DATA[v], tier, ns) for ns in (101, 102, 103)]
        a(f) = mean(getfield.(m, f))
        @printf("%-10s %-8s score %.4f  vel %.3f mm/s  inslip %.3f  rate %.3f mrad/s  pos %.3f mm  head %.3f mrad\n",
                v, tier, a(:score), 1e3a(:vel_rmse), 1e3a(:inslip_vel_rmse), 1e3a(:rate_rmse),
                1e3a(:pos_rmse), 1e3a(:heading_rmse))
    end
    @printf("%-10s train12 at tuning noise seed 4: %.4f\n", v, score(DATA[v], :train12, 4).score)
end
println("saved: train12 2.6637, test 2.8483 (noise 101-103); tuning seed4 2.5818")
