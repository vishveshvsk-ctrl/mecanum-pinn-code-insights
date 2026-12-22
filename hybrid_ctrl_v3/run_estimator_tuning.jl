# The hybrid_ctrl_v2 v4 ESKF replay tuning, unchanged, on the regenerated replay files.
#
#   julia --project=. -t 1 hybrid_ctrl_v3/run_estimator_tuning.jl <old|corrected> <seed>
#
# Only the replay data folder differs: its default in run_and_log_replay_v2 is redirected in
# memory. Output: hybrid_ctrl_v3/runs_estimator_<old|corrected>/seed<N>/
const VERSION_TAG, SEED = ARGS[1], ARGS[2]
VERSION_TAG in ("old", "corrected") || error("first argument must be old or corrected")
empty!(ARGS); append!(ARGS, ["--seed", SEED, "--out", "hybrid_ctrl_v3/runs_estimator_$VERSION_TAG"])

include(joinpath(@__DIR__, "..", "hybrid_ctrl_v2", "estimator_tuning", "run_estimator_replay_mu0p5_v4.jl"))

let src = read(joinpath(ROOT, "hybrid_ctrl_v2", "estimator_tuning", "harness_v2.jl"), String),
    default = "\"../data/Simulation_Data_MecanumSlipSpin_LugreAdamov\""

    i = first(findfirst("function run_and_log_replay_v2(", src))
    fn = src[i:last(findnext("\nend\n", src, i))]
    occursin(default, fn) || error("data_dir default not found")
    Base.include_string(HarnessV2Mod, replace(fn, default => "\"../data/replay_spin_$VERSION_TAG\""))
end

main()
