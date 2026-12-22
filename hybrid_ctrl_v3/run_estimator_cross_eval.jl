# The hybrid_ctrl_v2 v4 cross-evaluation, unchanged, on the retuned configs: all 5 seeds on
# train12 and test, noise seeds 101-103.
#
#   julia --project=. -t 8 hybrid_ctrl_v3/run_estimator_cross_eval.jl <old|corrected>
#
# Only the configs folder and the replay data folder differ (redirected in memory).
# Output: hybrid_ctrl_v3/runs_estimator_<old|corrected>/cross_eval/
const VERSION_TAG = ARGS[1]
VERSION_TAG in ("old", "corrected") || error("argument must be old or corrected")
const V2EST = joinpath(@__DIR__, "..", "hybrid_ctrl_v2", "estimator_tuning")

function redirect(src, from, to)
    occursin(from, src) || error("not found: $from")
    return replace(src, from => to)
end

let path = abspath(joinpath(V2EST, "cross_eval_mu0p5_v4.jl"))
    code = redirect(read(path, String),
                    "joinpath(ROOT, \"hybrid_ctrl_v2\", \"runs_estimator_v4_mu0p5_train12\")",
                    "joinpath(ROOT, \"hybrid_ctrl_v3\", \"runs_estimator_$VERSION_TAG\")")
    include_string(Main, code, path)
end

let src = read(joinpath(V2EST, "harness_v2.jl"), String)
    i = first(findfirst("function run_and_log_replay_v2(", src))
    fn = src[i:last(findnext("\nend\n", src, i))]
    Base.include_string(HarnessV2Mod, redirect(fn,
        "\"../data/Simulation_Data_MecanumSlipSpin_LugreAdamov\"", "\"../data/replay_spin_$VERSION_TAG\""))
end

Base.invokelatest(main)
