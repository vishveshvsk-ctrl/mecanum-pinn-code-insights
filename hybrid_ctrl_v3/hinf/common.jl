# Shared setup for the H-infinity work: the closed-loop-through-ESKF library with the
# corrected controllers and the corrected frozen estimator (seed 4). The v2 file is read and
# redirected in memory, as in ../run_eval.jl; nothing in hybrid_ctrl_v2 is edited.
const HREPO = abspath(joinpath(@__DIR__, "..", ".."))

let path = joinpath(HREPO, "hybrid_ctrl_v2", "eval_controllers_eskf_v3.jl")
    src = read(path, String)
    for (from, to) in ("\"hybrid_ctrl_v2\", \"tune_controller_v2.jl\"" => "\"hybrid_ctrl_v3\", \"tune_controller_v2.jl\"",
                       "\"hybrid_ctrl_v2\", \"runs_estimator_v4_mu0p5_train12\"" => "\"hybrid_ctrl_v3\", \"runs_estimator_corrected\"")
        occursin(from, src) || error("not found in v2 script: $from")
        src = replace(src, from => to)
    end
    include_string(Main, src, path)
end

using StaticArrays, Serialization

"PI-FF gains of the corrected clean-tuned winner (seed 3)."
function piff_kw()
    g = JSON.parsefile(joinpath(HREPO, "hybrid_ctrl_v3", "runs_pid", "seed3", "pid_v2_ct_clean", "best_config.json"))["best_gains"]
    (lam_inner_x=g["lam_inner_x"], lam_inner_y=g["lam_inner_y"], lam_inner_psi=g["lam_inner_psi"],
     N=g["N"], feedforward=g["feedforward"])
end
