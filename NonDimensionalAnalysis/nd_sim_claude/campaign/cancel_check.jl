#!/usr/bin/env julia
# gamma-hat and gamma_lin on selected c0 windows for three definitions:
#   none   cancel = false                         (campaign definition up to 2026-12-08)
#   fixed  cancel = true,  follow_cmd = false     (Coriolis cancellation, command held as recorded)
#   follow cancel = true,  follow_cmd = true      (command re-rotated with heading; tracking error compared; default)
#   julia --project=. -t 1 nd_sim_claude/campaign/cancel_check.jl <run_id> <win,win,...> <move|rest>
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "windows.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
LinearAlgebra.BLAS.set_num_threads(1)

const VARIANTS = (("none", false, false), ("fixed", true, false), ("follow", true, true))

function main()
    p = plant_for("c0"); tx = p.scales.t_x
    id, labs, mode = ARGS[1], split(ARGS[2], ","), ARGS[3]
    e = only(x for x in JSON.parsefile(PLAN_PATH)["entries"] if x["id"] == id)
    fam = Symbol(e["family"]); k = Dict{String,Any}(e["knobs_nd"])
    ref0 = ND.make_ref(fam, k, p)
    ref = ND.ends_at_rest(ref0) ? ND.with_rest(ref0, 0.0, 1.5 / tx) : ref0
    wins = mode == "rest" ? [(ref0.T, 1.5 / tx, "rest_trail")] : [w for w in windows_for(fam, k, ref0, p) if w[3] in labs]
    c = ND.PIDCT_ND(p, ND.load_tuning())
    rec = ND.simulate_nd(p, ref, mode == "rest" ? ref.T : maximum(w[1] + w[2] for w in wins); controller = c)
    out = joinpath(RESDIR, "follow_cmd_pilot"); mkpath(out)
    open(joinpath(out, "$(id)_$(mode).csv"), "w") do io
        println(io, "run_id,win,variant,gamma_hat,gamma_lin,fid,nrej,nprobe")
        for (t0, W, lab) in wins
            wm = window_metrics(p, rec, ref, t0, W)
            for (name, cn, fc) in VARIANTS
                g = mode == "rest" ? ND.gamma_hat_rest_nd(p, rec, c.lam, t0, W; cancel = cn, follow_cmd = fc) :
                                     ND.gamma_hat_nd(p, rec, c.lam, t0, W, wm.V0w_star; cancel = cn, follow_cmd = fc)
                fid = mode == "rest" ? g.fid_abs : g.fid
                println(io, join((id, lab, name, g.ghat, g.glin, fid, g.nrej, g.nprobe), ",")); flush(io)
            end
        end
    end
end
main()
