#!/usr/bin/env julia
# Mirror / rotation test of single diagonal legs on c0.
#   mirror_test.jl <tag> <heading_deg> <wiggle_sign> <theta_wheels> <px> <py> <ppsi>
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "windows.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
using Serialization
LinearAlgebra.BLAS.set_num_threads(1)

function main()
    tag = ARGS[1]; hd = parse(Int, ARGS[2])
    ws, th, px, py, pp = parse.(Float64, ARGS[3:7])
    plan = JSON.parsefile(PLAN_PATH)
    e = only(filter(x -> x["id"] == "oct_u45_M", plan["entries"]))
    k = Dict{String,Any}(e["knobs_nd"])
    k["theta0"] = deg2rad(hd); k["wiggle"] *= ws
    p = plant_for("c0"); ref = ND.make_ref(:octagon, k, p)
    wins = filter(w -> occursin(r"^(up|cruise|down)_1_", w[3]), windows_for(:octagon, k, ref, p))
    x0 = zeros(30); x0[4] = ref.psi(0.0); x0[5:8] .= th
    c = ND.PIDCT_ND(p, ND.load_tuning())
    rec = ND.simulate_nd(p, ref, ref.T / 8; controller = c, x0 = x0)
    outdir = joinpath(RESDIR, "mirror_test"); mkpath(outdir)
    serialize(joinpath(outdir, "$tag.jls"), (t = rec.t, state = rec.state, Vstar = rec.Vstar))
    open(joinpath(outdir, "$tag.csv"), "w") do io
        println(io, "tag,win,gamma,gamma_lin,nrej,ibest")
        for (t0, W, lab) in wins
            wm = window_metrics(p, rec, ref, t0, W)
            g = ND.gamma_hat_nd(p, rec, c.lam, t0, W, wm.V0w_star; psign = SVector(px, py, pp))
            println(io, join((tag, replace(lab, r"_\d_h\d{3}" => ""), g.ghat, g.glin, g.nrej, g.ibest), ",")); flush(io)
        end
    end
    println("done")
end
main()
