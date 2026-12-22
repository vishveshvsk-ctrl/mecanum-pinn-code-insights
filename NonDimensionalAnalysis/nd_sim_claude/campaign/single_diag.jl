#!/usr/bin/env julia
# Single diagonal leg from rest, and the same legs inside the octagon (history reference).
#   julia --project=. -t 1 nd_sim_claude/campaign/single_diag.jl --com c0 --mode single --heading 45
#   julia --project=. -t 1 nd_sim_claude/campaign/single_diag.jl --com c0 --mode octagon
# single: octagon_ref of SPEC with theta0 = heading, simulated for the first leg only, all states zero
# (wheel angles 0, so the start state is invariant under the 180 deg rotation). gamma-hat is computed
# twice per window: probes as is, and rotated by 180 deg (x, y flipped).
# octagon: the campaign run re-simulated (campaign initial state) to log window-start bristle states;
# gamma columns are NaN there (the campaign values in m_windows.csv reproduce exactly, checked on c0).
# Output: results/m_series_claude/single_diag/<mode>_<com>[_h<heading>].csv (+ .jls trajectory for single)
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "windows.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
using Serialization, LinearAlgebra
LinearAlgebra.BLAS.set_num_threads(1)

argval(f, d) = (i = findfirst(==(f), ARGS)) === nothing ? d : ARGS[i+1]
const COM = argval("--com", "c0")
const MODE = argval("--mode", "single")
const HEADING = parse(Int, argval("--heading", "45"))
const SPEC = "oct_u45_M"

function main()
    plan = JSON.parsefile(PLAN_PATH)
    e = only(filter(x -> x["id"] == SPEC, plan["entries"]))
    k = Dict{String,Any}(e["knobs_nd"])
    MODE == "single" && (k["theta0"] = deg2rad(HEADING))
    p = plant_for(COM); tun = ND.load_tuning()
    ref = ND.make_ref(:octagon, k, p)
    wins = windows_for(:octagon, k, ref, p)
    leg = ref.T / 8
    x0 = nothing; Tsim = ref.T
    if MODE == "single"
        wins = filter(w -> occursin(r"^(up|cruise|down)_1_", w[3]), wins)
        x0 = zeros(30); x0[4] = ref.psi(0.0); Tsim = leg
    else
        wins = filter(w -> occursin(r"_h(045|135|225|315)", w[3]), wins)
    end
    c = ND.PIDCT_ND(p, tun)
    rec = ND.simulate_nd(p, ref, Tsim; controller = c, x0 = x0)
    outdir = joinpath(RESDIR, "single_diag"); mkpath(outdir)
    name = MODE == "single" ? "single_$(COM)_h$(lpad(HEADING, 3, '0'))" : "octagon_$(COM)"
    MODE == "single" && serialize(joinpath(outdir, "$name.jls"), (t = rec.t, state = rec.state, Vstar = rec.Vstar))
    cols = ["mode", "com", "heading", "win", "t0_s", "W_s", "gamma_plus", "gamma_rot", "gamma_lin", "fid",
            "nrej_plus", "nrej_rot", "ibest_plus", "ibest_rot", "etaf_peak", "slip_peak_over_vstr", "ev_nd",
            ["z0_$i" for i in 1:4]..., ["zs0_$i" for i in 1:4]..., ["om_rms_$i" for i in 1:4]...,
            ["slip_mean_$i" for i in 1:4]...]
    open(joinpath(outdir, "$name.csv"), "w") do io
        println(io, join(cols, ","))
        for (t0, W, lab) in wins
            hd = parse(Int, match(r"_h(\d{3})", lab).captures[1])
            win = replace(lab, r"_\d_h\d{3}" => "")
            wm = window_metrics(p, rec, ref, t0, W)
            i0 = searchsortedfirst(rec.t, t0 - 1e-9 * p.dt_mix)
            i1 = searchsortedlast(rec.t, t0 + W + 1e-9 * p.dt_mix)
            x = rec.state[:, i0]
            z0 = [hypot(x[18+i], x[22+i]) for i in 1:4]; zs0 = [x[26+i] for i in 1:4]
            omr = [sqrt(sum(abs2, rec.state[8+i, i0:i1]) / (i1 - i0 + 1)) for i in 1:4]
            sl = zeros(4); idx = i0:10:i1
            for i in idx; sl .+= contact_state(p, view(rec.state, :, i))[2]; end
            sl ./= length(idx) * p.v_hat
            skip = (ghat = NaN, glin = NaN, fid = NaN, nrej = 0, ibest = 0)
            gp = MODE == "single" ? ND.gamma_hat_nd(p, rec, c.lam, t0, W, wm.V0w_star) : skip
            gr = MODE == "single" ?
                 ND.gamma_hat_nd(p, rec, c.lam, t0, W, wm.V0w_star; psign = SVector(-1.0, -1.0, 1.0)) :
                 skip
            vals = Any[MODE, COM, hd, win, t0 * p.scales.t_x, W * p.scales.t_x, gp.ghat, gr.ghat, gp.glin, gp.fid,
                       gp.nrej, gr.nrej, gp.ibest, gr.ibest, wm.etaf_peak, wm.slip_peak_over_vstr, wm.ev_nd,
                       z0..., zs0..., omr..., sl...]
            println(io, join(vals, ",")); flush(io)
            @printf("%s %s h%03d %-12s ghat+ %.4f rot %.4f glin %.4f\n", MODE, COM, hd, win, gp.ghat, gr.ghat, gp.glin)
            flush(stdout)
        end
    end
    println("done")
end
main()
