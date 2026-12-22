#!/usr/bin/env julia
# Replay fidelity and gamma-hat, old (ff_align=false) vs corrected, on selected windows.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "windows.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
LinearAlgebra.BLAS.set_num_threads(1)

function circle(p, u, Pn)
    tx = p.scales.t_x; V = u * ND.vnl_star(p); w = Pn / V; Tw = 4.0 / tx
    k = Dict{String,Any}("a" => p.K * V / w, "ratio" => 1.0, "worbit" => w, "Twarp" => Tw, "theta_e" => 0.0, "psi0" => 0.0,
                         "psi_mode" => "fixed", "n_laps" => w * (Tw / 2 + 4.0 / tx) / 2π)
    return ND.make_ref(:crab_circle, k, p)
end

function main()
    p = plant_for("c0"); tx = p.scales.t_x
    plan = JSON.parsefile(PLAN_PATH)["entries"]
    entry(id) = only(e for e in plan if e["id"] == id)
    case = ARGS[1]
    if startswith(case, "circle")
        u, Pn = case == "circle_slow" ? (0.1, 0.496) : (0.45, 0.329)
        ref = circle(p, u, Pn); wins = [(6.0 / tx, 2.0 / tx, "steady")]
    else
        id, lab = split(case, ":")
        e = entry(id); fam = Symbol(e["family"]); k = Dict{String,Any}(e["knobs_nd"])
        ref0 = ND.make_ref(fam, k, p); all = windows_for(fam, k, ref0, p)
        ref = ND.ends_at_rest(ref0) ? ND.with_rest(ref0, 0.0, 1.5 / tx) : ref0
        wins = lab == "rest_trail" ? [(ref0.T, 1.5 / tx, "rest_trail")] : [w for w in all if w[3] == lab]
    end
    c = ND.PIDCT_ND(p, ND.load_tuning())
    rec = ND.simulate_nd(p, ref, maximum(w[1] + w[2] for w in wins); controller = c)
    for (t0, W, lab) in wins
        wm = window_metrics(p, rec, ref, t0, W)
        rest = window_class(p, ref, t0, W) == "rest"
        for al in (false, true)
            g = rest ? ND.gamma_hat_rest_nd(p, rec, c.lam, t0, W; ff_align = al, q_exact = false, cancel = false) :
                       ND.gamma_hat_nd(p, rec, c.lam, t0, W, wm.V0w_star; ff_align = al, q_exact = false, cancel = false)
            @printf("RES %-34s %-5s aligned=%d fid=%.3e gamma=%.4f glin=%.4f nrej=%d\n", case, rest ? "rest" : "move", al,
                    rest ? g.fid_abs : g.fid, g.ghat, g.glin, g.nrej)
            flush(stdout)
        end
    end
end
main()
