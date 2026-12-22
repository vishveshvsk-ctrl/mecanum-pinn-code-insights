#!/usr/bin/env julia
# Analytic no-slip utilisation map (eta_f, eta_V, eta_I per wheel) on c0, mu=0.5, case 2.
# u = V0/v_nl, nu = h*Omega0/V0, beta = body-frame direction, Pia = signed speed-change demand a/(mu g)
# (negative = braking); yaw acceleration alpha* = nu*Pia, so the yaw rate scales with the speed.
include(joinpath(@__DIR__, "common.jl"))
const OUT = joinpath(RESDIR, "etaf_sweep")
function point(p, al, u, nu, beta, pia)
    V = u * ND.vnl_star(p); c, s = cos(beta), sin(beta)
    e = ND.inverse_util_nd(p, SVector(V * c, V * s, nu * V), SVector(pia * c, pia * s, nu * pia), al)
    return maximum(e.eta_f), maximum(e.eta_V), maximum(e.eta_I), argmax(e.eta_f)
end
function main()
    p = plant_for("c0"); al = ND.alloc_matrices(p)
    us = [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75]
    nus = [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0]
    betas = 0:15:345
    pias = vcat(-1.2:0.01:-0.01, 0.0:0.01:1.2)
    open(joinpath(OUT, "etaf_map.csv"), "w") do io
        println(io, "u,nu,beta_deg,Pia,etaf,etaV,etaI,wheel")
        for u in us, nu in nus, b in betas, a in pias
            ef, ev, ei, w = point(p, al, u, nu, deg2rad(b), a)
            println(io, join((u, nu, b, round(a; digits = 2), ef, ev, ei, w), ","))
        end
    end
    println("# first |Pia| at which eta_f reaches 1, and eta_V there (nu = 0)")
    for u in us, b in (0, 45, 90), sg in (1, -1)
        a = findfirst(x -> point(p, al, u, 0.0, deg2rad(b), sg * x)[1] >= 1, 0.0:0.005:2.0)
        a === nothing && continue
        x = (0.0:0.005:2.0)[a]; ef, ev, ei, _ = point(p, al, u, 0.0, deg2rad(b), sg * x)
        @printf("u %.2f beta %2d %s Pia* %.3f etaV %.2f etaI %.2f %s\n", u, b, sg > 0 ? "accel" : "brake", x, ev, ei,
                max(ev, ei) < 1 ? "FRICTION FIRST" : "motor binds first")
    end
    println("# steady turning (Pia = 0): highest eta_f with eta_V, eta_I < 0.98")
    for nu in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
        best = (0.0, 0.0, 0.0, 0)
        for u in 0.01:0.005:1.0, b in 0:15:345
            ef, ev, ei, _ = point(p, al, u, nu, deg2rad(b), 0.0)
            max(ev, ei) < 0.98 && ef > best[1] && (best = (ef, u, ev, b))
        end
        @printf("nu %.2f: max eta_f %.2f at u %.3f beta %d (etaV %.2f)\n", nu, best...)
    end
end
main()
