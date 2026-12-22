#!/usr/bin/env julia
# Analytic (no-slip) feasibility: friction utilisation reachable at ZERO speed-changing acceleration, load from turning only,
# with motor voltage/current utilisation <= 0.95.
#   beta-dot : body-frame velocity direction rotates (centripetal body accel Pn = V*beta_dot)
#   nu       : yaw, nu = h*psidot/V
# "point"  = best instantaneous body direction beta (upper bound; realisable steadily only if Pn = 0)
# "circle" = beta sweeps all 360 deg (crab circle with optional yaw): friction and motor peaks over the whole circle
include(joinpath(@__DIR__, "common.jl"))
const LIM = 0.95
function main()
    for mu in (0.5, 0.3, 0.2)
        base = ND.load_base()
        p = ND.NDParams(base; mu = mu, friction_case = FCASE, aX = 0.0, aY = 0.0); al = ND.alloc_matrices(p); vnl = ND.vnl_star(p)
        @printf("\nmu = %.1f\n  u    V m/s | steady turn (Pn=0): etaf nu beta etaV | circle: etaf nu Pn etaV R_m | best point: etaf nu Pn beta etaV\n", mu)
        for u in (0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9, 1.1, 1.3)
            V = u * vnl
            st = (0.0, 0.0, 0, 0.0); ci = (0.0, 0.0, 0.0, 0.0); pt = (0.0, 0.0, 0.0, 0, 0.0)
            for nu in -8:0.1:8, Pn in -1.5:0.02:1.5
                cmax = 0.0; mmax = 0.0
                for bd in 0:5:355
                    s, c = sincosd(bd)
                    e = ND.inverse_util_nd(p, SVector(V * c, V * s, nu * V), SVector(-Pn * s, Pn * c, 0.0), al)
                    ef = maximum(e.eta_f); m = max(maximum(e.eta_V), maximum(e.eta_I))
                    cmax = max(cmax, ef); mmax = max(mmax, m)
                    if m <= LIM
                        ef > pt[1] && (pt = (ef, nu, Pn, bd, m))
                        Pn == 0 && ef > st[1] && (st = (ef, nu, bd, m))
                    end
                end
                mmax <= LIM && cmax > ci[1] && (ci = (cmax, nu, Pn, mmax))
            end
            # path radius of the circle: world velocity turns at beta_dot + psidot
            Om = (ci[3] / V + p.K * ci[2] * V) / p.scales.t_x
            R = abs(Om) > 0 ? V * p.scales.V / abs(Om) : Inf
            @printf("  %.2f %.2f | %.2f %+.1f %3d %.2f | %.2f %+.1f %+.2f %.2f %.2f | %.2f %+.1f %+.2f %3d %.2f\n",
                    u, V * p.scales.V, st..., ci..., R, pt...)
        end
    end
end
main()
