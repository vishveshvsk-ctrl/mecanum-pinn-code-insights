# =============================================================================
# nd_sim/src/sim.jl — simulate_nd: closed-loop / open-loop ND simulation
#
# Oracle feedback by direction (user decision, 2026-12-02): the controller
# reads the true plant state directly — no sensor callback, no noise stream.
# The periodic callback runs at the legacy mixer rate (1 kHz): controller step
# (from the second tick on, matching the legacy PID callback's
# initial_affect=false), then mixer + slew. Solver FBDF, per-state ND
# tolerances (body/wheel 1e-9, bristles 1e-7), dtmax = mixer period.
# =============================================================================

using OrdinaryDiffEq, DiffEqCallbacks

"""
    simulate_nd(p::NDParams, ref, Tstar; log_rate_hz=1000.0, controller=nothing,
                Vstar_open=nothing) -> NamedTuple

Closed loop (controller::PIDCT_ND) or open loop (Vstar_open(t*) -> SVector{4}).
Returns (t, state[30,n], Vstar[4,n], diag) with diag the per-controller-tick
logs (t_pid, g, guard, i_sat) and the controller itself (for W/vcmd logs).
"""
function simulate_nd(p::NDParams, ref, Tstar::Float64; log_rate_hz::Float64=1000.0,
                     controller=nothing, Vstar_open=nothing, dtmax_factor::Float64=1.0,
                     ret_sol::Bool=false, x0=nothing)
    u0 = if x0 !== nothing
        Vector{Float64}(x0)
    else
        ref === nothing && error("simulate_nd: ref may be nothing only with an explicit x0")
        u = zeros(30)
        u[4] = ref.psi(0.0)
        u[5:8] .= 0.1
        u
    end
    inp = NDPlantInput(p)

    dt_mix = controller === nothing ? 1e-3 / p.t_x : controller.dt_mix_star
    log_every = max(1, round(Int, 1.0 / (log_rate_hz * p.t_x) / dt_mix))

    tlog = Float64[]
    sizehint!(tlog, ceil(Int, Tstar / (dt_mix * log_every)) + 2)
    Xlog = Float64[]   # filled as 30 x n column-major
    Vlog = Float64[]

    tick = Ref(0)
    function on_tick!(integ)
        tick[] += 1
        if controller !== nothing && tick[] > 1
            r = step!(controller, p, integ.u, ref, integ.t)
            inp.Vstar .= r.Vstar
        elseif Vstar_open !== nothing
            inp.Vstar .= Vstar_open(integ.t)
        end
        if (tick[] - 1) % log_every == 0
            push!(tlog, integ.t)
            append!(Xlog, Vector(integ.u))
            append!(Vlog, Vector(inp.Vstar))
        end
        return nothing
    end
    cb = PeriodicCallback(on_tick!, dt_mix; initial_affect=true)

    prob = ODEProblem(plant_rhs_nd!, u0, (0.0, Tstar), inp)
    sol = solve(prob, FBDF(); reltol=1e-9, abstol=abstol_nd(p),
                saveat=0.0:dt_mix:Tstar,
                tstops=(ref === nothing ? Float64[] : ref.tstops_star), callback=cb,
                dtmax=dt_mix * dtmax_factor, maxiters=10_000_000)
    n = length(tlog)
    state = reshape(Xlog, 30, n)
    Vv = reshape(Vlog, 4, n)
    diag = if controller !== nothing
        (t_pid = collect(1:length(controller.gamma_log)) .* controller.dt_ctl_star,
         g = copy(controller.gamma_log), guard = copy(controller.guard_hit_log),
         i_sat = copy(controller.i_sat_log))
    else
        (t_pid = Float64[], g = Float64[], guard = Bool[], i_sat = Bool[])
    end
    return (t=tlog, state=state, Vstar=Vv, diag=diag, controller=controller, sol=ret_sol ? sol : nothing)
end
