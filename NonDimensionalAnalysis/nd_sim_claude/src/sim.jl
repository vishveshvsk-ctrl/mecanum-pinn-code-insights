# Closed-loop / open-loop simulation.

"ND absolute tolerances per state (reltol 1e-9)."
function abstol_nd()
    at = fill(1e-9, 30)
    at[4] = 1e-7
    at[5:8] .= 1e-8
    at[17:18] .= 1e-7
    at[19:30] .= 1e-7      # bristles, relative to z^ ~ 1
    return at
end

"""
    simulate_nd(p, ref, Tstar; controller=nothing, Vstar_open=nothing, x0=nothing,
                log_every=1, reltol=1e-9, abstol=abstol_nd())

One periodic callback at the mixer rate: log the sample (voltage applied in the PREVIOUS
period), run the PID at its rate (first update after one period, as in the legacy
scheduler), then the mixer and slew. The oracle is the true state, noise free.
Open loop: `Vstar_open(t*) -> SVector{4}` held over each mixer period.

Returns (t, state[30,n], Vstar[4,n], diag=(t, g, guard, vcmd, I, aref)).
"""
function simulate_nd(p::NDParams, ref, Tstar::Float64; controller = nothing, Vstar_open = nothing,
                     x0 = nothing, log_every::Int = 1, reltol = 1e-9, abstol = abstol_nd())
    (controller === nothing) != (Vstar_open === nothing) ||
        error("give exactly one of controller / Vstar_open")
    u0 = zeros(30)
    if x0 === nothing
        ref === nothing || (u0[4] = ref.psi(0.0))
        u0[5:8] .= 0.1
    else
        u0 .= x0
    end
    inp = PlantInput(p)
    n_est = floor(Int, Tstar / p.dt_mix / log_every) + 2
    T = Float64[]; X = SVector{30,Float64}[]; Vl = SVector{4,Float64}[]
    sizehint!(T, n_est); sizehint!(X, n_est); sizehint!(Vl, n_est)
    dg = (t = Float64[], g = Float64[], guard = Bool[], vcmd = SVector{3,Float64}[], I = SVector{3,Float64}[],
          aref = SVector{3,Float64}[])
    pid_every = round(Int, p.dt_pid / p.dt_mix)
    pid_every >= 1 && isapprox(pid_every * p.dt_mix, p.dt_pid; rtol = 1e-9) ||
        error("PID period must be an integer multiple of the mixer period")
    tick = Ref(0)
    cb = let controller = controller, Vstar_open = Vstar_open
        affect! = function (integ)
            t = integ.t; u = integ.u; k = tick[]
            if k % log_every == 0
                push!(T, t); push!(X, SVector{30,Float64}(u)); push!(Vl, inp.V)
            end
            if controller === nothing
                inp.V = SVector{4,Float64}(Vstar_open(t))
            else
                if k > 0 && k % pid_every == 0
                    d = step!(controller, p, u, sample(ref, p, t), t)
                    push!(dg.t, t); push!(dg.g, d.g); push!(dg.guard, d.guard)
                    push!(dg.vcmd, d.vcmd); push!(dg.I, controller.I); push!(dg.aref, d.aref)
                end
                inp.V = mix_step!(controller, p, SVector(u[9], u[10], u[11], u[12]))
            end
            tick[] += 1
            return nothing
        end
        PeriodicCallback(affect!, p.dt_mix; initial_affect = true, save_positions = (false, false))
    end
    prob = ODEProblem(plant_rhs_nd!, u0, (0.0, Tstar), inp)
    tstops = ref === nothing ? Float64[] : filter(t -> 0 < t < Tstar, ref.tstops)
    sol = solve(prob, FBDF(); reltol = reltol, abstol = abstol, callback = cb, tstops = tstops,
                dtmax = p.dt_mix, maxiters = 50_000_000, save_everystep = false, save_start = false,
                dense = false)
    SciMLBase_success(sol) || error("ODE solve failed: $(sol.retcode) at t*=$(sol.t[end])")
    state = Matrix{Float64}(undef, 30, length(X)); Vm = Matrix{Float64}(undef, 4, length(X))
    @inbounds for j in eachindex(X)
        state[:, j] .= X[j]; Vm[:, j] .= Vl[j]
    end
    return (t = T, state = state, Vstar = Vm, diag = dg)
end

SciMLBase_success(sol) = Symbol(sol.retcode) in (:Success, :Default)
