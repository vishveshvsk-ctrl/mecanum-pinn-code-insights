# Log-bisection of each spec's knob so that max over COM sets and t* of a-priori eta = target.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "specs.jl"))
include(joinpath(@__DIR__, "windows.jl"))

"Peak a-priori eta of one ref for every plant: (peak per plant, mechanism, wheel of the overall peak)."
function eta_peak(ref, plants::Vector{ND.NDParams}; dt_s = 0.01)
    p0 = plants[1]; dt = dt_s / p0.scales.t_x
    allocs = [ND.alloc_matrices(q) for q in plants]
    peaks = zeros(length(plants))
    for t in 0.0:dt:ref.T
        v = ref.vel(t); a = ND.accel(ref, t)
        for (j, q) in enumerate(plants)
            peaks[j] = max(peaks[j], ND.inverse_util_nd(q, v, a, allocs[j]).eta)
        end
    end
    return peaks
end

function calibrate(spec, plants::Vector{ND.NDParams}; tol = 2e-3, maxit = 40)
    p0 = plants[1]; lo, hi = spec.range
    f(x) = maximum(eta_peak(ND.make_ref(spec.family, nd_knobs(spec, x, p0), p0), plants))
    # orient so that eta grows with s in [0, 1]
    xs(s) = spec.increasing ? exp(log(lo) + s * (log(hi) - log(lo))) : exp(log(hi) - s * (log(hi) - log(lo)))
    e0 = f(xs(0.0))
    e0 >= spec.target && return (x = xs(0.0), status = "floor", eta = e0)
    e1 = f(xs(1.0))
    e1 < spec.target && return (x = xs(1.0), status = "cap", eta = e1)
    a, b = 0.0, 1.0; best = (xs(0.0), e0)
    for _ in 1:maxit
        m = (a + b) / 2; e = f(xs(m)); best = (xs(m), e)
        abs(e - spec.target) < tol * spec.target && break
        e < spec.target ? (a = m) : (b = m)
    end
    return (x = best[1], status = "ok", eta = best[2])
end

function build_plan()
    plants = [p for (_, p) in all_plants()]
    p0 = plants[1]
    plan = Any[]
    for spec in trajectory_specs()
        t0 = time()
        c = calibrate(spec, plants)
        knobs = nd_knobs(spec, c.x, p0)
        ref = ND.make_ref(spec.family, knobs, p0)
        peaks = eta_peak(ref, plants)
        wins = windows_for(spec.family, knobs, ref, p0)
        push!(plan, Dict("id" => spec.id, "family" => String(spec.family), "level" => spec.level,
                         "target" => spec.target, "knob" => spec.knob, "knob_value" => c.x,
                         "knob_range" => collect(spec.range), "calib_status" => c.status,
                         "fixed" => spec.fixed, "knobs_nd" => knobs,
                         "eta_prior_by_com" => Dict(zip(first.(COMS), peaks)),
                         "T_total_nd" => ref.T, "T_total_s" => ref.T * p0.scales.t_x, "n_windows" => length(wins)))
        @printf("%-14s %-6s knob %s = %9.4g  eta %.3f (target %.2f) windows %3d  T %6.1f s  [%.0f s]\n", spec.id, c.status,
                spec.knob, c.x, maximum(peaks), spec.target, length(wins), ref.T * p0.scales.t_x, time() - t0)
        flush(stdout)
    end
    mkpath(RESDIR)
    open(PLAN_PATH, "w") do io
        JSON.print(io, Dict("mu" => MU, "friction_case" => FCASE, "t_x_s" => p0.scales.t_x, "V_ref_m_s" => p0.scales.V,
                            "entries" => plan), 1)
    end
    return plan
end

if abspath(PROGRAM_FILE) == @__FILE__
    build_plan()
end
