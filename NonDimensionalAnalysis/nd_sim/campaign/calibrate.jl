# =============================================================================
# nd_sim/campaign/calibrate.jl — log-bisection of each spec's knob so that
# max over the 5 COM sets of max over t* of inverse_util_nd(...).eta equals the
# level target. inverse_util_nd sampled at 100 Hz physical (0.01 s / t_x).
# Unreachable targets clamp to the bound with calib_status floor/cap.
# Output: results/m_series/m_plan.json
# =============================================================================

using JSON, Printf, StaticArrays

if !(@isdefined MSERIES)
    const MSERIES = joinpath(abspath(joinpath(@__DIR__, "..", "..")), "results", "m_series")
end

if !(@isdefined NDParams)
    include(joinpath(@__DIR__, "..", "src", "NDSim.jl"))
    using .NDSim
end
include(joinpath(@__DIR__, "specs.jl"))

"Peak a-priori eta of a reference over its duration, for one plant set."
function eta_prior_peak(p::NDParams, ref, Tstar)
    dt = 0.01 / p.t_x
    best = 0.0; mech_best = ""; wheel_best = 0
    t = 0.0
    while t <= Tstar
        v = SVector(ref.Vx(t), ref.Vy(t), ref.Om(t))
        a = SVector(ref.dVx(t), ref.dVy(t), ref.al(t))
        r = inverse_util_nd(p, v, a)
        if r.eta > best
            best = r.eta; mech_best = r.mechanism; wheel_best = r.binding_wheel
        end
        t += dt
    end
    return (eta=best, mechanism=mech_best, wheel=wheel_best)
end

function eta_over_sets(knob_value, spec, plants, refs_cache)
    eta_max = 0.0
    by_com = Dict{String,Float64}()
    for (label, p) in plants
        ref = get!(refs_cache, (spec.id, label, knob_value)) do
            make_ref(spec.family, ref_knobs(spec, knob_value), p)
        end
        r = eta_prior_peak(p, ref, ref.T_total_star)
        by_com[label] = r.eta
        eta_max = max(eta_max, r.eta)
    end
    return (eta_max=eta_max, by_com=by_com)
end

"Log-bisection of spec.knob to hit spec target over the 5 COM plant sets."
function calibrate(spec, plants)
    target = LEVEL_TARGET[spec.level]
    lo, hi = spec.range
    refs_cache = Dict()
    # monotone direction: find whether eta rises or falls with the knob
    r_lo = eta_over_sets(lo, spec, plants, refs_cache)
    r_hi = eta_over_sets(hi, spec, plants, refs_cache)
    if (r_lo.eta_max > target) && (r_hi.eta_max > target)
        # unreachable (target below the range): clamp to the nearer (gentler) bound
        return r_hi.eta_max <= r_lo.eta_max ?
               (knob=hi, calib_status="cap", eta=r_hi.eta_max, by_com=r_hi.by_com) :
               (knob=lo, calib_status="floor", eta=r_lo.eta_max, by_com=r_lo.by_com)
    end
    if (r_lo.eta_max < target) && (r_hi.eta_max < target)
        # unreachable (target above the range): clamp to the nearer bound
        return r_hi.eta_max >= r_lo.eta_max ?
               (knob=hi, calib_status="cap", eta=r_hi.eta_max, by_com=r_hi.by_com) :
               (knob=lo, calib_status="floor", eta=r_lo.eta_max, by_com=r_lo.by_com)
    end
    increasing = r_hi.eta_max > r_lo.eta_max
    for _ in 1:40
        mid = sqrt(lo * hi)
        eta_mid = eta_over_sets(mid, spec, plants, refs_cache).eta_max
        if increasing
            eta_mid >= target ? (hi = mid) : (lo = mid)
        else
            eta_mid >= target ? (lo = mid) : (hi = mid)
        end
        (hi - lo) / mid < 1e-4 && break
    end
    knob = sqrt(lo * hi)
    r = eta_over_sets(knob, spec, plants, refs_cache)
    return (knob=knob, calib_status="ok", eta=r.eta_max, by_com=r.by_com)
end

"""
    build_m_plan(; mu=0.5, case=2) -> Vector{Dict}

Calibrate all 41 specs against the 5 COM plant sets; returns the plan entries.
"""
function build_m_plan(; mu::Float64=0.5, case::Int=2)
    base = load_base_toml()
    plants = Dict{String,NDParams}()
    for (label, com) in COM_SETS
        plants[label] = NDParams(base; mu=mu, friction_case=case,
                                 aX=com[1], aY=com[2],
                                 fix_roller_sign=true, fix_yaw_arm=true)
    end
    ref_p = plants["c0"]
    plan = []
    for spec in trajectory_specs()
        r = calibrate(spec, plants)
        knob_nd = knob_to_nd(spec, r.knob, ref_p)
        entry = Dict{String,Any}(
            "id" => spec.id,
            "family" => string(spec.family),
            "level" => spec.level,
            "target" => LEVEL_TARGET[spec.level],
            "knob" => string(spec.knob),
            "knob_value" => r.knob,
            "knob_nd" => knob_nd,
            "knob_range" => [spec.range[1], spec.range[2]],
            "calib_status" => r.calib_status,
            "eta_prior" => r.eta,
            "eta_prior_by_com" => r.by_com,
            "fixed_knobs" => Dict(string(k) => v for (k, v) in spec.knobs),
            "T_total_s" => make_ref(spec.family, ref_knobs(spec, r.knob), ref_p).T_total_star * ref_p.t_x,
            "n_windows" => 0)
        push!(plan, entry)
    end
    return plan
end

"Knob value in ND units (t* / V* conventions of the generator input)."
knob_to_nd(spec, value, p::NDParams) =
    spec.family == :octagon ? value / p.t_x :
    spec.family in (:circle, :crab_ellipse, :tangent_ellipse) ? value * p.t_x :
    spec.family == :coupled_vomega ? value / p.V_ref :
    spec.family == :spin_creep ? value * p.t_x : value

# ---- driver: write results/m_series/m_plan.json ----
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    include(joinpath(@__DIR__, "windows.jl"))
    t0 = time()
    plan = build_m_plan(; mu=0.5, case=2)
    # fill n_windows from the window rules
    ref_p = NDParams(load_base_toml(); mu=0.5, friction_case=2, aX=0.0, aY=0.0,
                     fix_roller_sign=true, fix_yaw_arm=true)
    for e in plan
        spec = (id=e["id"], family=Symbol(e["family"]), level=e["level"],
                knobs=Dict{Symbol,Any}(Symbol(k) => v for (k, v) in e["fixed_knobs"]),
                knob=Symbol(e["knob"]), range=(e["knob_range"][1], e["knob_range"][2]))
        ref = make_ref(spec.family, ref_knobs(spec, e["knob_value"]), ref_p)
        e["n_windows"] = length(windows_for(spec.family, ref_knobs(spec, e["knob_value"]), ref, ref_p))
        e["T_total_s"] = ref.T_total_star * ref_p.t_x
    end
    mkpath(MSERIES)
    open(joinpath(MSERIES, "m_plan.json"), "w") do io
        JSON.print(io, plan, 2)
    end
    n_floor = count(e -> e["calib_status"] == "floor", plan)
    n_cap = count(e -> e["calib_status"] == "cap", plan)
    @printf("m_plan.json: %d entries (%d ok, %d floor, %d cap) in %.1f s\n",
            length(plan), length(plan) - n_floor - n_cap, n_floor, n_cap, time() - t0)
end
