#!/usr/bin/env julia
# =============================================================================
# rest_campaign.jl — rest-window gamma-hat campaign (rest protocol port of
# nd_sim_claude/REST_GAMMA_SPEC.md). One process per (COM label, shard).
#
#   julia --project=<NDROOT> nd_sim/campaign/rest_campaign.jl \
#       --com c0|w1..w4 --shard k --nshards n [--ids 1 7 ...] [--smoke] [--no-legacy]
#
# Every plan entry is re-simulated with 1.5 s of standstill before the motion
# and, if the reference ends at rest, 1.5 s after it (with_rest). Only the rest
# windows are scored: the rest protocol (amplitudes as fractions of v_str,
# absolute fit error, amplitude sweep) and, unless --no-legacy, the motion
# protocol (V0w-floor amplitudes) for comparison. The cold-start lead window is
# identical for every spec, so it is scored once per COM, on the first plan
# entry. Output: results/m_series/rest/<com>/rest_windows_shard<k>.csv
# =============================================================================
using Serialization, SHA, Dates, JSON, StaticArrays, Printf, LinearAlgebra

const NDROOT = abspath(joinpath(@__DIR__, "..", ".."))
const NDSIMDIR = joinpath(NDROOT, "nd_sim")
const MSERIES = joinpath(NDROOT, "results", "m_series")
const REPO = abspath(joinpath(NDROOT, ".."))

include(joinpath(NDSIMDIR, "src", "NDSim.jl"))
using .NDSim
include(joinpath(@__DIR__, "specs.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
LinearAlgebra.BLAS.set_num_threads(1)

argval(flag, default) = (i = findfirst(==(flag), ARGS)) === nothing ? default : ARGS[i + 1]
const COM_LABEL = argval("--com", "c0")
const SHARD = parse(Int, argval("--shard", "0"))
const NSHARDS = parse(Int, argval("--nshards", "1"))
const SMOKE = "--smoke" in ARGS
const LEGACY = !("--no-legacy" in ARGS)
const IDS = let i = findfirst(==("--ids"), ARGS)
    if i === nothing
        Int[]
    else
        j = i + 1; vals = Int[]
        while j <= length(ARGS) && !startswith(ARGS[j], "--")
            push!(vals, parse(Int, ARGS[j])); j += 1
        end
        vals
    end
end
const T_REST_S = 1.5

COM_SETS_RUN = Dict("c0" => (0.0, 0.0), "w1" => (0.0772, 0.0493),
                    "w2" => (0.0772, -0.0493), "w3" => (-0.0772, 0.0493),
                    "w4" => (-0.0772, -0.0493))
COM_LABEL in keys(COM_SETS_RUN) || error("unknown --com $COM_LABEL")

const AMP_COLS = ["g_a" * replace(string(a), "." => "p") for a in REST_AMPS]
const COLS = vcat(["run_id", "family", "com_label", "level", "calib_status", "win_label",
                   "t0_s", "W_s", "slip_peak_over_vstr", "etaf_peak", "ev_nd", "ev_rest",
                   "rest", "bin", "V0w_star", "gamma_hat_rest"], AMP_COLS,
                  ["gamma_lin", "rho", "gamma_cell", "fid_abs", "nprobe", "nrej",
                   "rej_slew", "rej_volt", "rej_curr",
                   "gamma_hat_legacy", "fid_legacy", "nrej_legacy", "nprobe_legacy", "wall_s"])

fmt(x::AbstractFloat) = isnan(x) ? "NaN" : @sprintf("%.10g", x)
fmt(x::Bool) = string(Int(x))
fmt(x) = string(x)
row(d) = join((fmt(get(d, Symbol(c), "NaN")) for c in COLS), ",")

function add_gamma_cols!(d, g, l)
    (isfinite(g) && isfinite(l) && l > 0) || return d
    d[:rho] = g / l
    d[:gamma_cell] = "\"lin" * (l < 1 ? "<1" : ">=1") * ",hat" * (g > 1 ? ">1" : "<1") * "\""
    return d
end

function spec_like(e)
    (id=e["id"], family=Symbol(e["family"]), level=e["level"],
     knobs=Dict{Symbol,Any}(Symbol(k) => v for (k, v) in e["fixed_knobs"]),
     knob=Symbol(e["knob"]), range=(e["knob_range"][1], e["knob_range"][2]))
end

function main()
    plan = JSON.parsefile(joinpath(MSERIES, "m_plan.json"))
    sha_plan = bytes2hex(sha256(read(joinpath(MSERIES, "m_plan.json"))))
    if SMOKE
        fam_first = Dict{String,Int}()
        for e in plan
            if !haskey(fam_first, e["family"]) || e["id"] < fam_first[e["family"]]
                fam_first[e["family"]] = e["id"]
            end
        end
        plan = [e for e in plan if e["id"] in values(fam_first)]
    elseif !isempty(IDS)
        plan = [e for e in plan if e["id"] in IDS]
    end
    mine = [e for (k, e) in enumerate(plan) if (k - 1) % NSHARDS == SHARD]
    outdir = joinpath(MSERIES, "rest", COM_LABEL); mkpath(outdir)
    tag = SMOKE ? "_smoke" : ""
    io = open(joinpath(outdir, "rest_windows_shard$(SHARD)$(tag).csv"), "w")
    git_commit = (try readchomp(`git -C $REPO rev-parse HEAD`) catch; "unknown"; end)
    println(io, "# rest protocol; git=$git_commit plan_sha256=$(sha_plan[1:12]) " *
                "T_rest_s=$T_REST_S amps_over_vstr=$(collect(REST_AMPS)) legacy=$LEGACY " *
                "com=$COM_LABEL date=$(Dates.now())")
    println(io, join(COLS, ","))

    base = load_base_toml()
    com = COM_SETS_RUN[COM_LABEL]
    pnd = NDParams(base; mu=0.5, friction_case=2, aX=com[1], aY=com[2],
                   fix_roller_sign=true, fix_yaw_arm=true)
    tuning = load_pid_tuning()
    first_id = JSON.parsefile(joinpath(MSERIES, "m_plan.json"))[1]["id"]
    @printf("rest_campaign: com=%s shard %d/%d, %d entries\n", COM_LABEL, SHARD, NSHARDS, length(mine))
    flush(stdout)

    for e in mine
        spec = spec_like(e)
        run_id = @sprintf("m%02d_%s_%s", spec.id, spec.family, spec.level)
        base_cols = Dict{Symbol,Any}(:run_id => run_id, :family => string(spec.family),
                                     :com_label => COM_LABEL, :level => spec.level,
                                     :calib_status => e["calib_status"])
        try
            knobs = ref_knobs(spec, e["knob_value"])
            ref0 = make_ref(spec.family, knobs, pnd)
            Tr = T_REST_S / pnd.t_x
            trail = ends_at_rest(ref0) ? Tr : 0.0
            wins = Tuple{String,Float64,Float64}[]
            spec.id == first_id && push!(wins, ("rest_lead_cold", 0.0, Tr))
            trail > 0 && push!(wins, ("rest_trail", Tr + ref0.T_total_star, trail))
            if isempty(wins)
                @printf("%s: reference ends moving, no rest window\n", run_id); flush(stdout)
                continue
            end
            ref = with_rest(ref0, Tr, trail)
            ctl = PIDCT_ND(pnd, tuning)
            rec = simulate_nd(pnd, ref, ref.T_total_star; log_rate_hz=1000.0, controller=ctl)
            for (lab, t0, W) in wins
                d = copy(base_cols)
                d[:win_label] = lab; d[:t0_s] = t0 * pnd.t_x; d[:W_s] = W * pnd.t_x
                tw = time()
                try
                    wm = window_metrics(pnd, rec, ref, t0, W)
                    for kk in (:slip_peak_over_vstr, :etaf_peak, :ev_nd, :ev_rest, :rest,
                               :bin, :V0w_star)
                        d[kk] = getproperty(wm, kk)
                    end
                    g = gamma_hat_rest_nd(pnd, rec, t0, W, ctl.lam_star)
                    d[:gamma_hat_rest] = g.ghat; d[:gamma_lin] = g.glin
                    add_gamma_cols!(d, g.ghat, g.glin)
                    d[:fid_abs] = g.fid_abs; d[:nprobe] = g.nprobe; d[:nrej] = g.nrej
                    d[:rej_slew] = g.rej.slew; d[:rej_volt] = g.rej.volt; d[:rej_curr] = g.rej.curr
                    for (j, col) in enumerate(AMP_COLS); d[Symbol(col)] = g.g_amp[j]; end
                    if LEGACY
                        gl = gamma_hat_nd(pnd, rec, t0, W, wm.V0w_star, ctl.lam_star)
                        d[:gamma_hat_legacy] = gl.ghat; d[:fid_legacy] = gl.fid
                        d[:nrej_legacy] = gl.nrej; d[:nprobe_legacy] = gl.nprobe
                    end
                catch err
                    d[:bin] = "run_failed"
                    @warn "rest window failed" run_id lab exception = (err, catch_backtrace())
                end
                d[:wall_s] = time() - tw
                println(io, row(d)); flush(io)
                @printf("%s %s: gamma_rest %s (%.0f s)\n", run_id, lab, fmt(get(d, :gamma_hat_rest, NaN)), d[:wall_s])
                flush(stdout)
            end
        catch err
            @warn "run failed" run_id exception = (err, catch_backtrace())
            println(io, row(merge(base_cols, Dict{Symbol,Any}(:win_label => "run", :bin => "run_failed"))))
            flush(io)
        end
        GC.gc()
    end
    close(io)
    println("rest_campaign: com=$COM_LABEL shard $SHARD done.")
end
main()
