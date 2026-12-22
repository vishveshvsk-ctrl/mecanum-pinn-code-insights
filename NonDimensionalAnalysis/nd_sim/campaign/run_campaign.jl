#!/usr/bin/env julia
# =============================================================================
# run_campaign.jl — one process per (COM label, shard) of the M-series.
#
#   julia --project=NonDimensionalAnalysis nd_sim/campaign/run_campaign.jl \
#       --com c0 --shard 0 --nshards 5 [--ids 1 7 ...] [--smoke] [--out v2]
#
# v2 (2026-12-04, port of nd_sim_claude v2): each window is classified BEFORE
# scoring (window_class: rest | spin | motion). Rest windows get the rest
# protocol (probe amplitudes over v_str, amplitude sweep, fid_abs); spin and
# motion get the motion protocol (probe scale V0w) and are reported separately.
# References ending at rest get 1.5 s of trailing standstill in the same run
# (rest_trail window); the cold-start standstill is scored once per COM (first
# selected plan entry) as a short separate simulation. Windows widened past a
# short phase (mixed=1) overlap neighbouring ramps and are kept apart in the
# aggregation. Output: results/m_series/<out>/<com>/ + <out>/raw/<com>/.
# =============================================================================
using Serialization, SHA, Dates, JSON, StaticArrays

const NDROOT = abspath(joinpath(@__DIR__, "..", ".."))
const NDSIMDIR = joinpath(NDROOT, "nd_sim")
const MSERIES = joinpath(NDROOT, "results", "m_series")
const REPO = abspath(joinpath(NDROOT, ".."))

include(joinpath(NDSIMDIR, "src", "NDSim.jl"))
using .NDSim
include(joinpath(@__DIR__, "specs.jl"))
include(joinpath(@__DIR__, "windows.jl"))
include(joinpath(@__DIR__, "metrics.jl"))

argval(flag, default) = (i = findfirst(==(flag), ARGS)) === nothing ? default : ARGS[i + 1]
const COM_LABEL = argval("--com", "c0")
const SHARD = parse(Int, argval("--shard", "0"))
const NSHARDS = parse(Int, argval("--nshards", "1"))
const SMOKE = "--smoke" in ARGS
const OUT = argval("--out", "v2")
const T_REST_S = 1.5
const IDS = let i = findfirst(==("--ids"), ARGS)
    if i === nothing
        Int[]
    else
        j = i + 1
        vals = Int[]
        while j <= length(ARGS) && !startswith(ARGS[j], "--")
            push!(vals, parse(Int, ARGS[j])); j += 1
        end
        vals
    end
end

COM_SETS_RUN = Dict("c0" => (0.0, 0.0), "w1" => (0.0772, 0.0493),
                    "w2" => (0.0772, -0.0493), "w3" => (-0.0772, 0.0493),
                    "w4" => (-0.0772, -0.0493))
COM_LABEL in keys(COM_SETS_RUN) || error("unknown --com $COM_LABEL")

plan = JSON.parsefile(joinpath(MSERIES, "m_plan.json"))
if SMOKE
    fam_first = Dict{String,Int}()
    for e in plan
        if !haskey(fam_first, e["family"]) || e["id"] < fam_first[e["family"]]
            fam_first[e["family"]] = e["id"]
        end
    end
    global plan = [e for e in plan if e["id"] in values(fam_first)]
elseif !isempty(IDS)
    global plan = [e for e in plan if e["id"] in IDS]
end
mine = [e for (k, e) in enumerate(plan) if (k - 1) % NSHARDS == SHARD]
cold_id = plan[1]["id"]
@printf("run_campaign: com=%s shard %d/%d, %d of %d entries, out=%s\n",
        COM_LABEL, SHARD, NSHARDS, length(mine), length(plan), OUT)

# ---- reproducibility header ----
git_commit = (try readchomp(`git -C $REPO rev-parse HEAD`) catch; "unknown"; end)
sha_data = Dict(f => bytes2hex(sha256(read(joinpath(NDSIMDIR, "data", f))))
                for f in ("base.toml", "pid_tuning.json", "PROVENANCE.md"))
sha_plan = bytes2hex(sha256(read(joinpath(MSERIES, "m_plan.json"))))
flags = (fix_roller_sign=true, fix_yaw_arm=true)
hdr = "# git=$git_commit sha_data=$(sha_data["base.toml"][1:12]) sha_plan=$(sha_plan[1:12]) " *
      "flags(roller=$(flags.fix_roller_sign),yaw=$(flags.fix_yaw_arm)) mu=0.5 case=2 " *
      "T_rest_s=$T_REST_S classes=rest|spin|motion\n"

const AMP_COLS = ["g_a" * replace(string(a), "." => "p") for a in REST_AMPS]
const WINDOWS_HEADER = join(vcat([
    "run_id", "family", "com_label", "aX", "aY", "level", "calib_status", "win_label",
    "t0_s", "W_s", "u_mean", "u_max", "Vstar_max", "nu_med", "beta_mean_deg", "beta_span_deg",
    "Pia_cmd", "Pia_cmd_x", "Pia_cmd_y", "Pia_cmd_psi", "util_ax_x", "util_ax_y", "util_ax_psi",
    "Pic_max", "Pia_ach", "eta_prior_peak", "eta_prior_mech", "eta_prior_wheel",
    "etaf_peak", "etaf_t90", "slip_peak_over_vstr", "stick_frac", "wheel_ref_crossings",
    "ev_nd", "ev_rest", "rest", "ride", "ride_v", "ride_i", "ride_s", "gov_active", "guard", "bin",
    "gamma_hat", "gamma_lin", "rho", "gamma_cell", "fid", "probes_rejected", "nprobe", "V0w_star",
    "win_class", "protocol", "mixed", "ref_speed_peak", "speed_peak",
    "fid_abs", "rej_slew", "rej_volt", "rej_curr", "wall_s"], AMP_COLS), ",")
const RUNS_HEADER = join([
    "run_id", "family", "com_label", "level", "calib_status", "T_total_s",
    "ev_nd", "etaf_peak", "etaf_t90", "slip_peak_over_vstr", "gov_active", "guard",
    "n_windows", "wall_sim_s", "wall_gamma_s", "status"], ",")

outdir = joinpath(MSERIES, OUT, COM_LABEL)
logdir = joinpath(outdir, "logs")
rawdir = joinpath(MSERIES, OUT, "raw", COM_LABEL)
mkpath.( (outdir, logdir, rawdir) )
tag = SMOKE ? "_smoke" : (isempty(IDS) ? "" : "_ids")
wio = open(joinpath(outdir, "windows_shard$(SHARD)$(tag).csv"), "w")
rio = open(joinpath(outdir, "runs_shard$(SHARD)$(tag).csv"), "w")
lio = open(joinpath(logdir, "shard$(SHARD)$(tag).log"), "w")
println(wio, hdr, WINDOWS_HEADER); println(rio, hdr, RUNS_HEADER)
flush(wio); flush(rio)

base = load_base_toml()
com = COM_SETS_RUN[COM_LABEL]
pnd = NDParams(base; mu=0.5, friction_case=2, aX=com[1], aY=com[2],
               fix_roller_sign=true, fix_yaw_arm=true)
tuning = load_pid_tuning()

fmt(x::AbstractFloat) = isnan(x) ? "NaN" : @sprintf("%.10g", x)
fmt(x::Bool) = string(Int(x))
fmt(x) = string(x)

"Raw dump at 100 Hz physical units (.jls, gitignored)."
function write_raw(path, p, rec, ref, meta)
    step = max(1, round(Int, 0.01 / (rec.t[2] * p.t_x)))
    ks = 1:step:length(rec.t)
    n = length(ks)
    t = [rec.t[k] * p.t_x for k in ks]
    X = reduce(hcat, [to_physical_state(p, rec.state[:, k]) for k in ks])  # 30 x n
    V4 = reduce(hcat, [rec.Vstar[:, k] * p.Vmax for k in ks])
    ef = zeros(4, n); sl = zeros(4, n)
    for (j, k) in enumerate(ks)
        e, s = contact_util_nd(p, rec.state[:, k])
        ef[:, j] .= e; sl[:, j] .= s
    end
    refV = reduce(hcat, [[ref.Vx(rec.t[k]) * p.V_ref, ref.Vy(rec.t[k]) * p.V_ref,
                          ref.Om(rec.t[k]) * p.Om_ref] for k in ks])
    serialize(path, Dict("meta" => meta, "t" => t,
                         "state_phys" => X, "v_cmd_phys" => V4,
                         "eta_f" => ef, "slip" => sl, "ref_body_vel" => refV))
end

function spec_like(e)
    (id=e["id"], family=Symbol(e["family"]), level=e["level"],
     knobs=Dict{Symbol,Any}(Symbol(k) => v for (k, v) in e["fixed_knobs"]),
     knob=Symbol(e["knob"]), range=(e["knob_range"][1], e["knob_range"][2]))
end

"refspeed (ND): translation and yaw as (1+Lambda) psidot* combined."
refspeed(p, vx, vy, om) = hypot(vx, vy, (1 + p.Lambda) * om)

for e in mine
    spec = spec_like(e)
    run_id = @sprintf("m%02d_%s_%s", spec.id, spec.family, spec.level)
    t_run0 = time()
    try
        knobs = ref_knobs(spec, e["knob_value"])
        ref0 = make_ref(spec.family, knobs, pnd)
        wins = windows_for(spec.family, knobs, ref0, pnd)
        Tr = T_REST_S / pnd.t_x
        trail = ends_at_rest(ref0) ? Tr : 0.0
        ref = trail > 0 ? with_rest(ref0, 0.0, trail) : ref0
        trail > 0 && push!(wins, (ref0.T_total_star, trail, "rest_trail", false))
        ctl = PIDCT_ND(pnd, tuning)
        t_sim0 = time()
        rec = simulate_nd(pnd, ref, ref.T_total_star; log_rate_hz=1000.0, controller=ctl)
        wall_sim = time() - t_sim0
        rm = run_metrics(pnd, rec, ref)
        jobs = [(rec, ref, w) for w in wins]
        if spec.id == cold_id
            rc = with_rest(ref0, Tr, 0.0)
            cold = simulate_nd(pnd, rc, Tr; log_rate_hz=1000.0, controller=PIDCT_ND(pnd, tuning))
            push!(jobs, (cold, rc, (0.0, Tr, "rest_lead_cold", false)))
        end
        t_g0 = time()
        nwin = 0
        for (wrec, wref, (t0s, Ws, lab, mixed)) in jobs
            tw0 = time()
            wm = window_metrics(pnd, wrec, wref, t0s, Ws)
            wclass = window_class(pnd, wref, t0s, Ws)
            protocol = wclass == "rest" ? "rest" : "motion"
            # bin: rest-class windows on ev_rest (v_str normaliser), others on
            # ev_nd; governed always wins (user direction 2026-12-03/04)
            bin = wm.bin
            if wclass == "rest" && bin != "governed"
                bin = wm.ev_rest > 0.05 ? "poor_track" : "tracks"
            end
            gd = Dict{Symbol,Any}()
            if protocol == "rest"
                g = gamma_hat_rest_nd(pnd, wrec, t0s, Ws, ctl.lam_star)
                gd[:fid_abs] = g.fid_abs
                gd[:rej_slew] = g.rej.slew; gd[:rej_volt] = g.rej.volt; gd[:rej_curr] = g.rej.curr
                for (j, col) in enumerate(AMP_COLS); gd[Symbol(col)] = g.g_amp[j]; end
            else
                g = gamma_hat_nd(pnd, wrec, t0s, Ws, wm.V0w_star, ctl.lam_star)
                gd[:fid] = g.fid
            end
            rho = (isfinite(g.ghat) && isfinite(g.glin) && g.glin > 0) ? g.ghat / g.glin : NaN
            cell = isfinite(rho) ? ("\"lin" * (g.glin < 1 ? "<1" : ">=1") *
                                    ",hat" * (g.ghat > 1 ? ">1" : "<1") * "\"") : "NaN"
            ii = findall(t -> t0s <= t <= t0s + Ws, wrec.t)
            ref_pk = maximum(refspeed(pnd, wref.Vx(t), wref.Vy(t), wref.Om(t))
                             for t in range(t0s, t0s + Ws; length=200))
            spd_pk = isempty(ii) ? NaN :
                     maximum(refspeed(pnd, wrec.state[1, i], wrec.state[2, i], wrec.state[3, i]) for i in ii)
            wall_w = time() - tw0
            nwin += 1
            rowd = Dict{Symbol,Any}(
                :run_id => run_id, :family => spec.family, :com_label => COM_LABEL,
                :aX => com[1], :aY => com[2], :level => spec.level,
                :calib_status => e["calib_status"], :win_label => lab,
                :t0_s => wm.t0_s, :W_s => wm.W_s,
                :u_mean => wm.u_mean, :u_max => wm.u_max, :Vstar_max => wm.Vstar_max,
                :nu_med => wm.nu_med, :beta_mean_deg => wm.beta_mean_deg,
                :beta_span_deg => wm.beta_span_deg,
                :Pia_cmd => wm.Pia_cmd, :Pia_cmd_x => wm.Pia_cmd_x, :Pia_cmd_y => wm.Pia_cmd_y,
                :Pia_cmd_psi => wm.Pia_cmd_psi,
                :util_ax_x => wm.util_ax_x, :util_ax_y => wm.util_ax_y, :util_ax_psi => wm.util_ax_psi,
                :Pic_max => wm.Pic_max, :Pia_ach => wm.Pia_ach,
                :eta_prior_peak => wm.eta_prior_peak, :eta_prior_mech => wm.eta_prior_mech,
                :eta_prior_wheel => wm.eta_prior_wheel,
                :etaf_peak => wm.etaf_peak, :etaf_t90 => wm.etaf_t90,
                :slip_peak_over_vstr => wm.slip_peak_over_vstr, :stick_frac => wm.stick_frac,
                :wheel_ref_crossings => wm.wheel_ref_crossings,
                :ev_nd => wm.ev_nd, :ev_rest => wm.ev_rest, :rest => wm.rest ? 1 : 0,
                :ride => wm.ride, :ride_v => wm.ride_v, :ride_i => wm.ride_i, :ride_s => wm.ride_s,
                :gov_active => wm.gov_active, :guard => wm.guard, :bin => bin,
                :gamma_hat => g.ghat, :gamma_lin => g.glin, :rho => rho, :gamma_cell => cell,
                :probes_rejected => g.nrej, :nprobe => g.nprobe, :V0w_star => wm.V0w_star,
                :win_class => wclass, :protocol => protocol, :mixed => Int(mixed),
                :ref_speed_peak => ref_pk, :speed_peak => spd_pk, :wall_s => wall_w)
            merge!(rowd, gd)
            cols = split(WINDOWS_HEADER, ",")
            println(wio, join((fmt(get(rowd, Symbol(c), "NaN")) for c in cols), ","))
            flush(wio)
        end
        wall_gamma = time() - t_g0
        println(rio, join(Any[
            run_id, spec.family, COM_LABEL, spec.level, e["calib_status"],
            @sprintf("%.3f", ref.T_total_star * pnd.t_x),
            fmt(rm.ev_nd), fmt(rm.etaf_peak),
            fmt(rm.etaf_t90), fmt(rm.slip_peak_over_vstr),
            fmt(rm.gov_active), fmt(rm.guard),
            nwin, @sprintf("%.1f", wall_sim), @sprintf("%.1f", wall_gamma), "ok"], ","))
        flush(rio)
        write_raw(joinpath(rawdir, "$(run_id).jls"), pnd, rec, ref,
                  Dict("run_id" => run_id, "family" => string(spec.family),
                       "com" => COM_LABEL, "knobs" => Dict(string(k) => v for (k, v) in knobs),
                       "git" => git_commit, "sha_plan" => sha_plan))
        rec = nothing
        GC.gc()
        @printf(lio, "%s done: sim %.1f s, %d windows, gamma %.1f s\n", run_id, wall_sim, nwin, wall_gamma)
        flush(lio)
    catch err
        msg = sprint(showerror, err)
        println(lio, run_id, " FAILED: ", msg)
        flush(lio)
        rowd = Dict{Symbol,Any}(:run_id => run_id, :family => spec.family,
                                :com_label => COM_LABEL, :aX => com[1], :aY => com[2],
                                :level => spec.level, :calib_status => e["calib_status"],
                                :win_label => "run_failed", :bin => "run_failed",
                                :wall_s => time() - t_run0)
        cols = split(WINDOWS_HEADER, ",")
        println(wio, join((fmt(get(rowd, Symbol(c), "")) for c in cols), ","))
        println(rio, join([run_id, spec.family, COM_LABEL, spec.level, e["calib_status"],
                           "", "", "", "", "", "", 0, "", "", "run_failed"], ","))
        flush(wio); flush(rio)
    end
end
close(wio); close(rio); close(lio)
println("run_campaign: com=$COM_LABEL shard $SHARD done.")
