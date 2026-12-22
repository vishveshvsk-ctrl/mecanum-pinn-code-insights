#!/usr/bin/env julia
# One process per (COM label, shard).
#   julia --project=NonDimensionalAnalysis -t 1 nd_sim_claude/campaign/run_campaign.jl \
#       --com c0|w1..w4 --shard k --nshards n [--ids a,b,...] [--smoke] [--out v2]
# Each window is classified BEFORE scoring (window_class: rest | spin | motion). Rest gets the rest protocol;
# spin and motion get the motion protocol (probe scale V0w includes yaw) and are reported separately. References ending at rest get 1.5 s of trailing standstill in the same
# run; the cold-start standstill is scored once per COM (first selected plan entry).
# Output (results/m_series_claude/<out>/<com>/): windows_shard<k>.csv, runs_shard<k>.csv; <out>/raw/<com>/<id>.jls
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "windows.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
using Serialization, SHA, Dates, LinearAlgebra
LinearAlgebra.BLAS.set_num_threads(1)

argval(f, d) = (i = findfirst(==(f), ARGS)) === nothing ? d : ARGS[i+1]
const COM = argval("--com", "c0")
const SHARD = parse(Int, argval("--shard", "0"))
const NSHARDS = parse(Int, argval("--nshards", "1"))
const SMOKE = "--smoke" in ARGS
const OUTDIR = joinpath(RESDIR, argval("--out", "v2"))    # the first M-series results stay in RESDIR
const T_REST_S = 1.5
const AMP_COLS = ["g_a" * replace(string(a), "." => "p") for a in ND.REST_AMPS]
const IDS = (a = argval("--ids", ""); isempty(a) ? String[] : split(a, ","))

const WIN_COLS = vcat(["run_id", "family", "com_label", "aX", "aY", "level", "calib_status", "win_label", "t0_s", "W_s",
    "u_mean", "u_max", "Vstar_max", "nu_med", "beta_mean_deg", "beta_span_deg",
    "Pia_cmd", "Pia_cmd_x", "Pia_cmd_y", "Pia_cmd_psi", "util_ax_x", "util_ax_y", "util_ax_psi", "Pic_max", "Pia_ach",
    "eta_prior_peak", "eta_prior_mech", "eta_prior_wheel", "etaf_peak", "etaf_t90",
    "slip_peak_over_vstr", "stick_frac", "wheel_ref_crossings",
    "ev_nd", "ride", "ride_v", "ride_i", "ride_s", "gov_active", "guard", "bin",
    "gamma_hat", "gamma_lin", "rho", "gamma_cell", "fid", "probes_rejected", "nprobe", "V0w_star", "wall_s",
    "win_class", "protocol", "mixed", "ref_speed_peak", "speed_peak", "fid_abs", "rej_slew", "rej_volt", "rej_curr"], AMP_COLS)
const RUN_COLS = ["run_id", "family", "com_label", "level", "calib_status", "T_total_s",
    "ev_nd", "ride", "ride_v", "ride_i", "ride_s", "gov_active", "guard", "etaf_peak", "etaf_t90",
    "slip_peak_over_vstr", "stick_frac", "n_windows", "wall_sim_s", "wall_gamma_s", "status"]

fmt(x::AbstractFloat) = isnan(x) ? "NaN" : @sprintf("%.10g", x)
fmt(x) = string(x)
row(cols, d) = join((fmt(get(d, Symbol(c), "NaN")) for c in cols), ",")

function header_comment(plan_sha, data_sha)
    commit = try readchomp(`git -C $(NDROOT) rev-parse --short HEAD`) catch; "unknown" end
    return "# git=$commit data_sha256=$(data_sha) plan_sha256=$(plan_sha) fix_spin_sign=true roller_mz_plus=false fix_yaw_arm=true mu=$MU friction_case=$FCASE com=$COM date=$(Dates.now())"
end

function dir_sha(dir)
    h = SHA.SHA256_CTX()
    for f in sort(readdir(dir)); SHA.update!(h, read(joinpath(dir, f))); end
    return bytes2hex(SHA.digest!(h))
end

"Snake assignment of cost-ordered plan entries to shards."
function my_entries(entries)
    sel = isempty(IDS) ? entries : filter(e -> e["id"] in IDS, entries)
    cost(e) = 0.5 * e["T_total_s"] + 25 * e["n_windows"]
    order = sort(sel; by = cost, rev = true)
    mine = Dict{String,Any}[]
    for (j, e) in enumerate(order)
        r, i = divrem(j - 1, NSHARDS)
        (iseven(r) ? i : NSHARDS - 1 - i) == SHARD && push!(mine, e)
    end
    return mine
end

function main()
    free = parse(Float64, split(readchomp(`df --output=avail -BG $RESDIR`), "\n")[2][1:end-1])
    free < 5 && error("less than 5 GB free; aborting")
    plan = JSON.parsefile(PLAN_PATH)
    plan_sha = bytes2hex(sha256(read(PLAN_PATH))); data_sha = dir_sha(joinpath(NDSIM_DIR, "data"))
    p = plant_for(COM); aX, aY = Dict(COMS)[COM]
    tun = ND.load_tuning()
    outdir = joinpath(OUTDIR, COM); mkpath(joinpath(outdir, "logs")); mkpath(joinpath(OUTDIR, "raw", COM))
    sfx = SMOKE ? "_smoke" : ""
    wio = open(joinpath(outdir, "windows_shard$(SHARD)$(sfx).csv"), "w")
    rio = open(joinpath(outdir, "runs_shard$(SHARD)$(sfx).csv"), "w")
    hc = header_comment(plan_sha, data_sha)
    println(wio, hc); println(wio, join(WIN_COLS, ",")); println(rio, hc); println(rio, join(RUN_COLS, ","))
    mine = my_entries(plan["entries"])
    cold_id = first(e["id"] for e in plan["entries"] if isempty(IDS) || e["id"] in IDS)
    @printf("[%s] com=%s shard %d/%d: %d runs\n", Dates.now(), COM, SHARD, NSHARDS, length(mine)); flush(stdout)
    for e in mine
        id = e["id"]; fam = Symbol(e["family"]); k = Dict{String,Any}(e["knobs_nd"])
        base = Dict{Symbol,Any}(:run_id => id, :family => e["family"], :com_label => COM, :aX => aX, :aY => aY,
                                :level => e["level"], :calib_status => e["calib_status"])
        rd = copy(base); rd[:T_total_s] = e["T_total_s"]
        t_sim = t_gam = 0.0; nwin = 0
        try
            ref0 = ND.make_ref(fam, k, p)
            wins = windows_for(fam, k, ref0, p)
            Tr = T_REST_S / p.scales.t_x
            trail = ND.ends_at_rest(ref0) ? Tr : 0.0
            ref = trail > 0 ? ND.with_rest(ref0, 0.0, trail) : ref0
            trail > 0 && push!(wins, (ref0.T, trail, "rest_trail"))
            c = ND.PIDCT_ND(p, tun)
            t_sim = @elapsed rec = ND.simulate_nd(p, ref, ref.T; controller = c)
            rm = run_metrics(p, rec, ref, ref0.T)
            for (kk, v) in pairs(rm); rd[kk] = v; end
            jobs = [(rec, ref, w) for w in wins]
            if id == cold_id
                rc = ND.with_rest(ref0, Tr, 0.0)
                cold = ND.simulate_nd(p, rc, Tr; controller = ND.PIDCT_ND(p, tun))
                push!(jobs, (cold, rc, (0.0, Tr, "rest_lead_cold")))
            end
            for (wrec, wref, (t0, W, lab)) in jobs
                wd = copy(base); wd[:win_label] = lab; wd[:t0_s] = t0 * p.scales.t_x; wd[:W_s] = W * p.scales.t_x
                tw = time()
                try
                    wm = window_metrics(p, wrec, wref, t0, W)
                    for (kk, v) in pairs(wm); wd[kk] = v; end
                    wd[:win_class] = window_class(p, wref, t0, W)
                    rest = wd[:win_class] == "rest"
                    wd[:protocol] = rest ? "rest" : "motion"
                    wd[:mixed] = Int(widened_dwell(fam, k, p, lab))
                    wd[:ref_speed_peak] = maximum(refspeed(p, wref.vel(t)) for t in range(t0, t0 + W; length = 200))
                    ii = findall(t -> t0 <= t <= t0 + W, wrec.t)
                    wd[:speed_peak] = maximum(refspeed(p, view(wrec.state, 1:3, i)) for i in ii)
                    if rest
                        tg = @elapsed g = ND.gamma_hat_rest_nd(p, wrec, c.lam, t0, W)
                        wd[:fid_abs] = g.fid_abs
                        wd[:rej_slew] = g.rej.slew; wd[:rej_volt] = g.rej.volt; wd[:rej_curr] = g.rej.curr
                        for (j, col) in enumerate(AMP_COLS); wd[Symbol(col)] = g.g_amp[j]; end
                    else
                        tg = @elapsed g = ND.gamma_hat_nd(p, wrec, c.lam, t0, W, wm.V0w_star)
                        wd[:fid] = g.fid
                    end
                    t_gam += tg
                    wd[:gamma_hat] = g.ghat; wd[:gamma_lin] = g.glin; add_gamma_cols!(wd, g.ghat, g.glin)
                    wd[:probes_rejected] = g.nrej; wd[:nprobe] = g.nprobe
                catch err
                    wd[:bin] = "run_failed"; @warn "window failed" id lab exception = (err, catch_backtrace())
                end
                wd[:wall_s] = time() - tw
                println(wio, row(WIN_COLS, wd)); flush(wio); nwin += 1
            end
            # raw dump, 100 Hz, physical units
            step = max(1, round(Int, 0.01 / p.scales.t_x / p.dt_mix))
            idx = 1:step:length(rec.t)
            sc = ND.state_scales(p)
            st = rec.state[:, idx] .* sc
            ef = Matrix{Float64}(undef, 4, length(idx)); sl = similar(ef)
            for (j, i) in enumerate(idx)
                a, b = contact_state(p, view(rec.state, :, i)); ef[:, j] = a; sl[:, j] = b .* p.scales.V
            end
            rv = [ref.vel(rec.t[i]) for i in idx]
            raw = (meta = (id = id, com = COM, family = e["family"], knobs_nd = k, mu = MU, friction_case = FCASE,
                           fix_spin_sign = p.fix_spin_sign, roller_mz_plus = p.roller_mz_plus, fix_yaw_arm = p.fix_yaw_arm, t_x = p.scales.t_x,
                           plan_sha = plan_sha, data_sha = data_sha),
                   t = rec.t[idx] .* p.scales.t_x, vel = st[1:3, :], psi = st[4, :], omega = st[9:12, :],
                   pos = st[17:18, :], Vwheel = rec.Vstar[:, idx] .* p.scales.V_max, eta_f = ef, slip = sl,
                   ref_vel = hcat([[v[1] * p.scales.V, v[2] * p.scales.V, v[3] * p.scales.Om] for v in rv]...))
            open(io -> serialize(io, raw), joinpath(OUTDIR, "raw", COM, "$id.jls"), "w")
            rd[:status] = "ok"
        catch err
            rd[:status] = "run_failed"; rd[:bin] = "run_failed"
            @warn "run failed" id exception = (err, catch_backtrace())
            println(wio, row(WIN_COLS, merge(base, Dict{Symbol,Any}(:win_label => "run", :bin => "run_failed")))); flush(wio)
        end
        rd[:n_windows] = nwin; rd[:wall_sim_s] = t_sim; rd[:wall_gamma_s] = t_gam
        println(rio, row(RUN_COLS, rd)); flush(rio)
        @printf("[%s] %s %s: sim %.1f s, %d windows, gamma %.1f s, status %s\n", Dates.now(), COM, id, t_sim, nwin, t_gam, rd[:status]); flush(stdout)
        GC.gc()
    end
    close(wio); close(rio)
    println("shard done")
end
main()
