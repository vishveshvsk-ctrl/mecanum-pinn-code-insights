#!/usr/bin/env julia
# Rest-window gamma-hat campaign (REST_GAMMA_SPEC.md). One process per (COM label, shard).
#   julia --project=NonDimensionalAnalysis -t 1 nd_sim_claude/campaign/rest_campaign.jl \
#       --com c0|w1..w4 --shard k --nshards n [--ids a,b,...] [--smoke] [--no-legacy]
# Every plan entry is re-simulated with 1.5 s of standstill before the motion and, if the reference
# ends at rest, 1.5 s after it (with_rest). Only the rest windows are scored: the new protocol
# (amplitudes as fractions of v_str, absolute fit error) and, unless --no-legacy, the motion protocol
# (V0w floor amplitudes) for comparison. Output: results/m_series_claude/rest/<com>/rest_windows_shard<k>.csv
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
using Dates, SHA
LinearAlgebra.BLAS.set_num_threads(1)

argval(f, d) = (i = findfirst(==(f), ARGS)) === nothing ? d : ARGS[i+1]
const COM = argval("--com", "c0")
const SHARD = parse(Int, argval("--shard", "0"))
const NSHARDS = parse(Int, argval("--nshards", "1"))
const SMOKE = "--smoke" in ARGS
const LEGACY = !("--no-legacy" in ARGS)
const IDS = (a = argval("--ids", ""); isempty(a) ? String[] : split(a, ","))
const T_REST_S = 1.5
const OUT = joinpath(RESDIR, "rest")

const AMP_COLS = ["g_a" * replace(string(a), "." => "p") for a in ND.REST_AMPS]
const COLS = vcat(["run_id", "family", "com_label", "level", "calib_status", "win_label", "t0_s", "W_s",
    "slip_peak_over_vstr", "etaf_peak", "ev_nd", "bin", "V0w_star", "gamma_hat_rest"], AMP_COLS,
    ["gamma_lin", "rho", "gamma_cell", "fid_abs", "nprobe", "nrej", "rej_slew", "rej_volt", "rej_curr",
     "gamma_hat_legacy", "fid_legacy", "nrej_legacy", "nprobe_legacy", "wall_s"])

fmt(x::AbstractFloat) = isnan(x) ? "NaN" : @sprintf("%.10g", x)
fmt(x) = string(x)
row(d) = join((fmt(get(d, Symbol(c), "NaN")) for c in COLS), ",")

function main()
    plan = JSON.parsefile(PLAN_PATH)
    plan_sha = bytes2hex(sha256(read(PLAN_PATH)))
    p = plant_for(COM); aX, aY = Dict(COMS)[COM]; tun = ND.load_tuning(); tx = p.scales.t_x
    outdir = joinpath(OUT, COM); mkpath(outdir)
    io = open(joinpath(outdir, "rest_windows_shard$(SHARD)$(SMOKE ? "_smoke" : "").csv"), "w")
    commit = try readchomp(`git -C $(NDROOT) rev-parse --short HEAD`) catch; "unknown" end
    println(io, "# rest protocol; git=$commit plan_sha256=$plan_sha T_rest_s=$T_REST_S amps_over_vstr=$(ND.REST_AMPS) legacy=$LEGACY com=$COM date=$(Dates.now())")
    println(io, join(COLS, ","))
    sel = isempty(IDS) ? plan["entries"] : filter(e -> e["id"] in IDS, plan["entries"])
    order = sort(sel; by = e -> e["T_total_s"], rev = true)
    mine = [e for (j, e) in enumerate(order) if (r = divrem(j - 1, NSHARDS); (iseven(r[1]) ? r[2] : NSHARDS - 1 - r[2]) == SHARD)]
    @printf("[%s] rest com=%s shard %d/%d: %d runs\n", Dates.now(), COM, SHARD, NSHARDS, length(mine)); flush(stdout)
    for e in mine
        id = e["id"]; k = Dict{String,Any}(e["knobs_nd"])
        base = Dict{Symbol,Any}(:run_id => id, :family => e["family"], :com_label => COM, :level => e["level"],
                                :calib_status => e["calib_status"])
        try
            ref0 = ND.make_ref(Symbol(e["family"]), k, p)
            Tr = T_REST_S / tx; trail = ND.ends_at_rest(ref0) ? Tr : 0.0
            # The cold-start lead window is identical for every spec (same plant, zero reference), so it is
            # scored once per COM, on the first plan entry.
            wins = Tuple{String,Float64,Float64}[]
            id == plan["entries"][1]["id"] && push!(wins, ("rest_lead_cold", 0.0, Tr))
            trail > 0 && push!(wins, ("rest_trail", Tr + ref0.T, trail))
            if isempty(wins)
                @printf("[%s] %s: reference ends moving, no rest window\n", Dates.now(), id); flush(stdout); continue
            end
            ref = ND.with_rest(ref0, Tr, trail)
            c = ND.PIDCT_ND(p, tun)
            rec = ND.simulate_nd(p, ref, ref.T; controller = c)
            for (lab, t0, W) in wins
                wd = copy(base); wd[:win_label] = lab; wd[:t0_s] = t0 * tx; wd[:W_s] = W * tx
                tw = time()
                try
                    wm = window_metrics(p, rec, ref, t0, W)
                    for kk in (:slip_peak_over_vstr, :etaf_peak, :ev_nd, :bin, :V0w_star); wd[kk] = getproperty(wm, kk); end
                    g = ND.gamma_hat_rest_nd(p, rec, c.lam, t0, W)
                    wd[:gamma_hat_rest] = g.ghat; wd[:gamma_lin] = g.glin; add_gamma_cols!(wd, g.ghat, g.glin); wd[:fid_abs] = g.fid_abs
                    wd[:nprobe] = g.nprobe; wd[:nrej] = g.nrej
                    wd[:rej_slew] = g.rej.slew; wd[:rej_volt] = g.rej.volt; wd[:rej_curr] = g.rej.curr
                    for (j, col) in enumerate(AMP_COLS); wd[Symbol(col)] = g.g_amp[j]; end
                    if LEGACY
                        gl = ND.gamma_hat_nd(p, rec, c.lam, t0, W, wm.V0w_star)
                        wd[:gamma_hat_legacy] = gl.ghat; wd[:fid_legacy] = gl.fid; wd[:nrej_legacy] = gl.nrej; wd[:nprobe_legacy] = gl.nprobe
                    end
                catch err
                    wd[:bin] = "run_failed"; @warn "rest window failed" id lab exception = (err, catch_backtrace())
                end
                wd[:wall_s] = time() - tw
                println(io, row(wd)); flush(io)
                @printf("[%s] %s %s: gamma_rest %s (%.0f s)\n", Dates.now(), id, lab, fmt(get(wd, :gamma_hat_rest, NaN)), wd[:wall_s]); flush(stdout)
            end
        catch err
            @warn "run failed" id exception = (err, catch_backtrace())
            println(io, row(merge(base, Dict{Symbol,Any}(:win_label => "run", :bin => "run_failed")))); flush(io)
        end
        GC.gc()
    end
    close(io); println("shard done")
end
main()
