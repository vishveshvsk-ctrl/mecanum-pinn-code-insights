#!/usr/bin/env julia
# BLA vs gamma-hat at selected steady operating points taken from the v2 campaign (high and low rho), c0.
# Same method as bla_pilot.jl, generalised to a constant body velocity (vx, vy, psidot*) including rotation.
# Octagon points are the nominal cruise (speed u, heading) WITHOUT the octagon's lateral wiggle.
#   bla_points.jl bla   <point> <axis 1:3> <amp>
#   bla_points.jl gamma <point> <theta_wheels_rad>
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "windows.jl"))
include(joinpath(@__DIR__, "metrics.jl"))
using Random
LinearAlgebra.BLAS.set_num_threads(1)


"name => (kind, parameters). cr: (u, heading deg); cvo / spc: campaign spec id whose hold is reproduced."
const POINTS = Dict("u20_h000" => ("cr", 0.20, 0), "u20_h135" => ("cr", 0.20, 135), "u20_h315" => ("cr", 0.20, 315),
    "u45_h000" => ("cr", 0.45, 0), "u45_h045" => ("cr", 0.45, 45), "u45_h090" => ("cr", 0.45, 90),
    "u45_h315" => ("cr", 0.45, 315), "cvo_d000_n15" => ("cvo", "cvo_d000_n15_H"), "spin_Ymax" => ("spc", "spc_v000_H"))

"Steady body velocity (V*x, V*y, psidot*) of a point."
function point_velocity(p, name)
    q = POINTS[name]
    if q[1] == "cr"
        v = q[2] * ND.vnl_star(p); b = deg2rad(q[3]); return SVector(v * cos(b), v * sin(b), 0.0)
    end
    e = only(filter(x -> x["id"] == q[2], JSON.parsefile(PLAN_PATH)["entries"])); k = e["knobs_nd"]
    q[1] == "cvo" && return SVector(k["V_peak"] * cos(k["delta"]), k["V_peak"] * sin(k["delta"]), k["nu"] * k["V_peak"])
    return SVector(0.0, 0.0, Float64(k["Y"]))                     # largest spin pulse, zero creep
end
speed_scale(p, v) = hypot(v[1], v[2], (1 + p.Lambda) * v[3])
const T_RAMP_S, T_CL_S = 4.0, 24.0
const F0, N_PER, N_DROP, FS = 0.1, 6, 2, 500.0
const SPP = round(Int, FS / F0)
const K_ALL = collect(1:100)
const K_EXC = filter(k -> k % 4 == 1, K_ALL)
const K_ODD = filter(k -> k % 4 == 3, K_ALL)
const K_EVEN = filter(iseven, K_ALL)
const OUT = joinpath(RESDIR, "bla_points" * get(ENV, "ND_SUFFIX", ""))
using Serialization

function cruise_ref(p, name)
    vt = point_velocity(p, name); Tr = T_RAMP_S / p.scales.t_x; K = p.K
    fv = t -> (e = ND._S(ND._sat(t / Tr)); SVector(vt[1] * e, vt[2] * e))
    fpsi = t -> K * vt[3] * Tr * ND._g(t / Tr)
    return ND.ref_from_body(fv, fpsi, [Tr], T_CL_S / p.scales.t_x, p), vt
end

function closed_loop(p, name, th)
    ref, vt = cruise_ref(p, name)
    x0 = zeros(30); x0[5:8] .= th
    c = ND.PIDCT_ND(p, ND.load_tuning())
    return ND.simulate_nd(p, ref, T_CL_S / p.scales.t_x; controller = c, x0 = x0), ref, vt, c
end

"Voltage change that moves the no-slip DC velocity by dv (design model)."
function dc_volt(p, dv)
    _, d = ND.design_model(p)
    tau = ND.W2T * (d .* dv)
    td = tan.(p.delta)
    om = @. dv[1] - dv[3] * p.Lambda * p.sy + td * (dv[2] + dv[3] * p.sx)
    return SVector{4}((tau .+ p.beta_m .* om) ./ p.tau_V)
end

"Constant voltage holding the cruise velocity open loop: closed-loop mean, then 4 DC corrections."
function bias(p, name)
    rec, _, vt, _ = closed_loop(p, name, 0.0)
    n = size(rec.state, 2); late = (n ÷ 2):n
    V = SVector{4}(vec(mean(rec.Vstar[:, late], dims = 2)))
    x = rec.state[:, end]; vm = SVector(0.0, 0.0, 0.0)
    for it in 1:5
        r = ND.simulate_nd(p, nothing, 20.0 / p.scales.t_x; Vstar_open = t -> V, x0 = x, log_every = 2)
        m = size(r.state, 2)
        vm = SVector{3}(vec(mean(r.state[1:3, (m ÷ 2):m], dims = 2)))
        x = r.state[:, end]
        it < 5 && (V += dc_volt(p, vt - vm))
    end
    return V, x, vt, vm
end

function detrend(x)
    n = length(x); tb = (n + 1) / 2; xb = mean(x); r = (1:n) .- tb
    return x .- (xb .+ (sum(r .* (x .- xb)) / sum(abs2, r)) .* r)
end

function run_bla(p, hd, ax, amp)
    V, x, vt, vm0 = bias(p, hd)
    tx = p.scales.t_x
    ph = 2π .* rand(Random.Xoshiro(1000 + ax), length(K_EXC))
    nrm = sqrt(length(K_EXC) / 2)
    s = t -> sum(sin(2π * F0 * K_EXC[k] * t * tx + ph[k]) for k in eachindex(K_EXC)) / nrm     # unit RMS
    dv = SVector(ntuple(i -> i == ax ? speed_scale(p, vt) / (i == 3 ? 1 + p.Lambda : 1.0) : 0.0, 3))
    pat = amp .* dc_volt(p, dv)
    vin = t -> clamp.(V .+ pat .* s(t), -1.0, 1.0)
    T = N_PER / F0 / tx
    r = ND.simulate_nd(p, nothing, T; Vstar_open = vin, x0 = x, log_every = 2)
    idx = (N_DROP * SPP + 1):(N_PER * SPP)
    E = exp.(-2π * im / SPP .* (K_ALL * (0:SPP-1)')) ./ SPP
    np = N_PER - N_DROP
    demean(x) = x .- mean(x)
    function spectra(f)                       # all names local: a closure assigning A/Y would overwrite the caller's
        local As, Ys
        As = zeros(ComplexF64, 100, np); Ys = [zeros(ComplexF64, 100, np) for _ in 1:3]
        for q in 1:np
            sl = idx[(q-1)*SPP+1:q*SPP]
            As[:, q] = E * f([s(r.t[j]) for j in sl])
            for c in 1:3; Ys[c][:, q] = E * f(r.state[c, sl]); end
        end
        return As, Ys
    end
    A, Y = spectra(demean); y = Y[ax]
    yd = spectra(detrend)[2][ax]
    det_old = 10 * log10(sum(abs2, yd[vcat(K_ODD, K_EVEN), :]) / sum(abs2, yd[K_EXC, :]))
    mkpath(OUT)
    serialize(joinpath(OUT, "bla_h$(hd)_ax$(ax)_a$(amp).jls"),
              (t = r.t[idx], v = r.state[1:3, idx], omega = r.state[9:12, idx], u = [s(r.t[j]) for j in idx]))
    # last period minus first kept period, in the driven channel: a drift check
    drift = abs(mean(r.state[ax, idx[end-SPP+1:end]]) - mean(r.state[ax, idx[1:SPP]])) /
            max(1e-30, std(r.state[ax, idx]))
    y = Y[ax]
    pexc = sum(abs2, y[K_EXC, :]); podd = sum(abs2, y[K_ODD, :]); peven = sum(abs2, y[K_EVEN, :])
    # period-averaged spectrum: what repeats every period (periodic distortion) vs what does not
    ym = vec(mean(y, dims = 2))
    per_det = np * sum(abs2, ym[vcat(K_ODD, K_EVEN)])
    G = [mean(y[k, :] ./ A[k, :]) for k in K_EXC]
    gat(f) = abs(G[argmin(abs.(K_EXC .* F0 .- f))])
    ride = count(j -> maximum(abs.(r.Vstar[:, j])) > 0.98, idx) / length(idx)
    om = r.state[9:12, idx]
    cur = count(j -> maximum(abs.(p.tau_V .* r.Vstar[:, idx[j]] .- p.beta_m .* om[:, j])) > 0.98 * p.tau_i,
                1:length(idx)) / length(idx)
    froll = [abs(mean(om[i, :])) * p.scales.V / p.scales.R * 6 / π for i in 1:4]       # roller passes per s
    vm = vec(mean(r.state[1:3, idx], dims = 2))
    db(a) = 10 * log10(a)
    cols = (point = hd, axis = ax, amp = amp, odd_db = db(podd / pexc), even_db = db(peven / pexc),
            tot_db = db((podd + peven) / pexc), tot_db_detrended = det_old, drift = drift, periodic_db = db(per_det / pexc), pexc = pexc,
            pdet = podd + peven, g05 = gat(0.5), g25 = gat(2.5),
            vbias_err = norm(vm0 - vt) / norm(vt), vmean_err = norm(vm .- vt) / norm(vt),
            exc_vel_rms = std(r.state[ax, idx]) * (ax == 3 ? 1 + p.Lambda : 1.0) / speed_scale(p, vt),
            volt_ride = ride, curr_ride = cur, froll_min = minimum(froll), froll_max = maximum(froll),
            Vb_max = maximum(abs.(V)))
    write_rows("bla_h$(hd)_ax$(ax)_a$(amp).csv", [cols])
end

function run_gamma(p, hd, th)
    rec, ref, vt, c = closed_loop(p, hd, th)
    tx = p.scales.t_x; rows = NamedTuple[]
    for (i, t0s) in enumerate((12.0, 16.0, 20.0))
        t0 = t0s / tx; W = 2.0 / tx
        wm = window_metrics(p, rec, ref, t0, W)
        g = ND.gamma_hat_nd(p, rec, c.lam, t0, W, wm.V0w_star)
        push!(rows, (point = hd, theta = th, win = i, gamma = g.ghat, gamma_lin = g.glin, rho = g.ghat / g.glin,
                     fid = g.fid, nrej = g.nrej, ev = wm.ev_nd, etaf = wm.etaf_peak,
                     slip = wm.slip_peak_over_vstr, ride_s = wm.ride_s))
        write_rows("gamma_h$(hd)_th$(th).csv", rows)
    end
end

function write_rows(name, rows)
    mkpath(OUT)
    open(joinpath(OUT, name), "w") do io
        println(io, join(keys(rows[1]), ","))
        for r in rows; println(io, join(values(r), ",")); end
    end
    foreach(println, rows)
end

function main()
    p = plant_for("c0"); hd = ARGS[2]
    ARGS[1] == "bla" ? run_bla(p, hd, parse(Int, ARGS[3]), parse(Float64, ARGS[4])) :
                       run_gamma(p, hd, parse(Float64, ARGS[3]))
    println("done")
end
main()
