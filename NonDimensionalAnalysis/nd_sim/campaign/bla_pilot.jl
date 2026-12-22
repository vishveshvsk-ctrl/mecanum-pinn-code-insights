#!/usr/bin/env julia
# =============================================================================
# bla_pilot.jl — BLA (Best Linear Approximation, tierB multisine port) vs
# gamma-hat at steady cruise, c0. Open-loop picture: biased odd-multisine BLA
# of the voltage -> body-velocity plant around a cruising operating point
# (Schoukens/Pintelon detection scheme, as nonlinearity_analysis/tierB_multisine.jl).
# Closed-loop picture: gamma-hat / gamma_lin on the same cruise, same plant.
#
#   julia --project=<NDROOT> -t 1 nd_sim/campaign/bla_pilot.jl bla   <heading_deg> <axis 1:3> <amp>
#   julia --project=<NDROOT> -t 1 nd_sim/campaign/bla_pilot.jl gamma <heading_deg> <theta_wheels_rad>
#
# amp = excitation RMS (of the no-slip DC velocity the pattern would drive) as
# a fraction of the cruise speed; 0 = no excitation (distortion floor).
# Cruise: u = 0.45 (the oct_u45 cruise), 4 s ramp, 24 s closed loop.
# Multisine: random-phase, bins k = 1 mod 4 of f0 = 0.1 Hz up to 10 Hz,
# 6 periods, 2 dropped, per-period detrend — the tierB grid.
# Output CSVs: results/m_series/bla_pilot/
# =============================================================================
using StaticArrays, Statistics, Printf, Random, LinearAlgebra, Serialization

const NDROOT = abspath(joinpath(@__DIR__, "..", ".."))
const NDSIMDIR = joinpath(NDROOT, "nd_sim")
const MSERIES = joinpath(NDROOT, "results", "m_series")

include(joinpath(NDSIMDIR, "src", "NDSim.jl"))
using .NDSim
include(joinpath(@__DIR__, "metrics.jl"))
LinearAlgebra.BLAS.set_num_threads(1)

const U = 0.45
const T_RAMP_S, T_CL_S = 4.0, 24.0
const F0, N_PER, N_DROP, FS = 0.1, 6, 2, 500.0
const SPP = round(Int, FS / F0)
const K_ALL = collect(1:100)
const K_EXC = filter(k -> k % 4 == 1, K_ALL)
const K_ODD = filter(k -> k % 4 == 3, K_ALL)
const K_EVEN = filter(iseven, K_ALL)
const OUT = joinpath(MSERIES, "bla_pilot")

const S5 = x -> (xc = clamp(x, 0.0, 1.0); 10xc^3 - 15xc^4 + 6xc^5)

"cruise reference (ramp to u*v_nl at heading beta) and the ND cruise velocity."
function cruise_ref(p, beta)
    v = U * p.v_hat_nl
    fVx = t -> v * p.V_ref * cos(beta) * S5(t / T_RAMP_S)
    fVy = t -> v * p.V_ref * sin(beta) * S5(t / T_RAMP_S)
    ref = NDSim._velref_to_ndref(fVx, fVy, t -> 0.0, [T_RAMP_S], T_CL_S, p;
                                 family=:bla_cruise, meta=Dict{Symbol,Any}())
    return ref, SVector(v * cos(beta), v * sin(beta), 0.0)
end

function closed_loop(p, beta, th)
    ref, vt = cruise_ref(p, beta)
    x0 = zeros(30); x0[5:8] .= th
    c = PIDCT_ND(p, load_pid_tuning())
    return simulate_nd(p, ref, ref.T_total_star; controller=c, x0=x0), ref, vt, c
end

"No-slip DC voltage change that moves the steady velocity by dv (linear design model through the controller's physical torque route; the tau_f term is left out — a fixed offset would limit-cycle the bias iteration)."
function dc_volt(p, dv)
    tau = NDSim.W2T_ND * (p.d_eff_star .* dv)
    td = tan.(p.delta)
    om = @. dv[1] - dv[3] * p.Lambda * p.s_y + td * (dv[2] + dv[3] * p.s_x)
    return SVector{4}(begin
        i_des = tau[i] * p.TqW_ref / (p.motor.G * p.motor.eta * p.motor.Kt)
        wm = p.motor.G * om[i] * p.W_ref
        (p.motor.Ra * i_des + p.motor.Kb * wm) / p.motor.V_max
    end for i in 1:4)
end

"Constant voltage holding the cruise velocity open loop: closed-loop mean, then 4 DC corrections."
function bias(p, beta)
    rec, _, vt, _ = closed_loop(p, beta, 0.0)
    n = size(rec.state, 2); late = (n ÷ 2):n
    V = SVector{4}(vec(mean(rec.Vstar[:, late], dims=2)))
    x = rec.state[:, end]; vm = SVector(0.0, 0.0, 0.0)
    for it in 1:5
        r = simulate_nd(p, nothing, 20.0 / p.t_x; Vstar_open=t -> V, x0=x, log_rate_hz=500.0)
        m = size(r.state, 2)
        vm = SVector{3}(vec(mean(r.state[1:3, (m ÷ 2):m], dims=2)))
        x = r.state[:, end]
        it < 5 && (V += dc_volt(p, vt .- vm))
    end
    return V, x, vt, vm
end

function detrend(x)
    n = length(x); tb = (n + 1) / 2; xb = mean(x); r = (1:n) .- tb
    return x .- (xb .+ (sum(r .* (x .- xb)) / sum(abs2, r)) .* r)
end

function run_bla(p, hd, ax, amp)
    V, x, vt, vm0 = bias(p, deg2rad(hd))
    tx = p.t_x
    ph = 2π .* rand(Random.Xoshiro(1000 + ax), length(K_EXC))
    nrm = sqrt(length(K_EXC) / 2)
    s = t -> sum(sin(2π * F0 * K_EXC[k] * t * tx + ph[k]) for k in eachindex(K_EXC)) / nrm   # unit RMS
    dv = SVector(ntuple(i -> i == ax ? norm(vt) / (i == 3 ? 1 + p.Lambda : 1.0) : 0.0, 3))
    pat = amp .* dc_volt(p, dv)
    vin = t -> clamp.(V .+ pat .* s(t), -1.0, 1.0)
    T = N_PER / F0 / tx
    r = simulate_nd(p, nothing, T; Vstar_open=vin, x0=x, log_rate_hz=FS)
    idx = (N_DROP * SPP + 1):(N_PER * SPP)
    E = exp.(-2π * im / SPP .* (K_ALL * (0:SPP-1)')) ./ SPP
    np = N_PER - N_DROP
    demean(x) = x .- mean(x)
    function spectra(f)                       # per-period spectra of input and the 3 velocity channels
        local As, Ys
        As = zeros(ComplexF64, 100, np); Ys = [zeros(ComplexF64, 100, np) for _ in 1:3]
        for q in 1:np
            sl = idx[(q - 1) * SPP + 1:q * SPP]
            As[:, q] = E * f([s(r.t[j]) for j in sl])
            for c in 1:3; Ys[c][:, q] = E * f(r.state[c, sl]); end
        end
        return As, Ys
    end
    A, Y = spectra(demean)
    # the per-period LINEAR detrend leaks excited bins into the detection bins
    # (an exactly linear periodic signal reads -2 to -44 dB); kept for comparison
    yd = spectra(detrend)[2][ax]
    det_old = 10 * log10(sum(abs2, yd[vcat(K_ODD, K_EVEN), :]) / sum(abs2, yd[K_EXC, :]))
    mkpath(OUT)
    serialize(joinpath(OUT, "bla_h$(hd)_ax$(ax)_a$(amp).jls"),
              (t=r.t[idx], v=r.state[1:3, idx], omega=r.state[9:12, idx],
               u=[s(r.t[j]) for j in idx]))
    # last period minus first kept period, in the driven channel: a drift check
    drift = abs(mean(r.state[ax, idx[end-SPP+1:end]]) - mean(r.state[ax, idx[1:SPP]])) /
            max(1e-30, std(r.state[ax, idx]))
    y = Y[ax]
    pexc = sum(abs2, y[K_EXC, :]); podd = sum(abs2, y[K_ODD, :]); peven = sum(abs2, y[K_EVEN, :])
    # period-averaged spectrum: what repeats every period (periodic distortion) vs what does not
    ym = vec(mean(y, dims=2))
    per_det = np * sum(abs2, ym[vcat(K_ODD, K_EVEN)])
    G = [mean(y[k, :] ./ A[k, :]) for k in K_EXC]
    gat(f) = abs(G[argmin(abs.(K_EXC .* F0 .- f))])
    ride = count(j -> maximum(abs.(r.Vstar[:, j])) > 0.98, idx) / length(idx)
    om = r.state[9:12, idx]
    cur = count(j -> maximum(abs.((r.Vstar[:, idx[j]] .- p.kbemf .* om[:, j])) .*
                                 (p.motor.V_max / p.motor.Ra) ./ p.motor.i_max) > 0.98,
                1:length(idx)) / length(idx)
    froll = [abs(mean(om[i, :])) * p.W_ref * 6 / π for i in 1:4]       # roller passes per s
    vm = vec(mean(r.state[1:3, idx], dims=2))
    db(a) = 10 * log10(a)
    cols = (heading=hd, axis=ax, amp=amp, odd_db=db(podd / pexc), even_db=db(peven / pexc),
            tot_db=db((podd + peven) / pexc), tot_db_detrended=det_old, drift=drift,
            periodic_db=db(per_det / pexc), pexc=pexc,
            pdet=podd + peven, g05=gat(0.5), g25=gat(2.5),
            vbias_err=norm(vm0 .- vt) / norm(vt), vmean_err=norm(vm .- vt) / norm(vt),
            exc_vel_rms=std(r.state[ax, idx]) * (ax == 3 ? 1 + p.Lambda : 1.0) / norm(vt),
            volt_ride=ride, curr_ride=cur, froll_min=minimum(froll), froll_max=maximum(froll),
            Vb_max=maximum(abs.(V)))
    write_rows("bla_h$(hd)_ax$(ax)_a$(amp).csv", [cols])
end

function run_gamma(p, hd, th)
    rec, ref, vt, c = closed_loop(p, deg2rad(hd), th)
    tx = p.t_x; rows = NamedTuple[]
    for (i, t0s) in enumerate((12.0, 16.0, 20.0))
        t0 = t0s / tx; W = 2.0 / tx
        wm = window_metrics(p, rec, ref, t0, W)
        g = gamma_hat_nd(p, rec, t0, W, wm.V0w_star, c.lam_star)
        push!(rows, (heading=hd, theta=th, win=i, gamma=g.ghat, gamma_lin=g.glin,
                     rho=g.ghat / g.glin, fid=g.fid, nrej=g.nrej, ev=wm.ev_nd,
                     etaf=wm.etaf_peak, slip=wm.slip_peak_over_vstr, ride_s=wm.ride_s))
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
    base = load_base_toml()
    p = NDParams(base; mu=0.5, friction_case=2, aX=0.0, aY=0.0,
                 fix_roller_sign=true, fix_yaw_arm=true)
    hd = parse(Int, ARGS[2])
    ARGS[1] == "bla" ? run_bla(p, hd, parse(Int, ARGS[3]), parse(Float64, ARGS[4])) :
                       run_gamma(p, hd, parse(Float64, ARGS[3]))
    println("done")
end
main()
