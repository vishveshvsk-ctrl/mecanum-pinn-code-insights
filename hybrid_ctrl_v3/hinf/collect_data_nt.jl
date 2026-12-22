# Closed-loop data for the H-infinity weights, NOISY-ORACLE protocol (same as the PID-CT / ASMC
# noisy stage): corrected noisy-tuned PI-FF (seed 4) with raw noisy sensor state as feedback, no ESKF,
# on the 14 tuning trajectories, one noise seed (201-204) per process. verr = noisy state - truth.
#
#   julia --project=. -t 1 hybrid_ctrl_v3/hinf/collect_data_nt.jl <noise_seed>
#
# Per run, at 1 kHz (N x 3 matrices, axes X, Y, psi):
#   v     true body velocity          verr  ESKF velocity minus true
#   tau   wrench applied after the motor model (all saturations included)
#   tau_d tau minus the no-slip model wrench  me*vdot + de*v + coupling
# written to ../data/hinf_weight_data_nt/<trajectory>_ns<seed>.f64, raw column-major Float64
# N x 12 (v, verr, tau, tau_d), read by fit_weights.py
include(joinpath(@__DIR__, "common.jl"))

function signals(probe, motor, lim)
    N = length(probe) - 1
    v = zeros(N, 3); verr = zeros(N, 3); tau = zeros(N, 3); tau_d = zeros(N, 3)
    me, de, R, m, ms, aX, aY = lim.m_eff, lim.d_eff, lim.R, lim.m, lim.ms, lim.aX, lim.aY
    for k in 1:N
        a, b = probe[k], probe[k+1]
        # b.v_cmd is the voltage held over (t_k, t_k+1]: the probe is logged before the mixer runs
        dt = b.t - a.t
        um = (a.u .+ b.u) ./ 2
        Vx, Vy, wz = um[1], um[2], um[3]
        Vdx, Vdy, al = ((b.u[i] - a.u[i]) / dt for i in 1:3)
        M = Main.PlantMod.motor_torque(b.v_cmd, SVector(um[9], um[10], um[11], um[12]), motor)
        W = SVector(M[1] + M[2] + M[3] + M[4],
                    -M[1] + M[2] + M[3] - M[4],
                    (-M[1] + M[2] - M[3] + M[4]) / lim.lever)
        Wc = SVector(me[1]*Vdx + de[1]*Vx + R*(-ms*wz*Vy - m*aX*wz^2 - m*aY*al),
                     me[2]*Vdy + de[2]*Vy + R*( ms*wz*Vx - m*aY*wz^2 + m*aX*al),
                     me[3]*al + de[3]*wz - m*aY*(Vdx - wz*Vy) + m*aX*(Vdy + wz*Vx))
        for i in 1:3
            v[k, i] = a.u[i]; verr[k, i] = a.xhat[i] - a.u[i]
            tau[k, i] = W[i]; tau_d[k, i] = W[i] - Wc[i]
        end
    end
    return (; v, verr, tau, tau_d)
end

function collect_seed(ns)
    g = JSON.parsefile(joinpath(HREPO, "hybrid_ctrl_v3", "runs_pid", "seed4", "pid_v2_ct_noisy", "best_config.json"))["best_gains"]
    kw = (lam_inner_x=g["lam_inner_x"], lam_inner_y=g["lam_inner_y"], lam_inner_psi=g["lam_inner_psi"],
          N=g["N"], feedforward=g["feedforward"])
    motor = Main.PlantMod.MotorParams()
    out = joinpath(HREPO, "..", "data", "hinf_weight_data_nt"); mkpath(out)
    n = 0
    for tr in trajset(:train14_v3, "trajectory_files_run_0p5_main")
        po = build_controller_v2(:pid, kw)[3]
        probe, _, _, bus = run_controller_v2(:pid, :noisy, tr; pid_o=po, seed=ns)
        x = signals(probe, motor, build_controller_v2(:pid, kw)[3].lim)
        write(joinpath(out, "$(tr.name)_ns$ns.f64"), hcat(x.v, x.verr, x.tau, x.tau_d))
        Main.SchedulerMod.clear_probe_log!(bus); n += 1
    end
    println("\nseed $ns: $n runs written")
end

collect_seed(parse(Int, ARGS[1]))
