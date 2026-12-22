# PROVENANCE — nd_sim/data/

> Generated 2026-12-02 for the M-series ND campaign
> (instructions/nd-m-series-motion-family-runner.md).
> Git: HEAD `5c5391b5dfad508d701b952f67c13ccb71a30597` (2026-11-20).
> NOTE at provenance time: `NonDimensionalAnalysis/lib/`, `NonDimensionalAnalysis/s_series/`,
> `NonDimensionalAnalysis/nd_analysis.tex` and the PID run archive are **uncommitted
> working-tree content** on top of that HEAD; paths below refer to the working tree.

## base.toml

Copy of `trajectory_files_run_0p5_main/base.toml` (verbatim copy, 2026-12-02):
`[physics]` mu_friction = 0.5, chi = 0.005; `[platform.geometry]` h = 0.235, l = 0.15,
R = 0.05, Ra = 0.0355; `[platform.mass]` m = 30.0, m_wheel = 1.4, J_wheel = 5.87e-3,
J_roller = 1.0e-6, Is = 4.42; `[platform.com_offset]` aX = 1.6e-2, aY = -2.6e-2;
`[platform.viscous]` p1_case1 = 0.11, p2_case1 = 5.78e-3, p1_case2 = 0.011, p2_case2 = 5.78e-4;
`[platform.contact]` rollers_per_wheel = 12.

Appended sections (copied values, not imports — brief §3):

| Value | Source |
|---|---|
| `[lugre]` sigma0 = 1.64e3 | run_one.jl:276 (`LuGreParams`) |
| `[lugre]` sigma1 = 1.6 | run_one.jl:277 |
| `[lugre]` sigma0_s = 1.09e3 | run_one.jl:279 |
| `[lugre]` sigma1_s = 1.1 | run_one.jl:280 |
| `[lugre]` stiction_ratio = 1.1 | run_one.jl:282 |
| `[lugre]` v_str = 0.01 | run_one.jl:283 |
| `[lugre]` w_str = 0.01 | run_one.jl:284 |
| `[lugre]` use_mindlin = true | run_one.jl:285 |
| `[lugre]` eps_reg = 1e-4 | run_one.jl:287 |
| `[motor]` Kt = 0.0335 | hybrid_ctrl/plant.jl:23 (`MotorParams`) |
| `[motor]` Kb = 0.0335 | hybrid_ctrl/plant.jl:24 |
| `[motor]` G = 9405/364 = 25.8379… | hybrid_ctrl/plant.jl:25 |
| `[motor]` Ra = 2.0 | hybrid_ctrl/plant.jl:26 |
| `[motor]` i_max = 12.8 | hybrid_ctrl/plant.jl:30 |
| `[motor]` V_max = 24.0 | hybrid_ctrl/plant.jl:31 |
| `[motor]` dV_max = 200.0 | hybrid_ctrl/plant.jl:32 |
| `[motor]` eta = 0.9 | hybrid_ctrl/plant.jl:33 |
| `[motor]` tau_f = 0.01 | hybrid_ctrl/plant.jl:34 |
| `[platform.structural]` delta = [-pi/4, pi/4, pi/4, -pi/4] | run_one.jl:106 |
| `[platform.structural]` Max_torque = 10.0 | run_one.jl:128 (legacy mixer saturation) |
| `[platform.structural]` gravity = 9.81 | run_one.jl:104,139 |

Wheel centres `wc_x = [h,h,-h,-h]`, `wc_y = [l,-l,l,-l]` (run_one.jl:107) and
`ms = m + 4*m_wheel` (run_one.jl:99) are derived in `NDParams`, not stored.

## pid_tuning.json

Archived PID-CT tuning, `hybrid_ctrl_v2/runs_pid_v3/seed5/pid_v2_ct_clean/best_config.json`
(lowest `best_score` = 0.14319083322409196 of the five seeds; same selection rule as
`s3_closed_loop.jl:58-63` `PID_GAINS` and `s2_cruise_linearity.jl:78-85` `tuned_lambda`):
lam_inner_x = 0.09814893097003217 s, lam_inner_y = 0.11398679885558691 s,
lam_inner_psi = 0.037052778157993835 s, N = 4.0, feedforward = true.
Kept as dimensional seconds values; converted to ND (lambda/t_x) in code.

## Other frozen constants used by the ND controller (in code, cited at point of use)

| Constant | Value | Source |
|---|---|---|
| PID anti-windup per-wheel p95 (CT) | 2.389*2 = 4.778 N m | lib/controllers_v2.jl:257 `imax_from_measured` |
| Governor safety margin | 0.9 | lib/controllers_v2.jl:131 `PhysicalLimits` |
| a_cap (friction-circle intercepts) | (2.93, 2.86, 9.62)*(mu/0.5) | lib/controllers_v2.jl:141 |
| vcmd_clamp override | (2*v_nl, 2*v_nl, 2*v_nl/h) | s_series/s3_closed_loop.jl:69 `make_pid` |
| Rates: f_est = f_pid = f_mix = 1000 Hz, f_fuzzy = 50 Hz | | hybrid_ctrl/config.jl:37-54 `HybridConfig` |
| Sawtooth: TANH_K = 60 | | run_one.jl:204-218 |
| Solver: FBDF, reltol 1e-9, dtmax 1e-3 s | | s_series/s3_closed_loop.jl:299; hybrid_ctrl/config.jl:56-59 |
| S3 replay: FS_CB = 1000 Hz, FS_REP = 500 Hz, W = 2.0 s | | s_series/s3_closed_loop.jl:255-257 |
| Probe RNG seed | 7 | s_series/s3_closed_loop.jl:338 |
| COM sets c0/w1..w4 | brief §4 table | instructions/nd-m-series-motion-family-runner.md |

## I_G (parallel-axis base inertia)

`I_G = Is_base - m*(aX_base^2 + aY_base^2) = 4.42 - 30*(0.016^2 + 0.026^2) = 4.39204 kg m^2`.
Per COM set: `Is = I_G + m*(aX^2 + aY^2)` (iota_G fixed), as in
`s2_cruise_linearity.jl:49-54`.
