# Provenance of nd_sim_claude/data

Copied once on 2026-12-02 at git commit `5c5391b`. Paths are relative to the repo root.

| Value(s) | Source |
|---|---|
| platform.geometry, mass, com_offset, viscous | `trajectory_files_run_0p5_main/base.toml` [platform.*] |
| contact.rollers_per_wheel, Max_torque | same file, [platform.contact]; Max_torque = 10.0 also hard-coded in `run_one.jl` PlatformParams |
| contact.chi = 0.005 | same file, [physics] chi |
| environment.g = 9.81 | `run_one.jl` PlatformParams (N_total, N_per_roller) |
| friction.sigma*, stiction_ratio, v_str, w_str, eps_reg_* | `run_one.jl` LuGreParams (lines ~275-288); eps_reg = 1e-4 split into _v and _w |
| friction.eps_z = 1e-9 | `run_one.jl` lugre_dyn_rates, znorm = sqrt(zx^2+zy^2+1e-18) |
| motor.* | `hybrid_ctrl/plant.jl` MotorParams; sign_steepness from _smoothsign(x, k=200) |
| controller.a_cap_mu05, safety_margin | `NonDimensionalAnalysis/lib/controllers_v2.jl` PhysicalLimits |
| controller.p95_ct, p95_fb | same file, imax_from_measured |
| controller.vcmd_clamp_vnl | `s_series/s3_closed_loop.jl` make_pid (2*VNL, 2*VNL, 2*VNL/h) |
| controller.f_mix_hz, f_pid_hz | `hybrid_ctrl/config.jl` HybridConfig |
| pid_tuning.json | `hybrid_ctrl_v2/runs_pid_v3/seed5/pid_v2_ct_clean/best_config.json` (lowest best_score of seeds 1-5, the S3 PID_GAINS rule) |
