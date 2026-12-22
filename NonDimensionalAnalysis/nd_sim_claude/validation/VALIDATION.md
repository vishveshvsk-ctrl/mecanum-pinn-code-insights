# Validation of nd_sim_claude

Run date 2026-12-02. Legacy mode = `fix_roller_sign=false, fix_yaw_arm=true`. The legacy voltage plant
(`hybrid_ctrl/plant.jl`) already uses the yaw arm `p_y + DY`; only `run_one.jl` uses `p_y`. So with the
flags in legacy mode the only difference from the campaign setting is the roller `C-hat M_z` sign, and
`fix_yaw_arm=false` reproduces the `run_one.jl` plant. The campaign runs with both fixes on.

Legacy encoder noise: the S3 mixer inverts the motor map with noisy encoder wheel speeds (0.01 rad/s) even
with the `:clean` oracle. Check (c) therefore compares against a noise-free re-run of the legacy point (noise
switched off inside the validation process only; no legacy file is edited) with gamma early exit off.

## Summary

| check | result | detail |
|---|---|---|
| (a) RHS, 3 COM sets x 1000 states | **PASS** | max error 4.3e-12 (limit 1e-10). Roller flag changes roller rows only. Yaw flag changes the three body rows (the yaw moment reaches them through M^-1) |
| inverse_util_nd vs S3 `util_max` | **PASS** | 4.8e-16 |
| (b) open loop, 10 s | **not met at reltol 1e-9** | body velocity 1.1e-5 vs 1e-6 limit. The legacy solver's own error against a reltol-1e-13 reference is 1.7e-5, and ND's is 1.7e-5. At reltol 1e-12 both are within 1.2e-6 of each other and ND is 8e-8 from the reference |
| (c1) controller + mixer fed legacy states | **PASS** | 3.7e-13 V over 3859 ticks |
| (c2) ev_nd, gamma_lin on the identical legacy record | **PASS** | 1.2e-15 and 2e-15 (limit 1e-6) |
| (c2) gamma_hat on the identical legacy record | **not met at reltol 1e-9** | 1.3e-3; shrinks to 2.6e-5 (reltol 1e-11) and 2.6e-8 (cruise window, 1e-12) |
| (c3) free-running closed loop, ev_nd | **not met at reltol 1e-9** | 2e-6; 3e-9 at reltol 1e-12 |
| (d) similarity | **PASS at reltol 1e-13** | NDParams identical to 8e-16; trajectories 5e-6 (velocity) at reltol 1e-9, 2e-9 at 1e-13 |
| reference kinematics, 41 entries | **PASS** | psidot, position rate, tangent Vy, crab psidot, window coverage |

The 1e-6 targets are below what FBDF at reltol 1e-9 can deliver for *any* implementation, because the
callback restarts the multistep method every millisecond: the legacy solver differs from its own
reltol-1e-13 solution by 1.7e-5 in body velocity and about 1e-4 in the bristle states. In every refinement
table the ND and legacy solutions converge to each other as the tolerance tightens. Solver-free parts of the
code (RHS, controller, mixer, gamma_lin, ev_nd) match to 1e-12 or better.

## (a) RHS equivalence (mu = 0.5, case 2, 1000 states per COM)

Error per component: |ND - legacy| / |legacy|. `floored` divides by max(|legacy|, 1e-6 x largest |legacy| in that component over all states), so cancellation near zero crossings is not read as error.

**COM as-built** (0.016, -0.026)

| group | max raw rel. | max floored rel. | fraction raw > 1e-10 |
|---|---|---|---|
| Vx,Vy | 2.34e-13 | 2.34e-13 | 0.00e+00 |
| psidot | 1.41e-13 | 1.41e-13 | 0.00e+00 |
| psi | 2.52e-16 | 2.52e-16 | 0.00e+00 |
| theta | 2.82e-16 | 2.82e-16 | 0.00e+00 |
| omega | 2.71e-13 | 2.71e-13 | 0.00e+00 |
| gamma | 1.12e-12 | 1.12e-12 | 0.00e+00 |
| pos | 3.27e-13 | 3.27e-13 | 0.00e+00 |
| zx,zy | 1.34e-12 | 1.34e-12 | 0.00e+00 |
| zs | 5.11e-15 | 5.11e-15 | 0.00e+00 |

legacy-mode result: max floored error 1.34e-12 -> **PASS**

- flag toggled `roller`: changed state rows [13, 14, 15, 16], allowed [13, 14, 15, 16] -> **PASS**
- flag toggled `yaw`: changed state rows [1, 2, 3], allowed [1, 2, 3] -> **PASS**

**COM w1** (0.0772, 0.0493)

| group | max raw rel. | max floored rel. | fraction raw > 1e-10 |
|---|---|---|---|
| Vx,Vy | 1.05e-13 | 1.05e-13 | 0.00e+00 |
| psidot | 1.69e-13 | 1.69e-13 | 0.00e+00 |
| psi | 2.52e-16 | 2.52e-16 | 0.00e+00 |
| theta | 2.82e-16 | 2.82e-16 | 0.00e+00 |
| omega | 9.63e-14 | 9.63e-14 | 0.00e+00 |
| gamma | 2.38e-13 | 2.38e-13 | 0.00e+00 |
| pos | 3.27e-13 | 3.27e-13 | 0.00e+00 |
| zx,zy | 1.34e-12 | 1.34e-12 | 0.00e+00 |
| zs | 5.11e-15 | 5.11e-15 | 0.00e+00 |

legacy-mode result: max floored error 1.34e-12 -> **PASS**

- flag toggled `roller`: changed state rows [13, 14, 15, 16], allowed [13, 14, 15, 16] -> **PASS**
- flag toggled `yaw`: changed state rows [1, 2, 3], allowed [1, 2, 3] -> **PASS**

**COM w4** (-0.0772, -0.0493)

| group | max raw rel. | max floored rel. | fraction raw > 1e-10 |
|---|---|---|---|
| Vx,Vy | 4.30e-12 | 4.30e-12 | 0.00e+00 |
| psidot | 1.50e-13 | 1.50e-13 | 0.00e+00 |
| psi | 2.52e-16 | 2.52e-16 | 0.00e+00 |
| theta | 2.82e-16 | 2.82e-16 | 0.00e+00 |
| omega | 7.62e-13 | 7.62e-13 | 0.00e+00 |
| gamma | 1.33e-12 | 1.33e-12 | 0.00e+00 |
| pos | 3.27e-13 | 3.27e-13 | 0.00e+00 |
| zx,zy | 1.34e-12 | 1.34e-12 | 0.00e+00 |
| zs | 5.11e-15 | 5.11e-15 | 0.00e+00 |

legacy-mode result: max floored error 4.30e-12 -> **PASS**

- flag toggled `roller`: changed state rows [13, 14, 15, 16], allowed [13, 14, 15, 16] -> **PASS**
- flag toggled `yaw`: changed state rows [1, 2, 3], allowed [1, 2, 3] -> **PASS**

## inverse_util_nd vs S3 util_max (100 points)

max relative error 4.78e-16 -> **PASS**


## (b) open loop, 10 s (mu = 0.5, case 2, legacy flags)

Relative error = max_t |ND - legacy| / max_t |legacy| per state group.

**legacy-equivalent abstol** (5000 samples)

| group | rel. error | tolerance |
|---|---|---|
| body velocity | 1.08e-05 | 1e-06 |
| psi | 3.12e-06 | - |
| wheel speed | 3.28e-05 | - |
| roller speed | 1.34e-04 | - |
| position | 1.75e-06 | - |
| bristles zx,zy | 1.04e-04 | 1e-04 |
| bristle zs | 2.11e-04 | 1e-04 |

peak legacy |V| = 0.152 m/s

**campaign abstol_nd()** (5000 samples)

| group | rel. error | tolerance |
|---|---|---|
| body velocity | 3.42e-05 | 1e-06 |
| psi | 1.73e-05 | - |
| wheel speed | 1.15e-04 | - |
| roller speed | 1.41e-03 | - |
| position | 8.89e-06 | - |
| bristles zx,zy | 8.37e-04 | 1e-04 |
| bristle zs | 1.96e-03 | 1e-04 |

peak legacy |V| = 0.152 m/s

(b) -> **FAIL**


### Refinement (4 s; abstol scaled with reltol; reference = legacy at reltol 1e-13)

| reltol | group | ND vs legacy | legacy vs ref | ND vs ref |
|---|---|---|---|---|
| 1e-09 | body velocity | 1.08e-05 | 1.65e-05 | 1.69e-05 |
| 1e-09 | roller speed | 2.55e-05 | 1.20e-04 | 1.41e-04 |
| 1e-09 | bristles zx,zy | 9.79e-05 | 1.26e-04 | 1.05e-04 |
| 1e-09 | bristle zs | 5.11e-05 | 2.27e-04 | 2.68e-04 |
| 1e-10 | body velocity | 7.12e-06 | 1.00e-05 | 6.86e-06 |
| 1e-10 | roller speed | 8.25e-05 | 4.84e-05 | 1.31e-04 |
| 1e-10 | bristles zx,zy | 7.41e-05 | 3.87e-05 | 9.07e-05 |
| 1e-10 | bristle zs | 1.93e-04 | 8.84e-05 | 2.15e-04 |
| 1e-11 | body velocity | 3.65e-06 | 3.93e-06 | 1.98e-06 |
| 1e-11 | roller speed | 4.62e-05 | 2.97e-05 | 2.61e-05 |
| 1e-11 | bristles zx,zy | 3.72e-05 | 2.18e-05 | 3.79e-05 |
| 1e-11 | bristle zs | 8.00e-05 | 5.11e-05 | 4.35e-05 |
| 1e-12 | body velocity | 1.15e-06 | 1.22e-06 | 8.34e-08 |
| 1e-12 | roller speed | 3.70e-06 | 3.74e-06 | 6.69e-07 |
| 1e-12 | bristles zx,zy | 1.02e-05 | 1.02e-05 | 6.02e-07 |
| 1e-12 | bristle zs | 5.50e-06 | 5.60e-06 | 1.56e-06 |

## (c) closed loop + gamma-hat (mu = 0.5, case 1, legacy flags)

Point: transient u=0.2, nu=0.5, beta=225, Pi_a=0.1. Reference = legacy S3 re-run with the mixer encoder noise zeroed, no gamma early exit.

### c1. Controller + mixer, fed the legacy states tick by tick (3859 ticks)
max voltage difference 3.72e-13 V (relative 2.12e-14) -> **PASS**

### c2. gamma-hat code on the identical legacy record

ev_nd on that record: legacy 0.006540664306, ND 0.006540664306 (rel 1.2e-15)

| window | quantity | legacy | ND | rel. diff |
|---|---|---|---|---|
| ramp | gamma_hat | 0.4121626129 | 0.4123062747 | 3.49e-04 |
| ramp | gamma_lin | 0.9997985248 | 0.9997985248 | 1.11e-16 |
| ramp | fid | 0.0035055553 | 0.0037315151 | 6.45e-02 |
| ramp | rejected / probes | 8 / 46 | 8 / 46 | |
| cruise | gamma_hat | 0.4203899820 | 0.4198497156 | 1.29e-03 |
| cruise | gamma_lin | 1.5899592026 | 1.5899592026 | 1.96e-15 |
| cruise | fid | 0.0005839211 | 0.0005001665 | 1.43e-01 |
| cruise | rejected / probes | 6 / 46 | 6 / 46 | |

solver-free quantities (ev_nd, gamma_lin): worst 1.96e-15 vs 1e-6 -> **PASS**; gamma_hat (two independent replay solves at reltol 1e-9): worst 1.29e-03 vs 1e-6 -> **FAIL**

### c2b. gamma-hat refinement (same record; both replay solvers tightened, abstol scaled)

| reltol | window | legacy gamma_hat | ND gamma_hat | rel. diff |
|---|---|---|---|---|
| 1e-11 | ramp | 0.4123445966 | 0.4123637084 | 4.63e-05 |
| 1e-11 | cruise | 0.4201187971 | 0.4201081931 | 2.52e-05 |
| 1e-12 | ramp | 0.4123433313 | 0.4123523563 | 2.19e-05 |
| 1e-12 | cruise | 0.4201156434 | 0.4201156324 | 2.60e-08 |

### c3. Free-running closed loop, each with its own solver (abstol scaled with reltol)

| reltol | max rel. body-velocity diff | max rel. voltage diff | ev_nd legacy | ev_nd ND | rel. diff |
|---|---|---|---|---|---|
| 1e-09 | 5.46e-06 | 2.40e-04 | 0.0065406643 | 0.0065406510 | 2.03e-06 |
| 1e-11 | 1.87e-06 | 2.29e-06 | 0.0065403709 | 0.0065403801 | 1.41e-06 |
| 1e-12 | 5.41e-09 | 7.84e-09 | 0.0065403546 | 0.0065403546 | 3.10e-09 |

Archived S3 row (noisy mixer, early exit, rounded), for information: ev_nd 0.00681, gamma_hat 0.4194, gamma_lin 1.4311. Noise-free legacy re-run: ev_nd 0.00654, gamma_hat 0.4204.

Same point, case 2, both fixes on: completed (3860 samples), ramp gamma_hat 1.0245, gamma_lin 0.9999, fid 1.15e-02.

## (d) similarity (length x1.7, mass x2.3, mu x1.4)

NDParams fields (excluding scales and the unit conversion t_x_s): max relative difference 8.33e-16 (field K).
Dimensional: t_x 2.5564 vs 2.8170 s, V 12.539 vs 19.344 m/s, mu 0.50 vs 0.70.

Closed-loop tangent ellipse, 4 s of set 1. Relative difference = max |x1 - x2| / max |x1|; abstol scaled with reltol.
Pass limits (at the tightest reltol): 1e-6 velocities and voltage, 1e-4 bristles.

| reltol | body velocity | wheel speed | bristles | wheel voltage |
|---|---|---|---|---|
| 1e-09 | 5.48e-06 | 4.17e-05 | 3.82e-03 | 5.08e-05 |
| 1e-11 | 2.10e-06 | 1.66e-05 | 1.85e-03 | 2.06e-05 |
| 1e-12 | 3.72e-07 | 1.75e-06 | 2.21e-05 | 1.66e-06 |
| 1e-13 | 2.01e-09 | 1.65e-08 | 1.75e-06 | 2.00e-08 |

(d) -> **PASS**

## Reference kinematics (all 41 plan entries)

| id | psidot err | position-rate err | max |Vy| (tangent) | max |psidot| (crab) | windows in [0,T] |
|---|---|---|---|---|---|
| oct_u20_L | 0.0e+00 | 3.5e-09 | - | - | yes |
| oct_u20_M | 0.0e+00 | 2.0e-06 | - | - | yes |
| oct_u20_H | 0.0e+00 | 2.0e-08 | - | - | yes |
| oct_u45_L | 0.0e+00 | 4.6e-09 | - | - | yes |
| oct_u45_M | 0.0e+00 | 4.6e-09 | - | - | yes |
| oct_u45_H | 0.0e+00 | 1.8e-06 | - | - | yes |
| crc_L | 0.0e+00 | 2.8e-10 | - | 0.0e+00 | yes |
| crc_M | 0.0e+00 | 1.9e-10 | - | 0.0e+00 | yes |
| crc_H | 0.0e+00 | 2.7e-10 | - | 0.0e+00 | yes |
| cre_d000_M | 0.0e+00 | 3.7e-10 | - | 0.0e+00 | yes |
| cre_d000_H | 0.0e+00 | 3.6e-10 | - | 0.0e+00 | yes |
| cre_d045_M | 0.0e+00 | 3.8e-10 | - | 0.0e+00 | yes |
| cre_d045_H | 0.0e+00 | 2.9e-10 | - | 0.0e+00 | yes |
| cre_d090_M | 0.0e+00 | 2.7e-10 | - | 0.0e+00 | yes |
| cre_d090_H | 0.0e+00 | 2.9e-10 | - | 0.0e+00 | yes |
| cre_d135_M | 0.0e+00 | 3.8e-10 | - | 0.0e+00 | yes |
| cre_d135_H | 0.0e+00 | 2.3e-10 | - | 0.0e+00 | yes |
| tge_p_L | 2.0e-09 | 1.7e-09 | 1.9e-17 | - | yes |
| tge_p_M | 1.0e-09 | 6.9e-10 | 3.6e-17 | - | yes |
| tge_p_H | 6.2e-10 | 3.4e-10 | 3.1e-17 | - | yes |
| tge_m_L | 1.8e-09 | 1.7e-09 | 6.5e-18 | - | yes |
| tge_m_M | 7.3e-10 | 6.9e-10 | 1.4e-17 | - | yes |
| tge_m_H | 5.8e-10 | 3.4e-10 | 1.7e-17 | - | yes |
| cvo_d000_n05_H | 7.1e-10 | 5.3e-09 | - | - | yes |
| cvo_d000_n15_H | 7.2e-10 | 3.2e-09 | - | - | yes |
| cvo_d045_n05_H | 5.0e-10 | 3.8e-09 | - | - | yes |
| cvo_d045_n15_H | 8.7e-10 | 3.1e-09 | - | - | yes |
| cvo_d090_n05_H | 7.4e-10 | 5.4e-09 | - | - | yes |
| cvo_d090_n15_H | 9.3e-10 | 3.3e-09 | - | - | yes |
| cvo_d135_n05_H | 5.0e-10 | 3.8e-09 | - | - | yes |
| cvo_d135_n15_H | 8.7e-10 | 3.1e-09 | - | - | yes |
| cvo_d180_n05_H | 7.1e-10 | 5.3e-09 | - | - | yes |
| cvo_d180_n15_H | 7.2e-10 | 3.2e-09 | - | - | yes |
| cvo_d225_n05_H | 5.0e-10 | 3.8e-09 | - | - | yes |
| cvo_d225_n15_H | 8.7e-10 | 3.1e-09 | - | - | yes |
| cvo_d270_n05_H | 7.4e-10 | 5.4e-09 | - | - | yes |
| cvo_d270_n15_H | 9.3e-10 | 3.3e-09 | - | - | yes |
| cvo_d315_n05_H | 5.0e-10 | 3.8e-09 | - | - | yes |
| cvo_d315_n15_H | 8.7e-10 | 3.1e-09 | - | - | yes |
| spc_v000_H | 9.1e-10 | 0.0e+00 | - | - | yes |
| spc_v050_H | 9.4e-10 | 2.8e-09 | - | - | yes |

reference kinematics -> **PASS**

