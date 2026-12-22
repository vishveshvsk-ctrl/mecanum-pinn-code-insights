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
