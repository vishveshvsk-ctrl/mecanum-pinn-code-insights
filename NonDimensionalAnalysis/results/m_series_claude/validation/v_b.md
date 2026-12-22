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
