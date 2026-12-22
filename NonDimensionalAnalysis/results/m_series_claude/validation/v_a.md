## (a) RHS equivalence (mu = 0.5, case 2, 1000 states per COM)

Error per component: |ND - legacy| / |legacy|. `floored` divides by max(|legacy|, 1e-6 x largest |legacy| in that component over all states), so cancellation near zero crossings is not read as error.

**COM as-built** (0.016, -0.026)

| group | max raw rel. | max floored rel. | fraction raw > 1e-10 |
|---|---|---|---|
| Vx,Vy | 2.69e-13 | 2.69e-13 | 0.00e+00 |
| psidot | 1.41e-13 | 1.41e-13 | 0.00e+00 |
| psi | 2.52e-16 | 2.52e-16 | 0.00e+00 |
| theta | 2.82e-16 | 2.82e-16 | 0.00e+00 |
| omega | 9.98e-14 | 9.98e-14 | 0.00e+00 |
| gamma | 3.99e-13 | 3.99e-13 | 0.00e+00 |
| pos | 3.27e-13 | 3.27e-13 | 0.00e+00 |
| zx,zy | 7.66e-13 | 7.66e-13 | 0.00e+00 |
| zs | 2.37e-14 | 2.37e-14 | 0.00e+00 |

legacy-mode result: max floored error 7.66e-13 -> **PASS**

- flag toggled `roller`: changed state rows [13, 14, 15, 16], allowed [13, 14, 15, 16] -> **PASS**
- flag toggled `yaw`: changed state rows [1, 2, 3], allowed [1, 2, 3] -> **PASS**

**COM w1** (0.0772, 0.0493)

| group | max raw rel. | max floored rel. | fraction raw > 1e-10 |
|---|---|---|---|
| Vx,Vy | 2.15e-13 | 2.15e-13 | 0.00e+00 |
| psidot | 1.61e-13 | 1.61e-13 | 0.00e+00 |
| psi | 2.52e-16 | 2.52e-16 | 0.00e+00 |
| theta | 2.82e-16 | 2.82e-16 | 0.00e+00 |
| omega | 4.06e-14 | 4.06e-14 | 0.00e+00 |
| gamma | 1.52e-12 | 1.52e-12 | 0.00e+00 |
| pos | 3.27e-13 | 3.27e-13 | 0.00e+00 |
| zx,zy | 7.66e-13 | 7.66e-13 | 0.00e+00 |
| zs | 2.37e-14 | 2.37e-14 | 0.00e+00 |

legacy-mode result: max floored error 1.52e-12 -> **PASS**

- flag toggled `roller`: changed state rows [13, 14, 15, 16], allowed [13, 14, 15, 16] -> **PASS**
- flag toggled `yaw`: changed state rows [1, 2, 3], allowed [1, 2, 3] -> **PASS**

**COM w4** (-0.0772, -0.0493)

| group | max raw rel. | max floored rel. | fraction raw > 1e-10 |
|---|---|---|---|
| Vx,Vy | 3.49e-13 | 3.49e-13 | 0.00e+00 |
| psidot | 1.48e-13 | 1.48e-13 | 0.00e+00 |
| psi | 2.52e-16 | 2.52e-16 | 0.00e+00 |
| theta | 2.82e-16 | 2.82e-16 | 0.00e+00 |
| omega | 1.74e-13 | 1.74e-13 | 0.00e+00 |
| gamma | 1.56e-12 | 1.56e-12 | 0.00e+00 |
| pos | 3.27e-13 | 3.27e-13 | 0.00e+00 |
| zx,zy | 7.66e-13 | 7.66e-13 | 0.00e+00 |
| zs | 2.37e-14 | 2.37e-14 | 0.00e+00 |

legacy-mode result: max floored error 1.56e-12 -> **PASS**

- flag toggled `roller`: changed state rows [13, 14, 15, 16], allowed [13, 14, 15, 16] -> **PASS**
- flag toggled `yaw`: changed state rows [1, 2, 3], allowed [1, 2, 3] -> **PASS**

## inverse_util_nd vs S3 util_max (100 points)

max relative error 4.78e-16 -> **PASS**

