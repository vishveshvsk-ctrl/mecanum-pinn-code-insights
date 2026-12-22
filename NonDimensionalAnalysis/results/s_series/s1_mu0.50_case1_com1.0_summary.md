# S1 — a-priori utilisation map

Plant set: mu = 0.50, friction case 1 (p1 = 0.11, p2 = 0.00578), COM x1.0, v_nl = 1.386 m/s, mu*N_i = [39.8, 52.5, 34.8, 47.5] N.

Aggressive-transient class: ramp from rest to (u, nu, beta) at acceleration Pi_a*mu*g. eta = max over wheels and ramp of (friction-circle, voltage, current) utilisation, no-slip.

## Cruise feasibility (Pi_a = 0): max u with eta < 1, by nu (min / median / max over beta)

| nu | u_max min | u_max median | u_max max | binding at the edge (most common) |
|---|---|---|---|---|
| +0.00 | 0.45 | 0.60 | 0.60 | voltage |
| +0.25 | 0.30 | 0.45 | 0.45 | voltage |
| -0.25 | 0.30 | 0.45 | 0.45 | voltage |
| +0.50 | 0.30 | 0.30 | 0.45 | voltage |
| -0.50 | 0.30 | 0.30 | 0.30 | voltage |
| +1.00 | 0.20 | 0.20 | 0.30 | voltage |
| -1.00 | 0.20 | 0.20 | 0.30 | voltage |
| +2.00 | 0.10 | 0.10 | 0.10 | voltage |
| -2.00 | 0.10 | 0.10 | 0.10 | voltage |

## Acceleration headroom: Pi_a at eta = 1 (median over beta), by u and nu

| u \ nu | +0.00 | +0.25 | -0.25 | +0.50 | -0.50 | +1.00 | -1.00 | +2.00 | -2.00 |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.481 | 0.442 | 0.442 | 0.362 | 0.362 | 0.266 | 0.266 | 0.171 | 0.171 |
| 0.10 | 0.481 | 0.442 | 0.442 | 0.362 | 0.362 | 0.265 | 0.266 | 0.171 | 0.171 |
| 0.20 | 0.481 | 0.442 | 0.442 | 0.359 | 0.362 | 0.264 | 0.266 | infeas. | infeas. |
| 0.30 | 0.481 | 0.436 | 0.442 | 0.334 | 0.334 | infeas. | infeas. | infeas. | infeas. |
| 0.45 | 0.481 | 0.088 | 0.085 | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. |
| 0.60 | 0.025 | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. |
| 0.75 | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. |
| 0.90 | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. |

## Binding mechanism at the acceleration edge (count over all lines with a finite edge)

- friction: 733 lines (wheel 1/2/3/4: 209/121/258/145)
- voltage: 68 lines (wheel 1/2/3/4: 12/25/10/21)

Grid: 15552 points, 1728 lines; runtime 2.5 s.
