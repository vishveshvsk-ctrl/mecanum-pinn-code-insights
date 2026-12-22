# S1 — a-priori utilisation map

Plant set: mu = 0.80, friction case 2 (p1 = 0.011, p2 = 0.000578), COM x1.0, v_nl = 1.386 m/s, mu*N_i = [63.7, 84.1, 55.6, 76.0] N.

Aggressive-transient class: ramp from rest to (u, nu, beta) at acceleration Pi_a*mu*g. eta = max over wheels and ramp of (friction-circle, voltage, current) utilisation, no-slip.

## Cruise feasibility (Pi_a = 0): max u with eta < 1, by nu (min / median / max over beta)

| nu | u_max min | u_max median | u_max max | binding at the edge (most common) |
|---|---|---|---|---|
| +0.00 | 0.60 | 0.68 | 0.90 | voltage |
| +0.25 | 0.45 | 0.45 | 0.60 | voltage |
| -0.25 | 0.45 | 0.45 | 0.60 | voltage |
| +0.50 | 0.30 | 0.38 | 0.45 | voltage |
| -0.50 | 0.30 | 0.38 | 0.45 | voltage |
| +1.00 | 0.30 | 0.30 | 0.30 | voltage |
| -1.00 | 0.30 | 0.30 | 0.30 | voltage |
| +2.00 | 0.20 | 0.20 | 0.20 | voltage |
| -2.00 | 0.20 | 0.20 | 0.20 | voltage |

## Acceleration headroom: Pi_a at eta = 1 (median over beta), by u and nu

| u \ nu | +0.00 | +0.25 | -0.25 | +0.50 | -0.50 | +1.00 | -1.00 | +2.00 | -2.00 |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.481 | 0.442 | 0.442 | 0.361 | 0.362 | 0.265 | 0.266 | 0.170 | 0.171 |
| 0.10 | 0.481 | 0.442 | 0.442 | 0.360 | 0.362 | 0.264 | 0.266 | 0.168 | 0.170 |
| 0.20 | 0.481 | 0.442 | 0.442 | 0.359 | 0.362 | 0.256 | 0.254 | 0.021 | 0.021 |
| 0.30 | 0.481 | 0.437 | 0.440 | 0.315 | 0.317 | 0.058 | 0.058 | infeas. | infeas. |
| 0.45 | 0.481 | 0.246 | 0.246 | 0.003 | 0.004 | infeas. | infeas. | infeas. | infeas. |
| 0.60 | 0.301 | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. |
| 0.75 | 0.029 | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. |
| 0.90 | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. | infeas. |

## Binding mechanism at the acceleration edge (count over all lines with a finite edge)

- friction: 718 lines (wheel 1/2/3/4: 209/106/266/137)
- voltage: 246 lines (wheel 1/2/3/4: 55/81/43/67)

Grid: 15552 points, 1728 lines; runtime 2.4 s.
