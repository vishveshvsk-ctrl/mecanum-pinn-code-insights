# S3 — closed-loop tipping points (mu0.80_case2_com1.0)

508 evaluations, 306 lines/points. Wall time per evaluation: median 8 s.

| class | infeasible | governed | poor_track | tracks | linear (tracks & gamma<1) |
|---|---|---|---|---|---|
| transient | 0 | 19 | 3 | 314 | 93 |
| reversal | 0 | 6 | 0 | 44 | 7 |
| creep | 0 | 28 | 9 | 13 | 5 |

## transient: tipping acceleration demand Pi_a* (median over beta)

| u \ nu | +0.00 | -0.25 | +0.25 | -0.50 | +0.50 | -1.00 | +1.00 | -2.00 | +2.00 |
|---|---|---|---|---|---|---|---|---|---|
| 0.10 | 0.273 (6N) | 0.127 (7N) | 0.203 (6N) |  (8N) | 0.068 (7N) | 0.153 (6N) | 0.035 (7N) | 0.131 (2L) | 0.085 (1L,3N) |
| 0.20 | 0.268 (7N) |  (8N) |  (8N) |  (8N) |  (8N) |  (8N) | 0.195 (1L,6N) |  (4N) |  (4N) |
| 0.30 | 0.500 (7N) |  (1L,7N) | 0.383 (7N) |  (8N) |  (8N) |  (4N) |  (4N) | – | – |
| 0.45 |  (8N) |  (8N) |  (8N) |  (4N) |  (4N) | – | – | – | – |

(nL = lines linear up to the S1 envelope edge, nN = non-linear already at the gentlest demand.)

Mechanism at the tipping point: model 186, motor 19, friction 6

By direction (median Pi_a* over u, nu; lines that tip):

| beta | 0 | 45 | 90 | 135 | 180 | 225 | 270 | 315 |
|---|---|---|---|---|---|---|---|---|
| Pi_a* | 0.143 | 0.122 | 0.268 | – | 0.156 | 0.072 | 0.157 | 0.103 |

## reversal: tipping acceleration demand Pi_a* (median over beta)

| u \ nu | +0.00 | -0.50 | +0.50 | -1.00 | +1.00 |
|---|---|---|---|---|---|
| 0.10 | 0.087 (6N) |  (8N) |  (8N) |  (8N) |  (8N) |

(nL = lines linear up to the S1 envelope edge, nN = non-linear already at the gentlest demand.)

Mechanism at the tipping point: stick 36, motor 4

By direction (median Pi_a* over u, nu; lines that tip):

| beta | 0 | 45 | 90 | 135 | 180 | 225 | 270 | 315 |
|---|---|---|---|---|---|---|---|---|
| Pi_a* | 0.078 | – | – | – | 0.096 | – | – | – |

## creep / docking (V0 = k * v_str)

| k | nu | n | linear | gamma_hat median / max | hold gamma_hat median | eta_f peak max |
|---|---|---|---|---|---|---|
| 0.5 | -0.5 | 1 | 0 | 0.000 / 0.000 | – | 0.060 |
| 0.5 | +0.0 | 8 | 0 | 0.000 / 333.113 | 56.432 | 0.111 |
| 0.5 | +0.5 | 1 | 0 | 0.000 / 0.000 | – | 0.081 |
| 1 | -0.5 | 1 | 0 | 0.000 / 0.000 | – | 0.045 |
| 1 | +0.0 | 8 | 0 | 5.167 / 55.003 | 43.062 | 0.109 |
| 1 | +0.5 | 1 | 0 | 0.000 / 0.000 | – | 0.063 |
| 2 | -0.5 | 1 | 0 | 0.000 / 0.000 | – | 0.056 |
| 2 | +0.0 | 8 | 0 | 1.604 / 8.097 | 6.726 | 0.074 |
| 2 | +0.5 | 1 | 0 | 0.000 / 0.000 | – | 0.102 |
| 5 | -0.5 | 1 | 0 | 51.498 / 51.498 | 32.814 | 0.081 |
| 5 | +0.0 | 8 | 2 | 0.210 / 2.081 | 27.259 | 0.106 |
| 5 | +0.5 | 1 | 0 | 37.876 / 37.876 | 26.424 | 0.082 |
| 10 | -0.5 | 1 | 0 | 22.024 / 22.024 | 2.909 | 0.102 |
| 10 | +0.0 | 8 | 3 | 0.176 / 1.217 | 10.947 | 0.099 |
| 10 | +0.5 | 1 | 0 | 14.511 / 14.511 | 1.895 | 0.136 |

Standstill chatter (fraction of rest ticks riding the slew limit): median 0.849.
Replay fidelity (worst window per point): median 0.013.
