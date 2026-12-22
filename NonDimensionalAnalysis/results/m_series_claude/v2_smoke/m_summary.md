# M-series summary

3 run rows, 115 window rows from 3 shard files; 115 decision windows.

Failed runs: 0

## Bin counts (decision windows)

| family | com | tracks |
|---|---|---|
| octagon | c0 | 66 |
| spin_creep | c0 | 49 |

## gamma_hat median / p90 per family x COM (motion windows)

| family | com | n | median | p90 |
|---|---|---|---|---|
| octagon | c0 | 56 | 1.1534 | 4.2725 |
| spin_creep | c0 | 6 | 0.5633 | 0.8586 |

## rho and 2x2 cells, spin windows (motion protocol)

| family | phase | win_class | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|---|
| spin_creep | down | spin | 12 | 0.214 | 0.548 | 1 | 0 | 11 | 0 |
| spin_creep | hold | spin | 12 | 0.542 | 0.691 | 3 | 0 | 3 | 6 |
| spin_creep | up | spin | 12 | 0.166 | 0.318 | 1 | 0 | 11 | 0 |

## rho and 2x2 cells, rest windows (rest protocol)

| family | phase | win_class | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|---|
| octagon | dwell | rest | 8 | 0.907 | 1.890 | 3 | 1 | 1 | 3 |
| octagon | rest_lead_cold | rest | 1 | 0.939 | 0.939 | 1 | 0 | 0 | 0 |
| octagon | rest_trail | rest | 1 | 0.791 | 0.791 | 0 | 0 | 1 | 0 |
| spin_creep | dwell | rest | 6 | 0.741 | 1.387 | 0 | 0 | 1 | 5 |
| spin_creep | rest_trail | rest | 1 | 0.606 | 0.606 | 0 | 0 | 1 | 0 |

rho = gamma_hat / gamma_lin; gamma_lin is taken at the window-start state only, so use medians. gamma_hat is a maximum over a finite probe set (a lower bound on the supremum).

Motion windows: 62; with fid < 0.01: 45; quasi-steady among motion: 24.

## rho and 2x2 cells, motion windows with fid < 0.01

| family | com_label | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|
| octagon | c0 | 39 | 0.668 | 4.070 | 4 | 4 | 18 | 13 |
| spin_creep | c0 | 6 | 0.473 | 0.950 | 3 | 0 | 3 | 0 |

## rho and 2x2 cells, all motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| octagon | 56 | 0.730 | 3.470 | 5 | 10 | 21 | 20 |
| spin_creep | 6 | 0.473 | 0.950 | 3 | 0 | 3 | 0 |

## rho and 2x2 cells, quasi-steady motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| octagon | 24 | 0.658 | 1.771 | 4 | 0 | 10 | 10 |

## rho and 2x2 cells, transient motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| octagon | 32 | 1.552 | 5.062 | 1 | 10 | 11 | 10 |
| spin_creep | 6 | 0.473 | 0.950 | 3 | 0 | 3 | 0 |

## Window length W_s (decision windows)

| family | n | min | median | max |
|---|---|---|---|---|
| octagon | 66 | 1.500 | 1.875 | 2.000 |
| spin_creep | 49 | 1.000 | 1.000 | 2.000 |

## Timing

- per simulation (s): median 14.0, max 32.9
- per window incl. metrics and gamma-hat (s): median 21.6, mean 21.3, max 39.0
- single-core totals: simulations 0.02 h, windows 0.68 h
