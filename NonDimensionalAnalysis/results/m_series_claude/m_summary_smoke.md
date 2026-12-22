# M-series summary (smoke)

5 run rows, 63 window rows from 5 shard files; 62 decision windows.

Failed runs: 0

## Bin counts (decision windows)

| family | com | tracks |
|---|---|---|
| coupled_vomega | c0 | 4 |
| crab_circle | c0 | 6 |
| octagon | c0 | 24 |
| spin_creep | c0 | 18 |
| tangent_ellipse | c0 | 10 |

## gamma_hat median / p90 per family x COM (decision windows)

| family | com | n | median | p90 |
|---|---|---|---|---|
| coupled_vomega | c0 | 4 | 0.7209 | 0.7689 |
| crab_circle | c0 | 6 | 0.4964 | 1.5052 |
| octagon | c0 | 24 | 1.3895 | 3.3622 |
| spin_creep | c0 | 18 | 0.5054 | 1.3089 |
| tangent_ellipse | c0 | 10 | 0.5406 | 0.6778 |

## Window length W_s (decision windows)

| family | n | min | median | max |
|---|---|---|---|---|
| coupled_vomega | 4 | 1.500 | 1.750 | 2.000 |
| crab_circle | 6 | 0.888 | 0.888 | 1.500 |
| octagon | 24 | 1.008 | 1.008 | 1.613 |
| spin_creep | 18 | 1.000 | 1.000 | 2.000 |
| tangent_ellipse | 10 | 1.166 | 1.166 | 1.500 |

## Timing

- per simulation (s): median 10.9, max 14.0
- per window incl. metrics and gamma-hat (s): median 14.0, mean 16.7, max 36.8
- single-core totals: simulations 0.01 h, windows 0.29 h
