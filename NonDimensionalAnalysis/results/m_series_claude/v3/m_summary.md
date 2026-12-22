# M-series summary

205 run rows, 2870 window rows from 30 shard files; 2870 decision windows.

Failed runs: 0

## Bin counts (decision windows)

| family | com | governed | poor_track | tracks |
|---|---|---|---|---|
| coupled_vomega | c0 | 0 | 0 | 96 |
| coupled_vomega | w1 | 0 | 0 | 96 |
| coupled_vomega | w2 | 0 | 0 | 96 |
| coupled_vomega | w3 | 0 | 0 | 96 |
| coupled_vomega | w4 | 0 | 0 | 96 |
| crab_circle | c0 | 0 | 0 | 18 |
| crab_circle | w1 | 0 | 0 | 18 |
| crab_circle | w2 | 0 | 0 | 18 |
| crab_circle | w3 | 0 | 0 | 18 |
| crab_circle | w4 | 0 | 0 | 18 |
| crab_ellipse | c0 | 0 | 0 | 48 |
| crab_ellipse | w1 | 0 | 0 | 48 |
| crab_ellipse | w2 | 0 | 0 | 48 |
| crab_ellipse | w3 | 0 | 0 | 48 |
| crab_ellipse | w4 | 0 | 0 | 48 |
| octagon | c0 | 0 | 2 | 301 |
| octagon | w1 | 0 | 1 | 302 |
| octagon | w2 | 4 | 1 | 298 |
| octagon | w3 | 4 | 1 | 298 |
| octagon | w4 | 0 | 0 | 303 |
| spin_creep | c0 | 0 | 0 | 49 |
| spin_creep | w1 | 0 | 0 | 49 |
| spin_creep | w2 | 0 | 0 | 49 |
| spin_creep | w3 | 0 | 0 | 49 |
| spin_creep | w4 | 0 | 0 | 49 |
| tangent_ellipse | c0 | 0 | 0 | 60 |
| tangent_ellipse | w1 | 0 | 0 | 60 |
| tangent_ellipse | w2 | 0 | 0 | 60 |
| tangent_ellipse | w3 | 0 | 0 | 60 |
| tangent_ellipse | w4 | 0 | 0 | 60 |

## gamma_hat median / p90 per family x COM (motion windows)

| family | com | n | median | p90 |
|---|---|---|---|---|
| coupled_vomega | c0 | 64 | 0.6857 | 0.7823 |
| coupled_vomega | w1 | 64 | 0.7213 | 0.9150 |
| coupled_vomega | w2 | 64 | 0.6979 | 0.8274 |
| coupled_vomega | w3 | 64 | 0.7003 | 0.9516 |
| coupled_vomega | w4 | 64 | 0.7185 | 0.8927 |
| crab_circle | c0 | 18 | 0.5597 | 1.5630 |
| crab_circle | w1 | 18 | 0.5876 | 2.1163 |
| crab_circle | w2 | 18 | 0.5187 | 1.5382 |
| crab_circle | w3 | 18 | 0.5182 | 1.2089 |
| crab_circle | w4 | 18 | 0.6012 | 1.8314 |
| crab_ellipse | c0 | 48 | 0.5056 | 1.3805 |
| crab_ellipse | w1 | 48 | 0.5098 | 1.4464 |
| crab_ellipse | w2 | 48 | 0.4970 | 1.2384 |
| crab_ellipse | w3 | 48 | 0.4880 | 0.9086 |
| crab_ellipse | w4 | 48 | 0.5231 | 1.2723 |
| octagon | c0 | 248 | 1.0843 | 4.1823 |
| octagon | w1 | 248 | 1.0113 | 3.5231 |
| octagon | w2 | 248 | 0.9849 | 3.6774 |
| octagon | w3 | 248 | 0.9801 | 3.4160 |
| octagon | w4 | 248 | 0.9814 | 4.3132 |
| spin_creep | c0 | 6 | 0.5586 | 0.8277 |
| spin_creep | w1 | 6 | 0.6661 | 0.7946 |
| spin_creep | w2 | 6 | 0.7853 | 0.9180 |
| spin_creep | w3 | 6 | 0.5689 | 0.9067 |
| spin_creep | w4 | 6 | 0.5210 | 0.5583 |
| tangent_ellipse | c0 | 58 | 0.5621 | 1.1040 |
| tangent_ellipse | w1 | 58 | 0.6128 | 1.5065 |
| tangent_ellipse | w2 | 58 | 0.5669 | 1.2028 |
| tangent_ellipse | w3 | 58 | 0.5454 | 1.1780 |
| tangent_ellipse | w4 | 58 | 0.5691 | 1.1695 |

## rho and 2x2 cells, spin windows (motion protocol)

| family | phase | win_class | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|---|
| spin_creep | down | spin | 60 | 0.204 | 0.512 | 4 | 0 | 55 | 1 |
| spin_creep | hold | spin | 60 | 0.528 | 0.637 | 16 | 0 | 15 | 29 |
| spin_creep | up | spin | 60 | 0.191 | 0.374 | 5 | 0 | 55 | 0 |
| tangent_ellipse | warmup | spin | 10 | 1.270 | 1.660 | 0 | 10 | 0 | 0 |

## rho and 2x2 cells, rest windows (rest protocol)

| family | phase | win_class | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|---|
| coupled_vomega | rest | rest | 80 | 1.419 | 3.427 | 1 | 6 | 5 | 68 |
| coupled_vomega | rest_trail | rest | 80 | 0.503 | 0.910 | 11 | 0 | 39 | 30 |
| octagon | dwell | rest | 160 | 0.940 | 3.156 | 46 | 16 | 23 | 75 |
| octagon | rest_lead_cold | rest | 5 | 0.939 | 0.939 | 5 | 0 | 0 | 0 |
| octagon | rest_trail | rest | 30 | 0.762 | 2.252 | 4 | 0 | 11 | 15 |
| spin_creep | dwell | rest | 30 | 0.893 | 1.527 | 1 | 0 | 9 | 20 |
| spin_creep | rest_trail | rest | 5 | 0.599 | 0.703 | 0 | 0 | 3 | 2 |

## rho and 2x2 cells, mixed windows (widened dwells, kept apart)

| family | phase | win_class | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|---|
| octagon | dwell | rest | 80 | 1.053 | 4.113 | 12 | 22 | 13 | 33 |

rho = gamma_hat / gamma_lin; gamma_lin is taken at the window-start state only, so use medians. gamma_hat is a maximum over a finite probe set (a lower bound on the supremum).

Motion windows: 2210; with fid < 0.01: 2208; quasi-steady among motion: 1140.

## rho and 2x2 cells, motion windows with fid < 0.01

| family | com_label | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|
| coupled_vomega | c0 | 64 | 0.380 | 0.697 | 16 | 0 | 46 | 2 |
| coupled_vomega | w1 | 64 | 0.392 | 0.697 | 16 | 0 | 45 | 3 |
| coupled_vomega | w2 | 64 | 0.384 | 0.694 | 16 | 0 | 45 | 3 |
| coupled_vomega | w3 | 64 | 0.400 | 0.694 | 16 | 0 | 45 | 3 |
| coupled_vomega | w4 | 64 | 0.418 | 0.725 | 16 | 0 | 44 | 4 |
| crab_circle | c0 | 18 | 0.576 | 2.005 | 5 | 4 | 9 | 0 |
| crab_circle | w1 | 18 | 0.622 | 2.116 | 6 | 3 | 8 | 1 |
| crab_circle | w2 | 18 | 0.571 | 1.538 | 6 | 3 | 9 | 0 |
| crab_circle | w3 | 18 | 0.544 | 1.209 | 4 | 3 | 10 | 1 |
| crab_circle | w4 | 18 | 0.603 | 1.832 | 7 | 3 | 7 | 1 |
| crab_ellipse | c0 | 48 | 0.460 | 2.072 | 17 | 9 | 22 | 0 |
| crab_ellipse | w1 | 48 | 0.499 | 1.610 | 21 | 6 | 21 | 0 |
| crab_ellipse | w2 | 48 | 0.462 | 1.531 | 19 | 6 | 23 | 0 |
| crab_ellipse | w3 | 48 | 0.458 | 1.440 | 20 | 4 | 24 | 0 |
| crab_ellipse | w4 | 48 | 0.469 | 1.315 | 21 | 6 | 21 | 0 |
| octagon | c0 | 247 | 0.694 | 4.277 | 35 | 56 | 83 | 73 |
| octagon | w1 | 248 | 0.673 | 4.021 | 33 | 49 | 90 | 76 |
| octagon | w2 | 247 | 0.637 | 3.399 | 38 | 42 | 88 | 79 |
| octagon | w3 | 248 | 0.663 | 3.355 | 38 | 42 | 89 | 79 |
| octagon | w4 | 248 | 0.686 | 3.591 | 31 | 51 | 96 | 70 |
| spin_creep | c0 | 6 | 0.467 | 0.942 | 3 | 0 | 3 | 0 |
| spin_creep | w1 | 6 | 0.454 | 0.596 | 0 | 0 | 6 | 0 |
| spin_creep | w2 | 6 | 0.554 | 0.974 | 1 | 0 | 5 | 0 |
| spin_creep | w3 | 6 | 0.370 | 0.735 | 1 | 0 | 5 | 0 |
| spin_creep | w4 | 6 | 0.364 | 0.788 | 1 | 0 | 5 | 0 |
| tangent_ellipse | c0 | 58 | 0.753 | 1.882 | 41 | 7 | 10 | 0 |
| tangent_ellipse | w1 | 58 | 0.690 | 2.452 | 40 | 8 | 10 | 0 |
| tangent_ellipse | w2 | 58 | 0.717 | 1.979 | 41 | 7 | 10 | 0 |
| tangent_ellipse | w3 | 58 | 0.662 | 1.876 | 39 | 8 | 11 | 0 |
| tangent_ellipse | w4 | 58 | 0.667 | 1.703 | 40 | 7 | 11 | 0 |

## rho and 2x2 cells, all motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| coupled_vomega | 320 | 0.390 | 0.698 | 80 | 0 | 225 | 15 |
| crab_circle | 90 | 0.571 | 1.665 | 28 | 16 | 43 | 3 |
| crab_ellipse | 240 | 0.467 | 1.446 | 98 | 31 | 111 | 0 |
| octagon | 1240 | 0.677 | 3.573 | 175 | 242 | 446 | 377 |
| spin_creep | 30 | 0.428 | 0.788 | 6 | 0 | 24 | 0 |
| tangent_ellipse | 290 | 0.709 | 1.876 | 201 | 37 | 52 | 0 |

## rho and 2x2 cells, quasi-steady motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| coupled_vomega | 160 | 0.353 | 0.420 | 0 | 0 | 160 | 0 |
| crab_circle | 60 | 0.400 | 0.683 | 14 | 0 | 43 | 3 |
| crab_ellipse | 160 | 0.368 | 0.594 | 49 | 0 | 111 | 0 |
| octagon | 520 | 0.559 | 2.364 | 105 | 56 | 203 | 156 |
| tangent_ellipse | 240 | 0.683 | 1.992 | 166 | 30 | 44 | 0 |

## rho and 2x2 cells, transient motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| coupled_vomega | 160 | 0.578 | 0.739 | 80 | 0 | 65 | 15 |
| crab_circle | 30 | 1.403 | 2.116 | 14 | 16 | 0 | 0 |
| crab_ellipse | 80 | 1.181 | 2.289 | 49 | 31 | 0 | 0 |
| octagon | 720 | 0.838 | 4.384 | 70 | 186 | 243 | 221 |
| spin_creep | 30 | 0.428 | 0.788 | 6 | 0 | 24 | 0 |
| tangent_ellipse | 50 | 0.810 | 1.031 | 35 | 7 | 8 | 0 |

## Window length W_s (decision windows)

| family | n | min | median | max |
|---|---|---|---|---|
| coupled_vomega | 480 | 1.500 | 1.500 | 2.000 |
| crab_circle | 90 | 0.728 | 1.229 | 1.500 |
| crab_ellipse | 240 | 0.913 | 1.187 | 1.500 |
| octagon | 1515 | 0.500 | 1.875 | 2.000 |
| spin_creep | 245 | 1.000 | 1.000 | 2.000 |
| tangent_ellipse | 300 | 1.166 | 1.457 | 1.609 |

## Timing

- per simulation (s): median 5.6, max 77.6
- per window incl. metrics and gamma-hat (s): median 32.1, mean 35.5, max 87.5
- single-core totals: simulations 0.72 h, windows 28.29 h
