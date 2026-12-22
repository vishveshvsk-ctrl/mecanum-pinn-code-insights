# M-series summary

205 run rows, 2870 window rows from 55 shard files; 2870 decision windows.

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
| coupled_vomega | c0 | 64 | 0.7059 | 0.8023 |
| coupled_vomega | w1 | 64 | 0.7269 | 0.8921 |
| coupled_vomega | w2 | 64 | 0.7021 | 0.8735 |
| coupled_vomega | w3 | 64 | 0.7205 | 0.8979 |
| coupled_vomega | w4 | 64 | 0.7131 | 0.9166 |
| crab_circle | c0 | 18 | 0.5559 | 1.5052 |
| crab_circle | w1 | 18 | 0.6083 | 1.9987 |
| crab_circle | w2 | 18 | 0.5387 | 1.5245 |
| crab_circle | w3 | 18 | 0.5264 | 1.2979 |
| crab_circle | w4 | 18 | 0.5897 | 1.7476 |
| crab_ellipse | c0 | 48 | 0.4819 | 1.3096 |
| crab_ellipse | w1 | 48 | 0.4872 | 1.4276 |
| crab_ellipse | w2 | 48 | 0.4832 | 1.2545 |
| crab_ellipse | w3 | 48 | 0.4852 | 0.8648 |
| crab_ellipse | w4 | 48 | 0.5004 | 1.2054 |
| octagon | c0 | 248 | 1.0279 | 4.0198 |
| octagon | w1 | 248 | 0.9846 | 3.7011 |
| octagon | w2 | 248 | 0.9923 | 3.7555 |
| octagon | w3 | 248 | 0.9690 | 3.7930 |
| octagon | w4 | 248 | 0.9503 | 4.2615 |
| spin_creep | c0 | 6 | 0.5633 | 0.8586 |
| spin_creep | w1 | 6 | 0.6705 | 0.7941 |
| spin_creep | w2 | 6 | 0.7988 | 0.9613 |
| spin_creep | w3 | 6 | 0.5690 | 0.8911 |
| spin_creep | w4 | 6 | 0.5163 | 0.5470 |
| tangent_ellipse | c0 | 58 | 0.5801 | 1.0077 |
| tangent_ellipse | w1 | 58 | 0.5644 | 1.3790 |
| tangent_ellipse | w2 | 58 | 0.5728 | 1.0929 |
| tangent_ellipse | w3 | 58 | 0.5792 | 1.1692 |
| tangent_ellipse | w4 | 58 | 0.5607 | 1.2139 |

## rho and 2x2 cells, spin windows (motion protocol)

| family | phase | win_class | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|---|
| spin_creep | down | spin | 60 | 0.197 | 0.548 | 4 | 0 | 56 | 0 |
| spin_creep | hold | spin | 60 | 0.528 | 0.638 | 16 | 0 | 15 | 29 |
| spin_creep | up | spin | 60 | 0.191 | 0.365 | 5 | 0 | 55 | 0 |
| tangent_ellipse | warmup | spin | 10 | 1.230 | 1.559 | 0 | 10 | 0 | 0 |

## rho and 2x2 cells, rest windows (rest protocol)

| family | phase | win_class | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|---|
| coupled_vomega | rest | rest | 80 | 1.541 | 3.413 | 2 | 5 | 8 | 65 |
| coupled_vomega | rest_trail | rest | 80 | 0.506 | 0.927 | 10 | 1 | 42 | 27 |
| octagon | dwell | rest | 160 | 0.914 | 3.403 | 46 | 16 | 23 | 75 |
| octagon | rest_lead_cold | rest | 5 | 0.939 | 0.939 | 5 | 0 | 0 | 0 |
| octagon | rest_trail | rest | 30 | 0.791 | 2.533 | 4 | 0 | 12 | 14 |
| spin_creep | dwell | rest | 30 | 0.894 | 1.408 | 0 | 1 | 9 | 20 |
| spin_creep | rest_trail | rest | 5 | 0.593 | 0.729 | 0 | 0 | 3 | 2 |

## rho and 2x2 cells, mixed windows (widened dwells, kept apart)

| family | phase | win_class | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|---|
| octagon | dwell | rest | 80 | 1.028 | 3.656 | 13 | 21 | 9 | 37 |

rho = gamma_hat / gamma_lin; gamma_lin is taken at the window-start state only, so use medians. gamma_hat is a maximum over a finite probe set (a lower bound on the supremum).

Motion windows: 2210; with fid < 0.01: 1385; quasi-steady among motion: 1140.

## rho and 2x2 cells, motion windows with fid < 0.01

| family | com_label | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|
| coupled_vomega | c0 | 38 | 0.361 | 0.460 | 0 | 0 | 36 | 2 |
| coupled_vomega | w1 | 39 | 0.344 | 0.595 | 2 | 0 | 35 | 2 |
| coupled_vomega | w2 | 43 | 0.367 | 0.469 | 2 | 0 | 39 | 2 |
| coupled_vomega | w3 | 36 | 0.367 | 0.436 | 1 | 0 | 34 | 1 |
| coupled_vomega | w4 | 40 | 0.366 | 0.498 | 1 | 0 | 37 | 2 |
| crab_circle | c0 | 5 | 0.635 | 2.801 | 2 | 1 | 2 | 0 |
| crab_circle | w1 | 4 | 0.636 | 1.507 | 3 | 0 | 1 | 0 |
| crab_circle | w2 | 5 | 0.628 | 1.270 | 2 | 0 | 3 | 0 |
| crab_circle | w3 | 5 | 0.671 | 1.077 | 2 | 0 | 3 | 0 |
| crab_circle | w4 | 6 | 0.629 | 1.399 | 3 | 0 | 2 | 1 |
| crab_ellipse | c0 | 20 | 0.373 | 1.569 | 7 | 2 | 11 | 0 |
| crab_ellipse | w1 | 20 | 0.402 | 1.141 | 10 | 0 | 10 | 0 |
| crab_ellipse | w2 | 22 | 0.373 | 1.068 | 10 | 0 | 12 | 0 |
| crab_ellipse | w3 | 22 | 0.353 | 1.184 | 9 | 0 | 13 | 0 |
| crab_ellipse | w4 | 24 | 0.382 | 1.082 | 10 | 0 | 14 | 0 |
| octagon | c0 | 151 | 0.634 | 3.841 | 28 | 25 | 61 | 37 |
| octagon | w1 | 154 | 0.627 | 3.631 | 23 | 21 | 67 | 43 |
| octagon | w2 | 146 | 0.612 | 2.276 | 25 | 18 | 61 | 42 |
| octagon | w3 | 151 | 0.558 | 2.396 | 28 | 14 | 60 | 49 |
| octagon | w4 | 154 | 0.589 | 3.444 | 23 | 22 | 71 | 38 |
| spin_creep | c0 | 6 | 0.473 | 0.950 | 3 | 0 | 3 | 0 |
| spin_creep | w1 | 6 | 0.457 | 0.595 | 0 | 0 | 6 | 0 |
| spin_creep | w2 | 6 | 0.564 | 0.975 | 1 | 0 | 5 | 0 |
| spin_creep | w3 | 6 | 0.369 | 0.748 | 1 | 0 | 5 | 0 |
| spin_creep | w4 | 6 | 0.361 | 0.793 | 1 | 0 | 5 | 0 |
| tangent_ellipse | c0 | 54 | 0.731 | 1.577 | 39 | 5 | 10 | 0 |
| tangent_ellipse | w1 | 54 | 0.707 | 2.387 | 37 | 7 | 10 | 0 |
| tangent_ellipse | w2 | 54 | 0.704 | 1.816 | 38 | 6 | 10 | 0 |
| tangent_ellipse | w3 | 54 | 0.645 | 1.769 | 35 | 8 | 11 | 0 |
| tangent_ellipse | w4 | 54 | 0.650 | 2.013 | 36 | 7 | 11 | 0 |

## rho and 2x2 cells, all motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| coupled_vomega | 320 | 0.397 | 0.720 | 80 | 0 | 221 | 19 |
| crab_circle | 90 | 0.610 | 1.525 | 28 | 16 | 39 | 7 |
| crab_ellipse | 240 | 0.454 | 1.403 | 100 | 29 | 111 | 0 |
| octagon | 1240 | 0.665 | 3.654 | 175 | 242 | 468 | 355 |
| spin_creep | 30 | 0.427 | 0.793 | 6 | 0 | 24 | 0 |
| tangent_ellipse | 290 | 0.708 | 1.806 | 198 | 40 | 52 | 0 |

## rho and 2x2 cells, quasi-steady motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| coupled_vomega | 160 | 0.352 | 0.420 | 0 | 0 | 160 | 0 |
| crab_circle | 60 | 0.401 | 0.775 | 14 | 0 | 39 | 7 |
| crab_ellipse | 160 | 0.366 | 0.577 | 49 | 0 | 111 | 0 |
| octagon | 520 | 0.568 | 2.192 | 105 | 56 | 207 | 152 |
| tangent_ellipse | 240 | 0.696 | 2.387 | 163 | 33 | 44 | 0 |

## rho and 2x2 cells, transient motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| coupled_vomega | 160 | 0.596 | 0.758 | 80 | 0 | 61 | 19 |
| crab_circle | 30 | 1.413 | 1.999 | 14 | 16 | 0 | 0 |
| crab_ellipse | 80 | 1.134 | 2.186 | 51 | 29 | 0 | 0 |
| octagon | 720 | 0.802 | 4.422 | 70 | 186 | 261 | 203 |
| spin_creep | 30 | 0.427 | 0.793 | 6 | 0 | 24 | 0 |
| tangent_ellipse | 50 | 0.739 | 1.043 | 35 | 7 | 8 | 0 |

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

- per simulation (s): median 9.1, max 79.7
- per window incl. metrics and gamma-hat (s): median 36.6, mean 38.4, max 86.8
- single-core totals: simulations 0.87 h, windows 30.61 h
