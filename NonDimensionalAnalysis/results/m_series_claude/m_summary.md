# M-series summary

205 run rows, 2450 window rows from 25 shard files; 2370 decision windows.

Failed runs: 0

## Bin counts (decision windows)

| family | com | governed | tracks |
|---|---|---|---|
| coupled_vomega | c0 | 0 | 64 |
| coupled_vomega | w1 | 0 | 64 |
| coupled_vomega | w2 | 0 | 64 |
| coupled_vomega | w3 | 0 | 64 |
| coupled_vomega | w4 | 0 | 64 |
| crab_circle | c0 | 0 | 18 |
| crab_circle | w1 | 0 | 18 |
| crab_circle | w2 | 0 | 18 |
| crab_circle | w3 | 0 | 18 |
| crab_circle | w4 | 0 | 18 |
| crab_ellipse | c0 | 0 | 48 |
| crab_ellipse | w1 | 0 | 48 |
| crab_ellipse | w2 | 0 | 48 |
| crab_ellipse | w3 | 0 | 48 |
| crab_ellipse | w4 | 0 | 48 |
| octagon | c0 | 0 | 248 |
| octagon | w1 | 0 | 248 |
| octagon | w2 | 4 | 244 |
| octagon | w3 | 4 | 244 |
| octagon | w4 | 0 | 248 |
| spin_creep | c0 | 0 | 36 |
| spin_creep | w1 | 0 | 36 |
| spin_creep | w2 | 0 | 36 |
| spin_creep | w3 | 0 | 36 |
| spin_creep | w4 | 0 | 36 |
| tangent_ellipse | c0 | 0 | 60 |
| tangent_ellipse | w1 | 0 | 60 |
| tangent_ellipse | w2 | 0 | 60 |
| tangent_ellipse | w3 | 0 | 60 |
| tangent_ellipse | w4 | 0 | 60 |

## gamma_hat median / p90 per family x COM (decision windows)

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
| spin_creep | c0 | 36 | 0.5054 | 1.2963 |
| spin_creep | w1 | 36 | 0.4686 | 1.2155 |
| spin_creep | w2 | 36 | 0.5323 | 1.2810 |
| spin_creep | w3 | 36 | 0.4826 | 1.2379 |
| spin_creep | w4 | 36 | 0.4547 | 1.2351 |
| tangent_ellipse | c0 | 60 | 0.5885 | 1.2191 |
| tangent_ellipse | w1 | 60 | 0.5729 | 1.3790 |
| tangent_ellipse | w2 | 60 | 0.5813 | 1.0929 |
| tangent_ellipse | w3 | 60 | 0.5851 | 1.1692 |
| tangent_ellipse | w4 | 60 | 0.5652 | 1.2139 |

rho = gamma_hat / gamma_lin; gamma_lin is taken at the window-start state only, so use medians. gamma_hat is a maximum over a finite probe set (a lower bound on the supremum).

Motion windows: 2370; with fid < 0.01: 1415; quasi-steady among motion: 1200.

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
| spin_creep | c0 | 12 | 0.542 | 0.691 | 3 | 0 | 3 | 6 |
| spin_creep | w1 | 12 | 0.535 | 0.629 | 4 | 0 | 2 | 6 |
| spin_creep | w2 | 12 | 0.488 | 0.616 | 3 | 0 | 3 | 6 |
| spin_creep | w3 | 12 | 0.513 | 0.638 | 3 | 0 | 4 | 5 |
| spin_creep | w4 | 12 | 0.516 | 0.613 | 3 | 0 | 3 | 6 |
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
| spin_creep | 180 | 0.348 | 0.585 | 25 | 0 | 126 | 29 |
| tangent_ellipse | 300 | 0.731 | 1.798 | 198 | 50 | 52 | 0 |

## rho and 2x2 cells, quasi-steady motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| coupled_vomega | 160 | 0.352 | 0.420 | 0 | 0 | 160 | 0 |
| crab_circle | 60 | 0.401 | 0.775 | 14 | 0 | 39 | 7 |
| crab_ellipse | 160 | 0.366 | 0.577 | 49 | 0 | 111 | 0 |
| octagon | 520 | 0.568 | 2.192 | 105 | 56 | 207 | 152 |
| spin_creep | 60 | 0.528 | 0.638 | 16 | 0 | 15 | 29 |
| tangent_ellipse | 240 | 0.696 | 2.387 | 163 | 33 | 44 | 0 |

## rho and 2x2 cells, transient motion windows

| family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|
| coupled_vomega | 160 | 0.596 | 0.758 | 80 | 0 | 61 | 19 |
| crab_circle | 30 | 1.413 | 1.999 | 14 | 16 | 0 | 0 |
| crab_ellipse | 80 | 1.134 | 2.186 | 51 | 29 | 0 | 0 |
| octagon | 720 | 0.802 | 4.422 | 70 | 186 | 261 | 203 |
| spin_creep | 120 | 0.197 | 0.510 | 9 | 0 | 111 | 0 |
| tangent_ellipse | 60 | 0.810 | 1.200 | 35 | 17 | 8 | 0 |

## rho and 2x2 cells, rest protocol windows

| win_label | family | n | rho med | rho p90 | lin<1,hat<1 | lin<1,hat>1 | lin>=1,hat<1 | lin>=1,hat>1 |
|---|---|---|---|---|---|---|---|---|
| rest_lead_cold | octagon | 5 | 0.939 | 0.939 | 5 | 0 | 0 | 0 |
| rest_trail | coupled_vomega | 80 | 0.506 | 0.927 | 10 | 1 | 41 | 28 |
| rest_trail | octagon | 30 | 0.791 | 2.531 | 4 | 0 | 12 | 14 |
| rest_trail | spin_creep | 5 | 0.593 | 0.728 | 0 | 0 | 3 | 2 |

## Window length W_s (decision windows)

| family | n | min | median | max |
|---|---|---|---|---|
| coupled_vomega | 320 | 1.500 | 1.750 | 2.000 |
| crab_circle | 90 | 0.728 | 1.229 | 1.500 |
| crab_ellipse | 240 | 0.913 | 1.187 | 1.500 |
| octagon | 1240 | 0.750 | 1.875 | 2.000 |
| spin_creep | 180 | 1.000 | 1.000 | 2.000 |
| tangent_ellipse | 300 | 1.166 | 1.457 | 1.609 |

## Timing

- per simulation (s): median 5.4, max 87.1
- per window incl. metrics and gamma-hat (s): median 28.7, mean 31.9, max 93.4
- single-core totals: simulations 0.62 h, windows 21.68 h
