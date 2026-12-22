# M-series summary (v2: classes rest|spin|motion, per-class protocols)

Runs: 3 (3 ok, 0 failed). Windows: 83.

## Bin counts (decision windows)

| family         |   poor_track |   tracks |
|:---------------|-------------:|---------:|
| coupled_vomega |            2 |        4 |
| octagon        |            0 |       58 |
| spin_creep     |           10 |        9 |

## gamma_hat median / p90 per family x COM (decision windows, motion class)

|                          |   median |      p90 |
|:-------------------------|---------:|---------:|
| ('coupled_vomega', 'c0') | 0.620879 | 0.997368 |
| ('octagon', 'c0')        | 1.07693  | 7.33097  |

## Spin-class windows (18 decision windows; motion protocol, reported apart)

|                      |   n |   gamma_median |   gamma_p90 |   glin_median |
|:---------------------|----:|---------------:|------------:|--------------:|
| ('spin_creep', 'c0') |  18 |       0.472545 |     1.22243 |       2.00759 |

## Rest-class windows (5 decision windows; rest protocol)

|                          |   n |   gamma_median |   ev_rest_max |   fid_abs_max |   nrej_total |
|:-------------------------|----:|---------------:|--------------:|--------------:|-------------:|
| ('coupled_vomega', 'c0') |   2 |       7.0126   |    0.560015   |   0.000708208 |            2 |
| ('octagon', 'c0')        |   2 |       0.828135 |    0.0117272  |   9.32906e-07 |           12 |
| ('spin_creep', 'c0')     |   1 |       0.875556 |    0.00509496 |   7.73637e-06 |            6 |

## Mixed windows (widened dwells overlapping ramps; kept apart): 0


## gamma_hat / gamma_lin (motion decision windows, fid < 0.01)

|                          |   rho_median |   rho_p90 |
|:-------------------------|-------------:|----------:|
| ('coupled_vomega', 'c0') |     0.481982 |  0.682396 |
| ('octagon', 'c0')        |     1.15084  | 10.0945   |

### 2x2 counts per family: rows gamma_hat </>= 1, cols gamma_lin </>= 1

| family         |   ghat<1,glin<1 |   ghat<1,glin>=1 |   ghat>=1,glin>=1 |   ghat>=1,glin<1 |
|:---------------|----------------:|-----------------:|------------------:|-----------------:|
| coupled_vomega |               1 |                2 |                 1 |                0 |
| octagon        |              16 |               11 |                 5 |               23 |

Windows linearly stable but incrementally unstable (gamma_lin < 1, gamma_hat >= 1): **23** of 59

## Timing

- wall_sim_s: total 0.01 h, mean 15.5 s, max 34.5 s
- wall_gamma_s: total 0.15 h, mean 184.5 s, max 405.1 s
