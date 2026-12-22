# M-series summary

Runs: 205 (205 ok, 0 failed). Windows: 2380.

## Bin counts (decision windows)

| family          |   poor_track |   tracks |
|:----------------|-------------:|---------:|
| circle          |            0 |       90 |
| coupled_vomega  |           30 |      290 |
| crab_ellipse    |            0 |      240 |
| octagon         |            0 |     1240 |
| spin_creep      |           97 |       83 |
| tangent_ellipse |            0 |      230 |

## gamma_hat median / p90 per family x COM (decision windows, motion class)

|                           |   median |     p90 |
|:--------------------------|---------:|--------:|
| ('circle', 'c0')          |  0.45775 | 1.5449  |
| ('circle', 'w1')          |  0.49495 | 2.05021 |
| ('circle', 'w2')          |  0.45425 | 1.40354 |
| ('circle', 'w3')          |  0.4711  | 1.15791 |
| ('circle', 'w4')          |  0.50205 | 1.82596 |
| ('coupled_vomega', 'c0')  |  0.83415 | 1.16111 |
| ('coupled_vomega', 'w1')  |  0.8093  | 1.04533 |
| ('coupled_vomega', 'w2')  |  0.8152  | 1.27087 |
| ('coupled_vomega', 'w3')  |  0.8309  | 1.09958 |
| ('coupled_vomega', 'w4')  |  0.8064  | 1.05631 |
| ('crab_ellipse', 'c0')    |  0.43355 | 1.1852  |
| ('crab_ellipse', 'w1')    |  0.48195 | 1.43816 |
| ('crab_ellipse', 'w2')    |  0.43905 | 1.13179 |
| ('crab_ellipse', 'w3')    |  0.4506  | 0.98321 |
| ('crab_ellipse', 'w4')    |  0.41635 | 1.24285 |
| ('octagon', 'c0')         |  1.0565  | 4.25702 |
| ('octagon', 'w1')         |  0.9406  | 3.5166  |
| ('octagon', 'w2')         |  0.9821  | 3.66242 |
| ('octagon', 'w3')         |  0.9509  | 3.84436 |
| ('octagon', 'w4')         |  0.9784  | 4.381   |
| ('spin_creep', 'c0')      |  0.49075 | 1.22395 |
| ('spin_creep', 'w1')      |  0.57395 | 1.2114  |
| ('spin_creep', 'w2')      |  0.5508  | 1.21345 |
| ('spin_creep', 'w3')      |  0.5543  | 1.2159  |
| ('spin_creep', 'w4')      |  0.56415 | 1.22635 |
| ('tangent_ellipse', 'c0') |  0.5224  | 1.05925 |
| ('tangent_ellipse', 'w1') |  0.6042  | 1.2334  |
| ('tangent_ellipse', 'w2') |  0.50695 | 1.10865 |
| ('tangent_ellipse', 'w3') |  0.57345 | 1.24415 |
| ('tangent_ellipse', 'w4') |  0.49065 | 1.1016  |

## Rest-class windows (0 decision windows; error normalised by v_str)

none

## gamma_hat / gamma_lin (motion decision windows, fid < 0.01)

|                           |   rho_median |   rho_p90 |
|:--------------------------|-------------:|----------:|
| ('circle', 'c0')          |     0.541643 |  1.54503  |
| ('circle', 'w1')          |     0.555947 |  2.05038  |
| ('circle', 'w2')          |     0.523249 |  1.57703  |
| ('circle', 'w3')          |     0.550414 |  1.43332  |
| ('circle', 'w4')          |     0.627369 |  1.88592  |
| ('coupled_vomega', 'c0')  |     0.449391 |  0.764422 |
| ('coupled_vomega', 'w1')  |     0.458125 |  0.793884 |
| ('coupled_vomega', 'w2')  |     0.431781 |  0.891334 |
| ('coupled_vomega', 'w3')  |     0.470839 |  0.86295  |
| ('coupled_vomega', 'w4')  |     0.43316  |  0.762041 |
| ('crab_ellipse', 'c0')    |     0.384988 |  1.5385   |
| ('crab_ellipse', 'w1')    |     0.399581 |  1.49386  |
| ('crab_ellipse', 'w2')    |     0.439698 |  1.45498  |
| ('crab_ellipse', 'w3')    |     0.406424 |  1.63623  |
| ('crab_ellipse', 'w4')    |     0.392111 |  1.45898  |
| ('octagon', 'c0')         |     0.715783 |  4.27332  |
| ('octagon', 'w1')         |     0.686403 |  3.50314  |
| ('octagon', 'w2')         |     0.685351 |  3.45517  |
| ('octagon', 'w3')         |     0.625366 |  3.426    |
| ('octagon', 'w4')         |     0.709152 |  3.71172  |
| ('spin_creep', 'c0')      |     0.378639 |  0.770481 |
| ('spin_creep', 'w1')      |     0.379629 |  0.74973  |
| ('spin_creep', 'w2')      |     0.391352 |  0.784299 |
| ('spin_creep', 'w3')      |     0.394949 |  0.733122 |
| ('spin_creep', 'w4')      |     0.384049 |  0.745037 |
| ('tangent_ellipse', 'c0') |     0.646247 |  1.25215  |
| ('tangent_ellipse', 'w1') |     0.752407 |  1.46171  |
| ('tangent_ellipse', 'w2') |     0.656415 |  1.3974   |
| ('tangent_ellipse', 'w3') |     0.664654 |  1.33166  |
| ('tangent_ellipse', 'w4') |     0.59525  |  1.36186  |

### 2x2 counts per family: rows gamma_hat </>= 1, cols gamma_lin </>= 1

| family          |   ghat<1,glin<1 |   ghat<1,glin>=1 |   ghat>=1,glin<1 |   ghat>=1,glin>=1 |
|:----------------|----------------:|-----------------:|-----------------:|------------------:|
| circle          |              46 |               27 |               17 |                 0 |
| coupled_vomega  |              76 |              190 |                4 |                50 |
| crab_ellipse    |             111 |               98 |               30 |                 1 |
| octagon         |             175 |              469 |              227 |               368 |
| spin_creep      |              28 |              104 |                0 |                48 |
| tangent_ellipse |             118 |               78 |               33 |                 1 |

Windows linearly stable but incrementally unstable (gamma_lin < 1, gamma_hat >= 1): **311** of 2299

## Timing

- wall_sim_s: total 0.51 h, mean 8.9 s, max 53.5 s
- wall_gamma_s: total 15.60 h, mean 274.0 s, max 1864.4 s
