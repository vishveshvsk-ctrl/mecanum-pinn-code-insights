# ASMC and PID-CT optima: previous results vs corrected code

## PID-CT, clean feedback

| value | previous (5/5) | corrected (5/5) | corrected vs previous | beyond seed spread |
|---|---|---|---|---|
| score | 0.1432 (0.1432 to 0.1434) | 0.1455 (0.1455 to 0.146) | +1.8% | yes |
| lam_inner_x | 0.09815 (0.07148 to 0.1241) | 0.0652 (0.05771 to 0.1024) | -24.9% | no |
| lam_inner_y | 0.114 (0.1137 to 0.114) | 0.1128 (0.1128 to 0.114) | -0.3% | no |
| lam_inner_psi | 0.03705 (0.03705 to 0.04905) | 0.0391 (0.0391 to 0.05752) | +5.4% | no |

Cells: best seed's value (range over seeds). Change is between seed means.

## ASMC, clean feedback

| value | previous (5/5) | corrected (5/5) | corrected vs previous | beyond seed spread |
|---|---|---|---|---|
| score | 0.1523 (0.1523 to 0.1531) | 0.1555 (0.1555 to 0.1562) | +2.1% | yes |
| lam_x_max | 5.685 (2.334 to 5.685) | 5.277 (2.459 to 5.277) | -5.7% | no |
| lam_y_max | 0.9188 (0.9188 to 1.21) | 1.277 (1.277 to 1.679) | +35.8% | yes |
| lam_psi_max | 12.5 (8.139 to 12.67) | 12.54 (9.262 to 12.54) | -2.6% | no |
| rho_auth | 1.711 (1.711 to 22.33) | 2.11 (2.11 to 17.2) | -23.4% | no |

Cells: best seed's value (range over seeds). Change is between seed means.

## PID-CT, noisy feedback

Warm-started from the same seed's clean optimum (BOBYQA only), as in v2.

| value | previous (4/4) | corrected (4/4) | corrected vs previous | beyond seed spread |
|---|---|---|---|---|
| score | 0.4708 (0.4708 to 0.5548) | 0.4743 (0.4743 to 0.5589) | +0.7% | no |
| lam_inner_x | 0.169 (0.1453 to 0.169) | 0.1752 (0.1183 to 0.1752) | -3.2% | no |
| lam_inner_y | 0.114 (0.1135 to 0.114) | 0.1139 (0.1135 to 0.114) | +0.0% | no |
| lam_inner_psi | 0.05036 (0.04912 to 0.05139) | 0.06369 (0.0431 to 0.06369) | +4.4% | no |

Cells: best seed's value (range over seeds). Change is between seed means.

## ASMC, noisy feedback

Warm-started from the same seed's clean optimum (BOBYQA only), as in v2.

| value | previous (4/4) | corrected (4/4) | corrected vs previous | beyond seed spread |
|---|---|---|---|---|
| score | 0.4927 (0.4927 to 0.5706) | 0.4955 (0.4955 to 0.5739) | +0.5% | no |
| lam_x_max | 1.517 (1.315 to 2.956) | 1.197 (1.197 to 3.564) | +10.6% | no |
| lam_y_max | 2.304 (0.8057 to 2.79) | 1.715 (1.325 to 3.626) | +8.2% | no |
| lam_psi_max | 4.345 (2.924 to 10.37) | 3.339 (3.339 to 9.204) | +17.8% | no |
| rho_auth | 10.91 (1.559 to 10.91) | 17.76 (4.048 to 17.76) | +48.4% | no |

Cells: best seed's value (range over seeds). Change is between seed means.
