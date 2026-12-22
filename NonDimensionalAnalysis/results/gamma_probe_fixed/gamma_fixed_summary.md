# Tier F gamma — fixed baseline-rate replay vs archived report

Fix: windows are 2 s of recorded data at the true 1 kHz log rate and the recorded
feedforward is replayed in recorded time (the archived run assumed 500 Hz: 1 s of data
per window, feedforward stretched 2x). Probes, units, screens and controller unchanged.

| quantity | archived (gamma_report.md) | fixed |
|---|---|---|
| windows | 794 | 387 |
| excluded (saturation) | 109 (13.7%) | 71 (18.3%) |
| median gamma_hat (in E) | 0.685 | 0.700 |
| p90 | 1.97 | 1.827 |
| max | 6.86 | 7.485 |
| in-E windows with gamma_hat > 1 | 30.5% | 30.7% |
| windows with replay fidelity >= 5% | 299 | 0 |
| median replay fidelity | n/a | 0.0034 |

## Per trajectory (in-E windows)

| trajectory | windows | in E | median | max | > 1 | median fidelity | fidelity >= 5% |
|---|---|---|---|---|---|---|---|
| coupled_vomega_anchor | 10 | 5 | 0.648 | 0.708 | 0 | 0.0014 | 0 |
| coupled_vomega_easy | 10 | 10 | 0.548 | 1.369 | 2 | 0.0008 | 0 |
| coupled_vomega_stress | 10 | 5 | 0.648 | 0.708 | 0 | 0.0014 | 0 |
| docking_a | 4 | 4 | 1.497 | 3.046 | 2 | 0.0025 | 0 |
| docking_step | 4 | 3 | 1.919 | 2.740 | 2 | 0.0065 | 0 |
| ellipse_easy_crab | 14 | 14 | 0.657 | 1.084 | 1 | 0.0016 | 0 |
| ellipse_easy_tangent | 16 | 16 | 0.538 | 0.851 | 0 | 0.0016 | 0 |
| ellipse_stress_crab | 16 | 16 | 0.524 | 0.981 | 0 | 0.0013 | 0 |
| ellipse_stress_tangent | 9 | 5 | 0.404 | 1.594 | 2 | 0.0034 | 0 |
| long_circle_profile | 19 | 19 | 0.479 | 0.481 | 0 | 0.0001 | 0 |
| long_circle_profile_stress | 4 | 4 | 0.724 | 0.904 | 0 | 0.0008 | 0 |
| multisine50_combo | 29 | 29 | 1.029 | 2.336 | 15 | 0.0115 | 0 |
| multisine75_broadband | 29 | 29 | 0.733 | 3.276 | 10 | 0.0088 | 0 |
| multisine75_combo_gentle | 29 | 29 | 0.873 | 3.757 | 12 | 0.0067 | 0 |
| octagon_easy | 19 | 17 | 0.841 | 3.064 | 7 | 0.0037 | 0 |
| octagon_mid | 19 | 11 | 1.084 | 2.156 | 7 | 0.0054 | 0 |
| octagon_stress | 19 | 7 | 0.403 | 2.103 | 1 | 0.0041 | 0 |
| octagon_stress_hdg30 | 19 | 5 | 0.478 | 1.616 | 2 | 0.0046 | 0 |
| octagon_stress_lat08 | 19 | 11 | 0.611 | 4.214 | 5 | 0.0040 | 0 |
| octagon_stress_lat08_hdg30 | 19 | 11 | 0.450 | 1.830 | 3 | 0.0041 | 0 |
| spin_creep_easy | 9 | 9 | 1.212 | 2.587 | 5 | 0.0029 | 0 |
| spin_creep_stress_yaw | 12 | 12 | 1.058 | 7.485 | 7 | 0.0017 | 0 |
| spiral_orbit_easy | 42 | 42 | 0.674 | 5.123 | 12 | 0.0005 | 0 |
| spiral_orbit_stress | 7 | 3 | 1.023 | 1.142 | 2 | 0.0008 | 0 |
