# Action items, after the running simulations finish

Recorded 2026-12-08.

## H-infinity controller (replaces PID-FB in the comparison)
- [ ] User to add, from the other machine: `hybrid_ctrl_v2/hinf_design/`,
      `hybrid_ctrl_v2/hinf_controller_v3.jl`, `hybrid_ctrl_v2/runs_hinf_vel_camp/`
- [x] H-infinity written from the paper and supplement (`hinf/`); not the published code
- [x] W_U refit on noisy-oracle data of the noisy-tuned PI-FF (seed 4), noise seeds 201-204 (`hinf/weights_nt.json`)
- [ ] Tune on noisy oracle state, dxNES then BOBYQA, optimiser seeds 1-4 (noise 201-204), then evaluate the best
      seed on the frozen ESKF, noise seeds 101-105, train and test (running; `runs_hinf_nt/`)
- [ ] For the paper, say what differs from the published H-infinity design:
  - published Table S10 |S| at 0.1 Hz is 3.6-8x what the stated gamma and W_S allow (integral action lost
    in the published controller); my controller keeps it, so Tables S9/S10 need regenerating
  - W_Delta not refit: published Table S9 values used (the refit could not be reproduced; spectrum settings unstated)
  - controller poles above 800 rad/s replaced by DC gain before the 2 ms Tustin step (my addition)
  - discretisation check tolerance on peak |S| at Nyquist 10% (5% rejected stable high-bandwidth designs)
  - integrator clamped to the PI-FF wrench budget
- [ ] Extra variant kept: H-infinity tuned through the ESKF (`runs_hinf/`, own xNES, 71 candidates; paper says 73)

## Paper and supplement
- [ ] Supplement S1: H-infinity code, `paper_ipromm/` and the damping-sweep script are not on GitHub
- [ ] Supplement eq. S19: roller-drag terms should be `+110.0 V_y` and `+2.20 psi_dot`
- [ ] Update all reported results from the corrected reruns (eq. 8 already has the correct spin sign)
- [ ] Pose-fix noise: paper text says 2 cm / 0.6 deg, supplement says 10 mm / 0.5 deg

## Rest of the campaign (not waiting on the user)
- [x] Freeze the corrected ESKF (seed 4); evaluate ASMC and PID-CT on noise seeds 101-105,
      closed loop through the ESKF, and the held-out set. No PID-FB. Results: `RESULTS_eval.md`

## H-infinity design choices (recorded 2026-12-11)
Both weights now come from corrected data only; nothing from the published Tables S9/S10 is used in the final design.
- W_U: 90th-percentile amplitude spectrum of the velocity error (noisy-oracle state), second-order fit, gain raised above data (`hinf/fit_weights.py`).
- W_Delta: published form k (s+z)^2/(s+p)^2 fitted to the 95th-percentile of |tau_d|/|tau| per window, maximum within 80 log bands,
  bands up to 100 Hz only, `hinf/fit_wd.py`, output `hinf/weights_c.json`. The fit is in log magnitude with an asymmetric
  loss: a model below the data counts 1000x a model above it (so the weight bounds 94-96 % of the bands). DESIGN CHOICE: the
  factor 1000 is not derived from data; sensitivity (x high-frequency gain): 5x 7.1, 20x 9.9, 100x 12.8, 1000x 15.0; low-frequency
  gain barely changes. Alternative not used: hard constraint (smallest weight above every band).
  Refit: DC 0.74 / 0.90 / 1.61, high-frequency 15.0 / 16.6 / 20.5 (x / y / yaw); published 0.77 / 0.71 / 6.29 and 9.96 / 11.5 / 2.33.
- Data: noisy-tuned PI-FF (seed 4) on noisy-oracle state, noise seeds 201-204, 14 train14_v3 trajectories (56 runs).
- Tuning: noisy-oracle state, dxNES then BOBYQA, optimiser seeds 1-4 (noise 200+seed), `runs_hinf_c/`; evaluation on the frozen ESKF, seeds 101-105.
- Superseded by this redo (kept for comparison): `runs_hinf_nt/` (published W_Delta), `runs_hinf/` (ESKF-tuned).
