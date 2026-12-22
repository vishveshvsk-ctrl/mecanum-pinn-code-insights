# Corrected campaign: evaluation results (2026-12-08)

Corrected plant and controllers, ESKF `runs_estimator_corrected/seed4` frozen, noise seeds 101-105.
Previous values are from `hybrid_ctrl_v2/RESULTS_v3.md`. Configs: ASMC clean-tuned seed 5 and
noisy-tuned seed 4; PID-CT clean-tuned seed 3 and noisy-tuned seed 4. Lower score is better.
Run with `run_eval.jl`; logs in `logs/eval/`.

## Closed loop through the ESKF (mean score J)

| config | train previous | train corrected | held-out previous | held-out corrected |
|---|---|---|---|---|
| PID-CT clean-tuned | 0.3413 | 0.3423 | 0.3189 | 0.3197 |
| PID-CT noisy-tuned | 0.3434 | 0.3454 | 0.3213 | 0.3215 |
| ASMC clean-tuned | 0.3642 | 0.3654 | 0.3449 | 0.3471 |
| ASMC noisy-tuned | 0.3632 | 0.3728 | 0.3406 | 0.3512 |

280 training and 160 held-out runs, none failed. The held-out set includes one anchor trajectory
that is also in training (`coupled_vomega_anchor`).

- PID-CT beats ASMC (clean-tuned) in 69/70 training pairs (previous 69/70) and 40/40 held-out.
- Changed: noisy-tuned ASMC no longer beats clean-tuned ASMC under the ESKF. It is better in 30/70
  training pairs (previous 58/70), mean score 0.0074 worse.

## Noisy oracle feedback (no estimator), noisy score

| config | train | held-out |
|---|---|---|
| PID-CT clean-tuned | 0.5106 | 0.5181 |
| PID-CT noisy-tuned | 0.5010 | 0.5062 |
| ASMC clean-tuned | 0.5341 | 0.5369 |
| ASMC noisy-tuned | 0.5204 | 0.5197 |

Noisy tuning helps both controllers on 5/5 noise seeds, on both sets (same verdict as before).

## Estimator error in closed loop, training set

| channel | previous | corrected |
|---|---|---|
| velocity [mm/s] | 2.71 | 2.29 |
| yaw rate [mrad/s] | 2.33 | 2.20 |
| position [mm] | 3.25 | 3.25 |
| heading, steady state [mrad] | 1.26 | 1.26 |

The cause of the velocity improvement has not been investigated.

## H-infinity (own implementation), frozen corrected ESKF, noise seeds 101-105

H-infinity tuned like the PID-CT / ASMC noisy stage: noisy-oracle state, dxNES then BOBYQA, optimiser seeds 1-4
(noise 201-204), W_U refit on noisy-oracle data of the noisy-tuned PI-FF (seed 4). Best tuning seed: 2
(score 0.4522; seeds 1/3/4: 0.5274/0.4812/0.5154, each on its own noise realisation; 71-85 evaluations, plateau stop).
Score, lower is better.

| config | train | held-out |
|---|---|---|
| H-inf noisy-tuned (seed 2) | 0.3471 | 0.3253 |
| PID-CT clean-tuned | 0.3423 | 0.3197 |
| PID-CT noisy-tuned | 0.3454 | 0.3215 |
| ASMC clean-tuned | 0.3654 | 0.3471 |
| ASMC noisy-tuned | 0.3728 | 0.3512 |
| *H-inf tuned through the ESKF (extra, not like-for-like)* | *0.3403* | *0.3180* |

Paired against PID-CT noisy-tuned: H-inf is worse by 0.0017 (train) and 0.0038 (held-out), better in 14/70 and 9/40 pairs.
Data: `runs_eskf_hinfnt_{train,test}/`, tuning `runs_hinf_nt/`, weights `hinf/weights_nt.json`.

### Robustness over the four H-infinity optimiser seeds (frozen ESKF, seeds 101-105)

| H-inf noisy-tuned | train | held-out | tuning score (own noise seed) |
|---|---|---|---|
| seed 1 | 0.3408 | 0.3182 | 0.5274 |
| seed 2 (chosen by tuning score) | 0.3471 | 0.3253 | 0.4522 |
| seed 3 | 0.3447 | 0.3226 | 0.4812 |
| seed 4 | 0.3401 | 0.3184 | 0.5154 |

PID-CT noisy-tuned: 0.3454 / 0.3215; clean-tuned 0.3423 / 0.3197. The seed picked by tuning score is the worst
under the ESKF: the tuning score is measured on a different noise realisation per seed (201-204), so it does not
rank seeds. Seeds 1 and 4 beat PID-CT noisy-tuned (seed 1: 12 of 14 trajectories better on the tuning set, Wilcoxon p = 0.03).
Paired statistics for all seeds: `STATS_paired.md` (`stats_paired.py`).

## H-inf with weights refit from corrected data (runs_hinf_c, 2026-12-11)

W_U and W_Delta refit from noisy-oracle PI-FF data (weights_c.json); tuning on noisy oracle (dxNES + BOBYQA, 4 seeds), evaluation on frozen ESKF, noise seeds 101-105. Full paired statistics in STATS_paired.md.

| H-inf seed | tuning score | gamma x/y/yaw | ESKF train | ESKF test |
|---|---|---|---|---|
| 1 | 0.5422 | 0.888/0.958/1.628 | 0.3434 | 0.3202 |
| 2 | 0.4468 | 0.763/0.937/1.628 | 0.3448 | 0.3220 |
| 3 | 0.4817 | 0.780/0.937/1.646 | 0.3446 | 0.3214 |
| 4 | 0.4874 | 0.763/0.937/1.646 | 0.3452 | 0.3223 |
| 4-seed mean | | | 0.3445 | 0.3215 |

References: PID-CT nt 0.3454/0.3215, PID-CT ct 0.3423/0.3197, ASMC nt 0.3728/0.3512, ASMC ct 0.3654/0.3471.
H-inf (4-seed mean) minus PID-CT nt: -0.0009 [-0.0043, +0.0015] tuning (p 0.63), -0.0000 [-0.0019, +0.0016] test (p 0.64). ASMC is worse than both (Wilcoxon p 1.2e-4 train, 0.0078 test). Yaw has no guarantee (gamma ~1.63 = W_Delta(0)).

## p1 (drivetrain damping) sweep, matched model (2026-12-22)

Supersedes the 2026-12-15 sweep (mismatched controller models; discarded, archived as STATS_p1_mismatch.md). At every level the plant AND every controller model (ASMC/PI-FF d_eff, H-inf design plant) get the same p1 (0.1/0.3/0.5/0.7/1.0x); gains and lambdas stay at tuned values; ESKF frozen (does not use p1); noise seeds 101-105; train14_v3 (14) and test_v3 (8). 'nom' = tuned at 1.0x; 'p1' = retuned at 0.1x with the matched model (clean cold start, noisy warm-started from clean; best seed by 0.1x tuning score: ASMC ct s2, ASMC nt s4, PID-CT ct s3, PID-CT nt s4; H-inf 4 seeds, mean reported). 450 evaluation runs, none failed. Full tables: STATS_p1.md (stats_p1.py).

Mean score, tuning set (14):

| tuning | controller | 0.1x | 0.3x | 0.5x | 0.7x | 1.0x |
|---|---|---|---|---|---|---|
| nom | ASMC ct | 0.3478 | 0.3521 | 0.3562 | 0.3599 | 0.3654 |
| nom | ASMC nt | 0.3543 | 0.3591 | 0.3635 | 0.3676 | 0.3728 |
| nom | PID-CT ct | 0.3370 | 0.3381 | 0.3402 | 0.3434 | 0.3423 |
| nom | PID-CT nt | 0.3472 | 0.3440 | 0.3449 | 0.3460 | 0.3454 |
| nom | H-inf | 0.3425 | 0.3410 | 0.3419 | 0.3444 | 0.3445 |
| p1 | ASMC ct | 0.3461 | 0.3507 | 0.3550 | 0.3589 | 0.3643 |
| p1 | ASMC nt | 0.3515 | 0.3562 | 0.3607 | 0.3647 | 0.3702 |
| p1 | PID-CT ct | 0.3382 | 0.3389 | 0.3410 | 0.3440 | 0.3431 |
| p1 | PID-CT nt | 0.3425 | 0.3421 | 0.3431 | 0.3455 | 0.3439 |
| p1 | H-inf | 0.3405 | 0.3394 | 0.3406 | 0.3431 | 0.3431 |

Mean score, test set (8):

| tuning | controller | 0.1x | 0.3x | 0.5x | 0.7x | 1.0x |
|---|---|---|---|---|---|---|
| nom | ASMC ct | 0.3235 | 0.3272 | 0.3309 | 0.3351 | 0.3471 |
| nom | ASMC nt | 0.3277 | 0.3317 | 0.3359 | 0.3399 | 0.3512 |
| nom | PID-CT ct | 0.3083 | 0.3092 | 0.3102 | 0.3136 | 0.3197 |
| nom | PID-CT nt | 0.3205 | 0.3151 | 0.3146 | 0.3169 | 0.3215 |
| nom | H-inf | 0.3181 | 0.3140 | 0.3131 | 0.3155 | 0.3215 |
| p1 | ASMC ct | 0.3192 | 0.3231 | 0.3272 | 0.3315 | 0.3436 |
| p1 | ASMC nt | 0.3249 | 0.3290 | 0.3329 | 0.3371 | 0.3486 |
| p1 | PID-CT ct | 0.3099 | 0.3108 | 0.3119 | 0.3152 | 0.3210 |
| p1 | PID-CT nt | 0.3142 | 0.3120 | 0.3126 | 0.3152 | 0.3200 |
| p1 | H-inf | 0.3167 | 0.3127 | 0.3119 | 0.3145 | 0.3205 |

**Statistically significant results (exact two-sided Wilcoxon p < 0.05, unit = trajectory, paired; no multiplicity correction):**
- **PID-CT beats ASMC** (ct vs ct, nt vs nt), both tunings. Tuning set: p = 1.2e-4 (14/14 trajectories) at every level, except nt at 0.1x (not significant: p 0.19 nom, 0.091 p1). Test set: p = 0.0078 (8/8) at 0.3x-1.0x for ct and nt, and ASMC ct at 0.1x; ASMC nt at 0.1x not significant (p 0.15 / 0.11). The gap is smallest at 0.1x (+0.008 to +0.011) and largest at 1.0x (+0.021 to +0.027, tuning set).
- **H-inf vs PID-CT** (tuning set): H-inf better than PID-CT nt for the 1.0x-tuned set at 0.1x (-0.0047 [-0.0095,-0.0007], p 0.03) and 0.3x (-0.0030, p 0.03); H-inf worse than PID-CT ct for the 1.0x-tuned set at 0.1x (+0.0054, p 8.5e-4), 0.3x (+0.0029, p 0.0085) and 0.5x (+0.0018, p 0.0085). With the 0.1x-tuned set there is no significant H-inf vs PID-CT difference on the tuning set at any level. Test set: none significant (all p >= 0.055). Test without anchor (7): only two isolated hits (p1 0.1x H-inf worse than PID-CT nt, +0.0038, p 0.047; p1 1.0x H-inf better than PID-CT ct, -0.0022, p 0.031), in opposite directions. About 120 comparisons per set were run, so a few p ~ 0.03-0.05 hits are expected by chance; H-inf vs PID-CT is best described as equivalent (|difference| <= ~0.005 everywhere).

Other findings:
- ASMC improves monotonically as p1 falls (ct 0.365 -> 0.348 at 0.1x; 0.1x retune another ~0.002). PI-FF and H-inf improve far less and not monotonically (PI-FF nt with 1.0x tuning gets worse at 0.1x, 0.3472 vs 0.3440 at 0.3x; the 0.1x retune fixes it, 0.3425).
- Retune scores at 0.1x (matched model, tuning score): ASMC clean 0.1360-0.1371 (vs 0.1555-0.1562 at 1.0x), PI-FF clean 0.1325-0.1328 (vs 0.146), ASMC noisy best 0.4732, PI-FF noisy best 0.4677, H-inf 0.4395-0.4972.
- H-inf optimiser-seed spread (tuning set, 1.0x-tuned): 0.3389-0.3450 at 0.1x; comparable to the H-inf vs PID-CT differences.
- H-inf lambda at 0.1x (and some 1.0x seeds) sits at or near the upper edge of the search box; box not widened. W_U/W_Delta stay fitted at nominal p1.
