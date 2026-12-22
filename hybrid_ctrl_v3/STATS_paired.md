# Paired comparison, frozen corrected ESKF (counterpart of supplement Table S12)

Unit: trajectory. d_j = mean over noise seeds 101-105 of J_ctrl - J_ref (lower J is better, so d>0 means the
first controller is worse). 95% CI: cluster bootstrap over trajectories, 20 000 resamples. Wilcoxon and sign
test are exact, two-sided. Run-level: runs with J_ctrl > J_ref. Test(7) drops the coupled-vomega anchor.

## noisy-tuned (like for like), H-inf = mean of 4 optimiser seeds (refit weights)

| Set | Difference | Mean [95% CI] | d_j > 0 | Wilcoxon p | sign p | Run-level |
|---|---|---|---|---|---|---|
| Tuning (14) | H-inf c (4-seed mean) - PID-CT nt(s4) | -0.0009 [-0.0043, +0.0015] | 8/14 | 0.63 | 0.79 | 35/70 |
| Tuning (14) | ASMC nt(s4) - PID-CT nt(s4) | +0.0274 [+0.0121, +0.0463] | 14/14 | 0.00012 | 0.00012 | 69/70 |
| Tuning (14) | ASMC nt(s4) - H-inf c (4-seed mean) | +0.0283 [+0.0119, +0.0492] | 14/14 | 0.00012 | 0.00012 | 70/70 |
| Test (8) | H-inf c (4-seed mean) - PID-CT nt(s4) | -0.0000 [-0.0019, +0.0016] | 5/8 | 0.64 | 0.73 | 23/40 |
| Test (8) | ASMC nt(s4) - PID-CT nt(s4) | +0.0297 [+0.0094, +0.0555] | 8/8 | 0.0078 | 0.0078 | 39/40 |
| Test (8) | ASMC nt(s4) - H-inf c (4-seed mean) | +0.0297 [+0.0087, +0.0549] | 8/8 | 0.0078 | 0.0078 | 39/40 |
| Test without anchor (7) | H-inf c (4-seed mean) - PID-CT nt(s4) | -0.0004 [-0.0024, +0.0013] | 4/7 | 0.94 | 1 | 20/35 |
| Test without anchor (7) | ASMC nt(s4) - PID-CT nt(s4) | +0.0195 [+0.0075, +0.0369] | 7/7 | 0.016 | 0.016 | 34/35 |
| Test without anchor (7) | ASMC nt(s4) - H-inf c (4-seed mean) | +0.0199 [+0.0068, +0.0394] | 7/7 | 0.016 | 0.016 | 34/35 |

## clean-tuned PI-FF / ASMC vs noisy-tuned H-inf (4-seed mean)

| Set | Difference | Mean [95% CI] | d_j > 0 | Wilcoxon p | sign p | Run-level |
|---|---|---|---|---|---|---|
| Tuning (14) | H-inf c (4-seed mean) - PID-CT ct(s3) | +0.0022 [-0.0016, +0.0062] | 10/14 | 0.17 | 0.18 | 44/70 |
| Tuning (14) | ASMC ct(s5) - PID-CT ct(s3) | +0.0230 [+0.0123, +0.0390] | 14/14 | 0.00012 | 0.00012 | 69/70 |
| Tuning (14) | ASMC ct(s5) - H-inf c (4-seed mean) | +0.0209 [+0.0106, +0.0348] | 14/14 | 0.00012 | 0.00012 | 70/70 |
| Test (8) | H-inf c (4-seed mean) - PID-CT ct(s3) | +0.0017 [-0.0017, +0.0070] | 3/8 | 0.95 | 0.73 | 16/40 |
| Test (8) | ASMC ct(s5) - PID-CT ct(s3) | +0.0274 [+0.0099, +0.0533] | 8/8 | 0.0078 | 0.0078 | 40/40 |
| Test (8) | ASMC ct(s5) - H-inf c (4-seed mean) | +0.0256 [+0.0111, +0.0468] | 8/8 | 0.0078 | 0.0078 | 40/40 |
| Test without anchor (7) | H-inf c (4-seed mean) - PID-CT ct(s3) | -0.0007 [-0.0020, +0.0010] | 2/7 | 0.47 | 0.45 | 11/35 |
| Test without anchor (7) | ASMC ct(s5) - PID-CT ct(s3) | +0.0153 [+0.0088, +0.0246] | 7/7 | 0.016 | 0.016 | 35/35 |
| Test without anchor (7) | ASMC ct(s5) - H-inf c (4-seed mean) | +0.0159 [+0.0097, +0.0242] | 7/7 | 0.016 | 0.016 | 35/35 |

## H-inf optimiser seeds (noisy-tuned) vs PID-CT noisy-tuned (s4)

| H-inf | Set | Mean [95% CI] | d_j > 0 | Wilcoxon p | Run-level |
|---|---|---|---|---|---|
| H-inf c (s1) | Tuning (14) | -0.0020 [-0.0045, -0.0001] | 5/14 | 0.15 | 31/70 |
| H-inf c (s1) | Test (8) | -0.0013 [-0.0040, +0.0006] | 4/8 | 0.95 | 23/40 |
| H-inf c (s1) | Test without anchor (7) | -0.0014 [-0.0046, +0.0008] | 4/7 | 1 | 21/35 |
| H-inf c (s2) | Tuning (14) | -0.0005 [-0.0045, +0.0020] | 10/14 | 0.27 | 39/70 |
| H-inf c (s2) | Test (8) | +0.0005 [-0.0013, +0.0021] | 5/8 | 0.38 | 27/40 |
| H-inf c (s2) | Test without anchor (7) | +0.0002 [-0.0017, +0.0020] | 4/7 | 0.58 | 24/35 |
| H-inf c (s3) | Tuning (14) | -0.0008 [-0.0043, +0.0018] | 8/14 | 0.81 | 34/70 |
| H-inf c (s3) | Test (8) | -0.0001 [-0.0017, +0.0015] | 3/8 | 0.84 | 22/40 |
| H-inf c (s3) | Test without anchor (7) | -0.0006 [-0.0021, +0.0008] | 2/7 | 0.47 | 19/35 |
| H-inf c (s4) | Tuning (14) | -0.0002 [-0.0040, +0.0024] | 10/14 | 0.24 | 39/70 |
| H-inf c (s4) | Test (8) | +0.0008 [-0.0008, +0.0026] | 5/8 | 0.38 | 27/40 |
| H-inf c (s4) | Test without anchor (7) | +0.0002 [-0.0012, +0.0017] | 4/7 | 0.69 | 23/35 |
| H-inf c (4-seed mean) | Tuning (14) | -0.0009 [-0.0043, +0.0015] | 8/14 | 0.63 | 35/70 |
| H-inf c (4-seed mean) | Test (8) | -0.0000 [-0.0019, +0.0016] | 5/8 | 0.64 | 23/40 |
| H-inf c (4-seed mean) | Test without anchor (7) | -0.0004 [-0.0024, +0.0013] | 4/7 | 0.94 | 20/35 |
| H-inf nt (s2) | Tuning (14) | +0.0017 [-0.0001, +0.0033] | 11/14 | 0.035 | 56/70 |
| H-inf nt (s2) | Test (8) | +0.0038 [+0.0011, +0.0073] | 7/8 | 0.016 | 31/40 |
| H-inf nt (s2) | Test without anchor (7) | +0.0034 [+0.0006, +0.0074] | 6/7 | 0.031 | 26/35 |
| H-inf ESKF-tuned | Tuning (14) | -0.0051 [-0.0100, -0.0009] | 6/14 | 0.12 | 23/70 |
| H-inf ESKF-tuned | Test (8) | -0.0035 [-0.0102, +0.0012] | 5/8 | 0.84 | 24/40 |
| H-inf ESKF-tuned | Test without anchor (7) | -0.0004 [-0.0033, +0.0015] | 5/7 | 0.38 | 24/35 |

## Mean score over all runs

| config | train (70 runs) | test (40 runs) |
|---|---|---|
| ASMC ct(s5) | 0.3654 | 0.3471 |
| ASMC nt(s4) | 0.3728 | 0.3512 |
| H-inf ESKF-tuned | 0.3403 | 0.3180 |
| H-inf c (4-seed mean) | 0.3445 | 0.3215 |
| H-inf c (s1) | 0.3434 | 0.3202 |
| H-inf c (s2) | 0.3448 | 0.3220 |
| H-inf c (s3) | 0.3446 | 0.3214 |
| H-inf c (s4) | 0.3452 | 0.3223 |
| H-inf nt (s1) | 0.3408 | 0.3182 |
| H-inf nt (s2) | 0.3471 | 0.3253 |
| H-inf nt (s3) | 0.3447 | 0.3226 |
| H-inf nt (s4) | 0.3401 | 0.3184 |
| PID-CT ct(s3) | 0.3423 | 0.3197 |
| PID-CT nt(s4) | 0.3454 | 0.3215 |
