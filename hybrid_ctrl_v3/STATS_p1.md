# p1 (drivetrain damping) sweep, frozen corrected ESKF

Plant AND every controller model (ASMC/PI-FF d_eff, H-inf design plant) get the same p1 at each level (matched); gains fixed at tuned values; ESKF frozen (does not use p1). 'nom' = controllers tuned at 1.0x p1;
'p1' = controllers retuned at 0.1x p1 (best seed per controller by 0.1x tuning score). Lower score is better.
Paired differences: unit = trajectory (mean over noise seeds 101-105), exact Wilcoxon, cluster bootstrap 95% CI; d>0 = first worse.

## Mean score, Tuning set (14 trajectories)

| tuning | controller | 0.1x | 0.3x | 0.5x | 0.7x | 1.0x |
|---|---|---|---|---|---|---|
| nom | ASMC ct | 0.3478 | 0.3521 | 0.3562 | 0.3599 | 0.3654 |
| nom | ASMC nt | 0.3543 | 0.3591 | 0.3635 | 0.3676 | 0.3728 |
| nom | PID-CT ct | 0.3370 | 0.3381 | 0.3402 | 0.3434 | 0.3423 |
| nom | PID-CT nt | 0.3472 | 0.3440 | 0.3449 | 0.3460 | 0.3454 |
| nom | H-inf (4-seed mean) | 0.3425 | 0.3410 | 0.3419 | 0.3444 | 0.3445 |
| p1 | ASMC ct | 0.3461 | 0.3507 | 0.3550 | 0.3589 | 0.3643 |
| p1 | ASMC nt | 0.3515 | 0.3562 | 0.3607 | 0.3647 | 0.3702 |
| p1 | PID-CT ct | 0.3382 | 0.3389 | 0.3410 | 0.3440 | 0.3431 |
| p1 | PID-CT nt | 0.3425 | 0.3421 | 0.3431 | 0.3455 | 0.3439 |
| p1 | H-inf (4-seed mean) | 0.3405 | 0.3394 | 0.3406 | 0.3431 | 0.3431 |

### H-inf optimiser-seed spread (mean score)

| tuning | seed | 0.1x | 0.3x | 0.5x | 0.7x | 1.0x |
|---|---|---|---|---|---|---|
| nom | s1 | 0.3389 | 0.3392 | 0.3403 | 0.3433 | 0.3434 |
| nom | s2 | 0.3450 | 0.3420 | 0.3426 | 0.3450 | 0.3448 |
| nom | s3 | 0.3415 | 0.3408 | 0.3419 | 0.3445 | 0.3446 |
| nom | s4 | 0.3445 | 0.3418 | 0.3428 | 0.3449 | 0.3452 |
| p1 | s1 | 0.3393 | 0.3390 | 0.3403 | 0.3428 | 0.3427 |
| p1 | s2 | 0.3414 | 0.3392 | 0.3402 | 0.3427 | 0.3427 |
| p1 | s3 | 0.3374 | 0.3380 | 0.3395 | 0.3421 | 0.3419 |
| p1 | s4 | 0.3439 | 0.3415 | 0.3427 | 0.3449 | 0.3450 |

## Mean score, Test set (8 trajectories)

| tuning | controller | 0.1x | 0.3x | 0.5x | 0.7x | 1.0x |
|---|---|---|---|---|---|---|
| nom | ASMC ct | 0.3235 | 0.3272 | 0.3309 | 0.3351 | 0.3471 |
| nom | ASMC nt | 0.3277 | 0.3317 | 0.3359 | 0.3399 | 0.3512 |
| nom | PID-CT ct | 0.3083 | 0.3092 | 0.3102 | 0.3136 | 0.3197 |
| nom | PID-CT nt | 0.3205 | 0.3151 | 0.3146 | 0.3169 | 0.3215 |
| nom | H-inf (4-seed mean) | 0.3181 | 0.3140 | 0.3131 | 0.3155 | 0.3215 |
| p1 | ASMC ct | 0.3192 | 0.3231 | 0.3272 | 0.3315 | 0.3436 |
| p1 | ASMC nt | 0.3249 | 0.3290 | 0.3329 | 0.3371 | 0.3486 |
| p1 | PID-CT ct | 0.3099 | 0.3108 | 0.3119 | 0.3152 | 0.3210 |
| p1 | PID-CT nt | 0.3142 | 0.3120 | 0.3126 | 0.3152 | 0.3200 |
| p1 | H-inf (4-seed mean) | 0.3167 | 0.3127 | 0.3119 | 0.3145 | 0.3205 |

## Paired differences, Tuning (14)

| tuning | p1 | comparison | mean diff [95% CI] | d>0 | Wilcoxon p |
|---|---|---|---|---|---|
| nom | 0.1x | H-inf (4-seed mean) - PID-CT nt | -0.0047 [-0.0095, -0.0007] | 2/14 | 0.03 |
| nom | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0054 [+0.0024, +0.0096] | 13/14 | 0.00085 |
| nom | 0.1x | ASMC nt - PID-CT nt | +0.0071 [-0.0044, +0.0224] | 9/14 | 0.19 |
| nom | 0.1x | ASMC ct - PID-CT ct | +0.0108 [+0.0068, +0.0163] | 14/14 | 0.00012 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT nt | -0.0030 [-0.0057, -0.0006] | 3/14 | 0.03 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0029 [+0.0008, +0.0052] | 12/14 | 0.0085 |
| nom | 0.3x | ASMC nt - PID-CT nt | +0.0151 [+0.0052, +0.0300] | 14/14 | 0.00012 |
| nom | 0.3x | ASMC ct - PID-CT ct | +0.0141 [+0.0088, +0.0210] | 14/14 | 0.00012 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT nt | -0.0029 [-0.0066, -0.0002] | 4/14 | 0.058 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT ct | +0.0018 [-0.0003, +0.0037] | 13/14 | 0.0085 |
| nom | 0.5x | ASMC nt - PID-CT nt | +0.0187 [+0.0077, +0.0328] | 14/14 | 0.00012 |
| nom | 0.5x | ASMC ct - PID-CT ct | +0.0160 [+0.0091, +0.0247] | 14/14 | 0.00012 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT nt | -0.0016 [-0.0040, +0.0003] | 7/14 | 0.39 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT ct | +0.0010 [-0.0014, +0.0035] | 11/14 | 0.12 |
| nom | 0.7x | ASMC nt - PID-CT nt | +0.0216 [+0.0093, +0.0376] | 14/14 | 0.00012 |
| nom | 0.7x | ASMC ct - PID-CT ct | +0.0165 [+0.0090, +0.0263] | 14/14 | 0.00012 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT nt | -0.0009 [-0.0042, +0.0015] | 8/14 | 0.63 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT ct | +0.0022 [-0.0015, +0.0062] | 10/14 | 0.17 |
| nom | 1.0x | ASMC nt - PID-CT nt | +0.0274 [+0.0124, +0.0461] | 14/14 | 0.00012 |
| nom | 1.0x | ASMC ct - PID-CT ct | +0.0230 [+0.0124, +0.0394] | 14/14 | 0.00012 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT nt | -0.0020 [-0.0043, +0.0001] | 5/14 | 0.3 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0023 [-0.0007, +0.0060] | 10/14 | 0.091 |
| p1 | 0.1x | ASMC nt - PID-CT nt | +0.0090 [-0.0000, +0.0219] | 11/14 | 0.091 |
| p1 | 0.1x | ASMC ct - PID-CT ct | +0.0079 [+0.0030, +0.0151] | 14/14 | 0.00012 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT nt | -0.0027 [-0.0065, -0.0001] | 3/14 | 0.078 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0006 [-0.0008, +0.0020] | 7/14 | 0.58 |
| p1 | 0.3x | ASMC nt - PID-CT nt | +0.0141 [+0.0058, +0.0254] | 14/14 | 0.00012 |
| p1 | 0.3x | ASMC ct - PID-CT ct | +0.0119 [+0.0050, +0.0211] | 14/14 | 0.00012 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT nt | -0.0025 [-0.0064, +0.0000] | 4/14 | 0.15 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT ct | -0.0003 [-0.0019, +0.0010] | 6/14 | 0.67 |
| p1 | 0.5x | ASMC nt - PID-CT nt | +0.0176 [+0.0075, +0.0305] | 14/14 | 0.00012 |
| p1 | 0.5x | ASMC ct - PID-CT ct | +0.0141 [+0.0054, +0.0251] | 14/14 | 0.00012 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT nt | -0.0024 [-0.0066, +0.0003] | 7/14 | 0.63 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT ct | -0.0008 [-0.0027, +0.0007] | 4/14 | 0.27 |
| p1 | 0.7x | ASMC nt - PID-CT nt | +0.0192 [+0.0084, +0.0329] | 14/14 | 0.00012 |
| p1 | 0.7x | ASMC ct - PID-CT ct | +0.0149 [+0.0057, +0.0260] | 14/14 | 0.00012 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT nt | -0.0008 [-0.0045, +0.0017] | 9/14 | 0.33 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT ct | +0.0000 [-0.0029, +0.0028] | 5/14 | 0.86 |
| p1 | 1.0x | ASMC nt - PID-CT nt | +0.0263 [+0.0118, +0.0451] | 14/14 | 0.00012 |
| p1 | 1.0x | ASMC ct - PID-CT ct | +0.0212 [+0.0088, +0.0384] | 14/14 | 0.00012 |

## Paired differences, Test (8)

| tuning | p1 | comparison | mean diff [95% CI] | d>0 | Wilcoxon p |
|---|---|---|---|---|---|
| nom | 0.1x | H-inf (4-seed mean) - PID-CT nt | -0.0025 [-0.0087, +0.0014] | 5/8 | 1 |
| nom | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0098 [+0.0008, +0.0212] | 7/8 | 0.055 |
| nom | 0.1x | ASMC nt - PID-CT nt | +0.0072 [-0.0056, +0.0178] | 7/8 | 0.15 |
| nom | 0.1x | ASMC ct - PID-CT ct | +0.0152 [+0.0089, +0.0234] | 8/8 | 0.0078 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT nt | -0.0011 [-0.0054, +0.0021] | 4/8 | 0.95 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0048 [-0.0004, +0.0120] | 5/8 | 0.38 |
| nom | 0.3x | ASMC nt - PID-CT nt | +0.0166 [+0.0082, +0.0281] | 8/8 | 0.0078 |
| nom | 0.3x | ASMC ct - PID-CT ct | +0.0180 [+0.0114, +0.0262] | 8/8 | 0.0078 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT nt | -0.0014 [-0.0043, +0.0007] | 3/8 | 0.55 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT ct | +0.0029 [-0.0009, +0.0078] | 4/8 | 0.95 |
| nom | 0.5x | ASMC nt - PID-CT nt | +0.0213 [+0.0089, +0.0360] | 8/8 | 0.0078 |
| nom | 0.5x | ASMC ct - PID-CT ct | +0.0207 [+0.0109, +0.0326] | 8/8 | 0.0078 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT nt | -0.0015 [-0.0041, +0.0007] | 3/8 | 0.55 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT ct | +0.0019 [-0.0013, +0.0059] | 3/8 | 1 |
| nom | 0.7x | ASMC nt - PID-CT nt | +0.0230 [+0.0090, +0.0390] | 8/8 | 0.0078 |
| nom | 0.7x | ASMC ct - PID-CT ct | +0.0215 [+0.0105, +0.0354] | 8/8 | 0.0078 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT nt | -0.0000 [-0.0019, +0.0016] | 5/8 | 0.64 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT ct | +0.0017 [-0.0017, +0.0070] | 3/8 | 0.95 |
| nom | 1.0x | ASMC nt - PID-CT nt | +0.0297 [+0.0094, +0.0551] | 8/8 | 0.0078 |
| nom | 1.0x | ASMC ct - PID-CT ct | +0.0274 [+0.0096, +0.0529] | 8/8 | 0.0078 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT nt | +0.0024 [-0.0021, +0.0087] | 6/8 | 0.25 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0067 [-0.0006, +0.0157] | 4/8 | 0.55 |
| p1 | 0.1x | ASMC nt - PID-CT nt | +0.0106 [+0.0013, +0.0219] | 7/8 | 0.11 |
| p1 | 0.1x | ASMC ct - PID-CT ct | +0.0093 [+0.0041, +0.0163] | 8/8 | 0.0078 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT nt | +0.0007 [-0.0024, +0.0044] | 4/8 | 0.95 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0019 [-0.0016, +0.0068] | 2/8 | 0.74 |
| p1 | 0.3x | ASMC nt - PID-CT nt | +0.0170 [+0.0078, +0.0286] | 8/8 | 0.0078 |
| p1 | 0.3x | ASMC ct - PID-CT ct | +0.0124 [+0.0056, +0.0203] | 8/8 | 0.0078 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT nt | -0.0007 [-0.0022, +0.0006] | 4/8 | 0.74 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT ct | +0.0000 [-0.0022, +0.0027] | 2/8 | 0.74 |
| p1 | 0.5x | ASMC nt - PID-CT nt | +0.0204 [+0.0081, +0.0356] | 8/8 | 0.0078 |
| p1 | 0.5x | ASMC ct - PID-CT ct | +0.0153 [+0.0052, +0.0273] | 8/8 | 0.0078 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT nt | -0.0007 [-0.0018, +0.0003] | 3/8 | 0.31 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT ct | -0.0007 [-0.0025, +0.0014] | 2/8 | 0.74 |
| p1 | 0.7x | ASMC nt - PID-CT nt | +0.0219 [+0.0082, +0.0387] | 8/8 | 0.0078 |
| p1 | 0.7x | ASMC ct - PID-CT ct | +0.0164 [+0.0052, +0.0299] | 8/8 | 0.0078 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT nt | +0.0004 [-0.0007, +0.0018] | 3/8 | 1 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT ct | -0.0006 [-0.0030, +0.0029] | 2/8 | 0.25 |
| p1 | 1.0x | ASMC nt - PID-CT nt | +0.0285 [+0.0081, +0.0546] | 8/8 | 0.0078 |
| p1 | 1.0x | ASMC ct - PID-CT ct | +0.0226 [+0.0047, +0.0477] | 8/8 | 0.0078 |

## Paired differences, Test without anchor (7)

| tuning | p1 | comparison | mean diff [95% CI] | d>0 | Wilcoxon p |
|---|---|---|---|---|---|
| nom | 0.1x | H-inf (4-seed mean) - PID-CT nt | +0.0005 [-0.0009, +0.0019] | 5/7 | 0.58 |
| nom | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0077 [+0.0004, +0.0207] | 6/7 | 0.11 |
| nom | 0.1x | ASMC nt - PID-CT nt | +0.0124 [+0.0062, +0.0201] | 7/7 | 0.016 |
| nom | 0.1x | ASMC ct - PID-CT ct | +0.0169 [+0.0109, +0.0254] | 7/7 | 0.016 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT nt | +0.0008 [-0.0007, +0.0027] | 4/7 | 0.69 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0040 [-0.0007, +0.0124] | 4/7 | 0.69 |
| nom | 0.3x | ASMC nt - PID-CT nt | +0.0164 [+0.0069, +0.0300] | 7/7 | 0.016 |
| nom | 0.3x | ASMC ct - PID-CT ct | +0.0166 [+0.0103, +0.0254] | 7/7 | 0.016 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT nt | -0.0002 [-0.0013, +0.0010] | 3/7 | 0.94 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT ct | +0.0019 [-0.0012, +0.0072] | 3/7 | 0.69 |
| nom | 0.5x | ASMC nt - PID-CT nt | +0.0176 [+0.0071, +0.0328] | 7/7 | 0.016 |
| nom | 0.5x | ASMC ct - PID-CT ct | +0.0163 [+0.0097, +0.0258] | 7/7 | 0.016 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT nt | -0.0004 [-0.0020, +0.0011] | 3/7 | 0.94 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT ct | +0.0005 [-0.0016, +0.0037] | 2/7 | 0.58 |
| nom | 0.7x | ASMC nt - PID-CT nt | +0.0185 [+0.0071, +0.0347] | 7/7 | 0.016 |
| nom | 0.7x | ASMC ct - PID-CT ct | +0.0158 [+0.0093, +0.0253] | 7/7 | 0.016 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT nt | -0.0004 [-0.0023, +0.0012] | 4/7 | 0.94 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT ct | -0.0007 [-0.0021, +0.0010] | 2/7 | 0.47 |
| nom | 1.0x | ASMC nt - PID-CT nt | +0.0195 [+0.0074, +0.0369] | 7/7 | 0.016 |
| nom | 1.0x | ASMC ct - PID-CT ct | +0.0153 [+0.0088, +0.0244] | 7/7 | 0.016 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT nt | +0.0038 [+0.0003, +0.0100] | 6/7 | 0.047 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0047 [-0.0010, +0.0146] | 3/7 | 0.94 |
| p1 | 0.1x | ASMC nt - PID-CT nt | +0.0139 [+0.0061, +0.0241] | 7/7 | 0.016 |
| p1 | 0.1x | ASMC ct - PID-CT ct | +0.0104 [+0.0048, +0.0179] | 7/7 | 0.016 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT nt | +0.0018 [-0.0003, +0.0051] | 4/7 | 0.81 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0013 [-0.0019, +0.0067] | 1/7 | 0.3 |
| p1 | 0.3x | ASMC nt - PID-CT nt | +0.0157 [+0.0063, +0.0292] | 7/7 | 0.016 |
| p1 | 0.3x | ASMC ct - PID-CT ct | +0.0106 [+0.0044, +0.0193] | 7/7 | 0.016 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT nt | +0.0000 [-0.0007, +0.0008] | 4/7 | 0.94 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT ct | -0.0006 [-0.0025, +0.0025] | 1/7 | 0.3 |
| p1 | 0.5x | ASMC nt - PID-CT nt | +0.0159 [+0.0063, +0.0296] | 7/7 | 0.016 |
| p1 | 0.5x | ASMC ct - PID-CT ct | +0.0108 [+0.0041, +0.0207] | 7/7 | 0.016 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT nt | -0.0003 [-0.0011, +0.0005] | 3/7 | 0.58 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT ct | -0.0014 [-0.0028, +0.0004] | 1/7 | 0.3 |
| p1 | 0.7x | ASMC nt - PID-CT nt | +0.0165 [+0.0064, +0.0309] | 7/7 | 0.016 |
| p1 | 0.7x | ASMC ct - PID-CT ct | +0.0109 [+0.0038, +0.0208] | 7/7 | 0.016 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT nt | -0.0002 [-0.0009, +0.0006] | 2/7 | 0.58 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT ct | -0.0022 [-0.0033, -0.0009] | 1/7 | 0.031 |
| p1 | 1.0x | ASMC nt - PID-CT nt | +0.0174 [+0.0065, +0.0333] | 7/7 | 0.016 |
| p1 | 1.0x | ASMC ct - PID-CT ct | +0.0108 [+0.0035, +0.0213] | 7/7 | 0.016 |

