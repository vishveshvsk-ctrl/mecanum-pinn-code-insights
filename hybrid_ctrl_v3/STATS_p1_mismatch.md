# p1 (drivetrain damping) sweep, frozen corrected ESKF

Plant p1 scaled by the level shown; controller and estimator models stay nominal. 'nom' = controllers tuned at 1.0x p1;
'p1' = controllers retuned at 0.1x p1 (best seed per controller by 0.1x tuning score). Lower score is better.
Paired differences: unit = trajectory (mean over noise seeds 101-105), exact Wilcoxon, cluster bootstrap 95% CI; d>0 = first worse.

## Mean score, Tuning set (14 trajectories)

| tuning | controller | 0.1x | 0.3x | 0.5x | 0.7x | 1.0x |
|---|---|---|---|---|---|---|
| nom | ASMC ct | 9.2725 | 1.5477 | 0.3693 | 0.3613 | 0.3654 |
| nom | ASMC nt | 15.4047 | 4.1755 | 0.5649 | 0.4097 | 0.3728 |
| nom | PID-CT ct | 0.3371 | 0.3390 | 0.3411 | 0.3445 | 0.3423 |
| nom | PID-CT nt | 0.3554 | 0.3537 | 0.3525 | 0.3525 | 0.3454 |
| nom | H-inf (4-seed mean) | 0.3580 | 0.3547 | 0.3520 | 0.3506 | 0.3445 |
| p1 | ASMC ct | 3.9878 | 0.6511 | 0.3943 | 0.3924 | 0.3876 |
| p1 | ASMC nt | 5.5295 | 0.7628 | 0.4028 | 0.3910 | 0.3705 |
| p1 | PID-CT ct | 0.3367 | 0.3394 | 0.3424 | 0.3454 | 0.3435 |
| p1 | PID-CT nt | 0.3406 | 0.3418 | 0.3442 | 0.3458 | 0.3426 |
| p1 | H-inf (4-seed mean) | 0.3519 | 0.3498 | 0.3489 | 0.3480 | 0.3427 |

### H-inf optimiser-seed spread (mean score)

| tuning | seed | 0.1x | 0.3x | 0.5x | 0.7x | 1.0x |
|---|---|---|---|---|---|---|
| nom | s1 | 0.3483 | 0.3471 | 0.3474 | 0.3479 | 0.3434 |
| nom | s2 | 0.3632 | 0.3582 | 0.3544 | 0.3519 | 0.3448 |
| nom | s3 | 0.3587 | 0.3559 | 0.3522 | 0.3510 | 0.3446 |
| nom | s4 | 0.3617 | 0.3575 | 0.3539 | 0.3516 | 0.3452 |
| p1 | s1 | 0.3409 | 0.3414 | 0.3435 | 0.3449 | 0.3414 |
| p1 | s2 | 0.3535 | 0.3512 | 0.3497 | 0.3485 | 0.3427 |
| p1 | s3 | 0.3538 | 0.3514 | 0.3499 | 0.3486 | 0.3428 |
| p1 | s4 | 0.3593 | 0.3553 | 0.3523 | 0.3501 | 0.3439 |

## Mean score, Test set (8 trajectories)

| tuning | controller | 0.1x | 0.3x | 0.5x | 0.7x | 1.0x |
|---|---|---|---|---|---|---|
| nom | ASMC ct | 0.4163 | 0.3350 | 0.3343 | 0.3343 | 0.3471 |
| nom | ASMC nt | 6.4726 | 1.2629 | 0.4061 | 0.3759 | 0.3512 |
| nom | PID-CT ct | 0.3093 | 0.3101 | 0.3111 | 0.3151 | 0.3197 |
| nom | PID-CT nt | 0.3263 | 0.3228 | 0.3191 | 0.3201 | 0.3215 |
| nom | H-inf (4-seed mean) | 0.3225 | 0.3192 | 0.3169 | 0.3183 | 0.3215 |
| p1 | ASMC ct | 0.4514 | 0.3651 | 0.3718 | 0.3760 | 0.3795 |
| p1 | ASMC nt | 1.2418 | 0.3623 | 0.3608 | 0.3623 | 0.3476 |
| p1 | PID-CT ct | 0.3096 | 0.3107 | 0.3126 | 0.3167 | 0.3219 |
| p1 | PID-CT nt | 0.3124 | 0.3123 | 0.3125 | 0.3156 | 0.3194 |
| p1 | H-inf (4-seed mean) | 0.3193 | 0.3166 | 0.3150 | 0.3168 | 0.3202 |

## Paired differences, Tuning (14)

| tuning | p1 | comparison | mean diff [95% CI] | d>0 | Wilcoxon p |
|---|---|---|---|---|---|
| nom | 0.1x | H-inf (4-seed mean) - PID-CT nt | +0.0026 [-0.0018, +0.0088] | 4/14 | 0.71 |
| nom | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0209 [+0.0122, +0.0321] | 14/14 | 0.00012 |
| nom | 0.1x | ASMC nt - PID-CT nt | +15.0493 [+7.5859, +24.8750] | 14/14 | 0.00012 |
| nom | 0.1x | ASMC ct - PID-CT ct | +8.9354 [+3.9443, +14.1667] | 14/14 | 0.00012 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT nt | +0.0010 [-0.0022, +0.0052] | 6/14 | 0.76 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0157 [+0.0095, +0.0240] | 14/14 | 0.00012 |
| nom | 0.3x | ASMC nt - PID-CT nt | +3.8218 [+1.6001, +6.6907] | 14/14 | 0.00012 |
| nom | 0.3x | ASMC ct - PID-CT ct | +1.2087 [+0.2607, +2.4386] | 14/14 | 0.00012 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT nt | -0.0006 [-0.0021, +0.0009] | 6/14 | 0.58 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT ct | +0.0109 [+0.0070, +0.0159] | 14/14 | 0.00012 |
| nom | 0.5x | ASMC nt - PID-CT nt | +0.2124 [+0.0930, +0.3676] | 14/14 | 0.00012 |
| nom | 0.5x | ASMC ct - PID-CT ct | +0.0282 [+0.0173, +0.0413] | 14/14 | 0.00012 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT nt | -0.0018 [-0.0048, +0.0002] | 5/14 | 0.15 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT ct | +0.0061 [+0.0034, +0.0091] | 13/14 | 0.0012 |
| nom | 0.7x | ASMC nt - PID-CT nt | +0.0573 [+0.0239, +0.0966] | 14/14 | 0.00012 |
| nom | 0.7x | ASMC ct - PID-CT ct | +0.0168 [+0.0096, +0.0265] | 14/14 | 0.00012 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT nt | -0.0009 [-0.0042, +0.0015] | 8/14 | 0.63 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT ct | +0.0022 [-0.0015, +0.0062] | 10/14 | 0.17 |
| nom | 1.0x | ASMC nt - PID-CT nt | +0.0274 [+0.0124, +0.0461] | 14/14 | 0.00012 |
| nom | 1.0x | ASMC ct - PID-CT ct | +0.0230 [+0.0124, +0.0394] | 14/14 | 0.00012 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT nt | +0.0113 [+0.0068, +0.0171] | 14/14 | 0.00012 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0151 [+0.0093, +0.0220] | 14/14 | 0.00012 |
| p1 | 0.1x | ASMC nt - PID-CT nt | +5.1889 [+2.0227, +9.4792] | 14/14 | 0.00012 |
| p1 | 0.1x | ASMC ct - PID-CT ct | +3.6511 [+1.7470, +5.8505] | 14/14 | 0.00012 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT nt | +0.0080 [+0.0049, +0.0119] | 14/14 | 0.00012 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0105 [+0.0059, +0.0157] | 13/14 | 0.00061 |
| p1 | 0.3x | ASMC nt - PID-CT nt | +0.4209 [+0.2004, +0.6744] | 14/14 | 0.00012 |
| p1 | 0.3x | ASMC ct - PID-CT ct | +0.3117 [+0.1294, +0.5492] | 14/14 | 0.00012 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT nt | +0.0047 [+0.0029, +0.0069] | 13/14 | 0.00024 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT ct | +0.0064 [+0.0036, +0.0096] | 13/14 | 0.00085 |
| p1 | 0.5x | ASMC nt - PID-CT nt | +0.0586 [+0.0283, +0.0959] | 14/14 | 0.00012 |
| p1 | 0.5x | ASMC ct - PID-CT ct | +0.0519 [+0.0369, +0.0691] | 14/14 | 0.00012 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT nt | +0.0022 [+0.0006, +0.0037] | 12/14 | 0.0085 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT ct | +0.0026 [+0.0004, +0.0045] | 11/14 | 0.025 |
| p1 | 0.7x | ASMC nt - PID-CT nt | +0.0452 [+0.0190, +0.0774] | 14/14 | 0.00012 |
| p1 | 0.7x | ASMC ct - PID-CT ct | +0.0470 [+0.0344, +0.0609] | 14/14 | 0.00012 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT nt | +0.0001 [-0.0035, +0.0030] | 10/14 | 0.15 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT ct | -0.0008 [-0.0042, +0.0018] | 7/14 | 0.76 |
| p1 | 1.0x | ASMC nt - PID-CT nt | +0.0279 [+0.0117, +0.0499] | 14/14 | 0.00012 |
| p1 | 1.0x | ASMC ct - PID-CT ct | +0.0441 [+0.0328, +0.0584] | 14/14 | 0.00012 |

## Paired differences, Test (8)

| tuning | p1 | comparison | mean diff [95% CI] | d>0 | Wilcoxon p |
|---|---|---|---|---|---|
| nom | 0.1x | H-inf (4-seed mean) - PID-CT nt | -0.0038 [-0.0104, +0.0021] | 3/8 | 0.31 |
| nom | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0133 [+0.0056, +0.0212] | 7/8 | 0.023 |
| nom | 0.1x | ASMC nt - PID-CT nt | +6.1463 [+0.6574, +13.3184] | 8/8 | 0.0078 |
| nom | 0.1x | ASMC ct - PID-CT ct | +0.1070 [+0.0237, +0.2552] | 8/8 | 0.0078 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT nt | -0.0035 [-0.0094, +0.0015] | 3/8 | 0.31 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0092 [+0.0039, +0.0146] | 7/8 | 0.023 |
| nom | 0.3x | ASMC nt - PID-CT nt | +0.9401 [+0.0438, +2.4507] | 8/8 | 0.0078 |
| nom | 0.3x | ASMC ct - PID-CT ct | +0.0250 [+0.0164, +0.0340] | 8/8 | 0.0078 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT nt | -0.0022 [-0.0072, +0.0018] | 4/8 | 0.95 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT ct | +0.0058 [+0.0021, +0.0096] | 7/8 | 0.039 |
| nom | 0.5x | ASMC nt - PID-CT nt | +0.0870 [+0.0347, +0.1639] | 8/8 | 0.0078 |
| nom | 0.5x | ASMC ct - PID-CT ct | +0.0233 [+0.0152, +0.0317] | 8/8 | 0.0078 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT nt | -0.0018 [-0.0056, +0.0010] | 4/8 | 0.95 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT ct | +0.0032 [-0.0001, +0.0074] | 6/8 | 0.15 |
| nom | 0.7x | ASMC nt - PID-CT nt | +0.0558 [+0.0243, +0.0952] | 8/8 | 0.0078 |
| nom | 0.7x | ASMC ct - PID-CT ct | +0.0192 [+0.0122, +0.0270] | 8/8 | 0.0078 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT nt | -0.0000 [-0.0019, +0.0016] | 5/8 | 0.64 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT ct | +0.0017 [-0.0017, +0.0070] | 3/8 | 0.95 |
| nom | 1.0x | ASMC nt - PID-CT nt | +0.0297 [+0.0094, +0.0551] | 8/8 | 0.0078 |
| nom | 1.0x | ASMC ct - PID-CT ct | +0.0274 [+0.0096, +0.0529] | 8/8 | 0.0078 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT nt | +0.0068 [+0.0031, +0.0107] | 7/8 | 0.023 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0097 [+0.0041, +0.0152] | 7/8 | 0.023 |
| p1 | 0.1x | ASMC nt - PID-CT nt | +0.9294 [+0.0414, +2.2150] | 8/8 | 0.0078 |
| p1 | 0.1x | ASMC ct - PID-CT ct | +0.1418 [+0.0530, +0.3048] | 8/8 | 0.0078 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT nt | +0.0043 [+0.0016, +0.0073] | 7/8 | 0.023 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0059 [+0.0020, +0.0098] | 7/8 | 0.023 |
| p1 | 0.3x | ASMC nt - PID-CT nt | +0.0500 [+0.0244, +0.0798] | 8/8 | 0.0078 |
| p1 | 0.3x | ASMC ct - PID-CT ct | +0.0544 [+0.0408, +0.0669] | 8/8 | 0.0078 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT nt | +0.0025 [+0.0003, +0.0050] | 5/8 | 0.2 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT ct | +0.0024 [-0.0003, +0.0051] | 5/8 | 0.25 |
| p1 | 0.5x | ASMC nt - PID-CT nt | +0.0483 [+0.0274, +0.0701] | 8/8 | 0.0078 |
| p1 | 0.5x | ASMC ct - PID-CT ct | +0.0591 [+0.0504, +0.0677] | 8/8 | 0.0078 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT nt | +0.0011 [-0.0008, +0.0035] | 5/8 | 0.46 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT ct | +0.0000 [-0.0023, +0.0026] | 3/8 | 0.74 |
| p1 | 0.7x | ASMC nt - PID-CT nt | +0.0467 [+0.0213, +0.0798] | 8/8 | 0.0078 |
| p1 | 0.7x | ASMC ct - PID-CT ct | +0.0593 [+0.0490, +0.0719] | 8/8 | 0.0078 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT nt | +0.0008 [-0.0010, +0.0035] | 4/8 | 1 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT ct | -0.0017 [-0.0032, +0.0001] | 1/8 | 0.15 |
| p1 | 1.0x | ASMC nt - PID-CT nt | +0.0283 [+0.0101, +0.0514] | 8/8 | 0.0078 |
| p1 | 1.0x | ASMC ct - PID-CT ct | +0.0576 [+0.0444, +0.0747] | 8/8 | 0.0078 |

## Paired differences, Test without anchor (7)

| tuning | p1 | comparison | mean diff [95% CI] | d>0 | Wilcoxon p |
|---|---|---|---|---|---|
| nom | 0.1x | H-inf (4-seed mean) - PID-CT nt | -0.0041 [-0.0116, +0.0027] | 3/7 | 0.47 |
| nom | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0139 [+0.0053, +0.0226] | 6/7 | 0.047 |
| nom | 0.1x | ASMC nt - PID-CT nt | +6.3226 [+0.0769, +14.9620] | 7/7 | 0.016 |
| nom | 0.1x | ASMC ct - PID-CT ct | +0.0351 [+0.0197, +0.0546] | 7/7 | 0.016 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT nt | -0.0036 [-0.0102, +0.0022] | 3/7 | 0.47 |
| nom | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0093 [+0.0035, +0.0154] | 6/7 | 0.047 |
| nom | 0.3x | ASMC nt - PID-CT nt | +1.0702 [+0.0478, +2.7893] | 7/7 | 0.016 |
| nom | 0.3x | ASMC ct - PID-CT ct | +0.0255 [+0.0156, +0.0359] | 7/7 | 0.016 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT nt | -0.0028 [-0.0080, +0.0017] | 3/7 | 0.69 |
| nom | 0.5x | H-inf (4-seed mean) - PID-CT ct | +0.0049 [+0.0014, +0.0087] | 6/7 | 0.078 |
| nom | 0.5x | ASMC nt - PID-CT nt | +0.0845 [+0.0287, +0.1738] | 7/7 | 0.016 |
| nom | 0.5x | ASMC ct - PID-CT ct | +0.0210 [+0.0134, +0.0295] | 7/7 | 0.016 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT nt | -0.0020 [-0.0062, +0.0012] | 4/7 | 0.94 |
| nom | 0.7x | H-inf (4-seed mean) - PID-CT ct | +0.0014 [-0.0006, +0.0036] | 5/7 | 0.3 |
| nom | 0.7x | ASMC nt - PID-CT nt | +0.0392 [+0.0177, +0.0632] | 7/7 | 0.016 |
| nom | 0.7x | ASMC ct - PID-CT ct | +0.0172 [+0.0112, +0.0256] | 7/7 | 0.016 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT nt | -0.0004 [-0.0023, +0.0012] | 4/7 | 0.94 |
| nom | 1.0x | H-inf (4-seed mean) - PID-CT ct | -0.0007 [-0.0021, +0.0010] | 2/7 | 0.47 |
| nom | 1.0x | ASMC nt - PID-CT nt | +0.0195 [+0.0074, +0.0369] | 7/7 | 0.016 |
| nom | 1.0x | ASMC ct - PID-CT ct | +0.0153 [+0.0088, +0.0244] | 7/7 | 0.016 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT nt | +0.0074 [+0.0032, +0.0117] | 6/7 | 0.047 |
| p1 | 0.1x | H-inf (4-seed mean) - PID-CT ct | +0.0103 [+0.0037, +0.0163] | 6/7 | 0.047 |
| p1 | 0.1x | ASMC nt - PID-CT nt | +0.7811 [+0.0319, +2.2503] | 7/7 | 0.016 |
| p1 | 0.1x | ASMC ct - PID-CT ct | +0.0623 [+0.0496, +0.0747] | 7/7 | 0.016 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT nt | +0.0045 [+0.0015, +0.0079] | 6/7 | 0.047 |
| p1 | 0.3x | H-inf (4-seed mean) - PID-CT ct | +0.0060 [+0.0015, +0.0104] | 6/7 | 0.047 |
| p1 | 0.3x | ASMC nt - PID-CT nt | +0.0546 [+0.0265, +0.0858] | 7/7 | 0.016 |
| p1 | 0.3x | ASMC ct - PID-CT ct | +0.0594 [+0.0487, +0.0698] | 7/7 | 0.016 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT nt | +0.0021 [-0.0002, +0.0048] | 4/7 | 0.38 |
| p1 | 0.5x | H-inf (4-seed mean) - PID-CT ct | +0.0021 [-0.0008, +0.0053] | 4/7 | 0.47 |
| p1 | 0.5x | ASMC nt - PID-CT nt | +0.0432 [+0.0225, +0.0665] | 7/7 | 0.016 |
| p1 | 0.5x | ASMC ct - PID-CT ct | +0.0570 [+0.0482, +0.0662] | 7/7 | 0.016 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT nt | +0.0003 [-0.0013, +0.0018] | 4/7 | 0.81 |
| p1 | 0.7x | H-inf (4-seed mean) - PID-CT ct | -0.0009 [-0.0028, +0.0011] | 2/7 | 0.3 |
| p1 | 0.7x | ASMC nt - PID-CT nt | +0.0327 [+0.0179, +0.0494] | 7/7 | 0.016 |
| p1 | 0.7x | ASMC ct - PID-CT ct | +0.0541 [+0.0469, +0.0623] | 7/7 | 0.016 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT nt | -0.0004 [-0.0013, +0.0005] | 3/7 | 0.58 |
| p1 | 1.0x | H-inf (4-seed mean) - PID-CT ct | -0.0024 [-0.0035, -0.0014] | 0/7 | 0.016 |
| p1 | 1.0x | ASMC nt - PID-CT nt | +0.0185 [+0.0088, +0.0328] | 7/7 | 0.016 |
| p1 | 1.0x | ASMC ct - PID-CT ct | +0.0498 [+0.0424, +0.0579] | 7/7 | 0.016 |

