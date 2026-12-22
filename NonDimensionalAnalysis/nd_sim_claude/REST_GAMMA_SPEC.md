# Rest-window gamma-hat protocol (spec for future runs)

Status: **implemented and run once** (`campaign/rest_campaign.jl`, `campaign/run_rest.sh`, `src/gamma.jl: gamma_hat_rest_nd`; results in `results/m_series_claude/rest/`). The first M-series campaign (`results/m_series_claude/`,
run 2026-12-02) used the motion protocol everywhere. This file says what changes for rest windows.
The same text is in `plan.tex` (paragraph "Rest windows" in the Gamma section).

## Why rest needs its own protocol (M-series evidence, 5 plant sets, 2450 windows)

| | rest (80) | motion (2370) |
|---|---|---|
| gamma-hat median / p90 | 2.63 / 5.2 | 0.69 / 2.7 |
| share with gamma-hat > 1 | 86% | 31.5% |
| median gamma_lin | 1.59 | 1.20 |
| median fid | 0.70 | 0.008 |
| peak contact slip / v_str | 0.03 (max 0.11) | 1.3 (62% of windows above 1) |

- All 80 rest windows come from `coupled_vomega` (phase label `rest`). No other family has a rest phase.
- `fid` = rms(V0r - vrec) / rms(vrec): it diverges when the platform barely moves, so at rest it measures noise.
- Probe amplitudes are fractions of V0w*, which at rest is just the 0.05 m/s floor, so the probe scale is arbitrary.
- `stick_frac` does NOT identify rest. It is the fraction of samples where the slowest of the four wheels has
  slip < v_str, so it is about 1 in every window. Use `slip_peak_over_vstr` (fastest wheel) for stick/slide.

## Protocol

1. **Classification.** Rest window = peak reference speed `V0w*` at the floor (0.05 m/s / V). Everything else is
   motion. Every table reports the two classes separately, never pooled.
2. **Probe scale.** Amplitude = fraction of `v_str` (ND `p.v_hat`), applied as body speed (at rest this is the
   contact slip speed to first order), not a fraction of `V0w*`.
3. **Amplitude sweep.** a/v_str in {0.01, 0.03, 0.1, 0.3, 1} over the same probe set (multisine on axes
   [1],[2],[3],[1,2,3]; step; chirp). Output gamma-hat(a) per window and the sup over a. Dependence on a is the
   pre-sliding (hysteresis) signature.
4. **Fit metric.** For rest windows replace `fid` with the absolute error
   rms(V_replay - V_rec) / v_str.
5. **Linear reference.** Report gamma-hat / gamma_lin beside gamma-hat. M-series medians: rest about 1.65,
   motion about 0.57 (ratio of medians, not per-window).
6. **Rejections.** Log which probes are rejected at rest and why. M-series: 5-6 of 46 per rest window versus 10
   in motion.
7. **Coverage.** Add 1.5 s of standstill before the motion (cold start; identical for every spec, so scored once per COM) and 1.5 s after it **where the reference ends at rest** (`ends_at_rest`). The ellipse families (crab_circle, crab_ellipse, tangent_ellipse) end mid-lap and get no trailing rest; they would need a stop ramp, which would change the family. Trailing rest is the informative one, because the bristles carry residual deflection from the motion.

## Motion-window cautions from the same campaign (apply to analysis, not to the probe)

- Peak wheel slip of about 0.5-1 x v_str has the highest gamma-hat (median 1.13, 53% above 1); slip below 0.5
  gives 0.47, above 2 gives 0.67. The peak is a per-window statistic and the octagon dominates that band.
- gamma-hat rises with window length even inside a family (octagon 0.75 / 0.90 / 1.02 for short / mid / long;
  spin_creep 0.42 to 0.99). Report against a fixed window length or by phase.
- Octagon diagonal headings (45, 135, 225, 315 deg) have gamma-hat > 1 (2 to 4.5); axis headings are below 1.
- gamma-hat > 1 does not coincide with worse tracking: median `ev_nd` is about 0.004 in every gamma-hat band.

## First rest run (2026-12-02): 115 trailing + 5 cold-start windows

Octagon 30, coupled_vomega 80, spin_creep 5 trailing windows; no ellipse rest. Probe set per window: 90 (5 amplitudes x 14 + 4 guided sines each).

- Trailing rest gamma-hat (sup over amplitude): median 0.94, 25-75% 0.84-1.10, 36% / 47% / 40% above 1 for coupled / octagon / spin_creep. A few octagon_H windows reach 4-44 (oct_u45_H on w4: 44).
- It falls with amplitude: share above 1 is 30% at 0.01 v_str, 25% at 0.03, 24% at 0.1, 14% at 0.3, 4% at 1.0. The sup is at the smallest amplitude in 49 of 115 windows.
- Absolute fit error median 0.000-0.005 v_str (old fid: 0.03-0.2 here). The old fid was noise.
- Rejections: 6 probes of 90 in every window, all by the slew-limit count (684 total; no voltage or current). Which 6 is not yet identified.
- Cold start (zero reference, zero bristle state): gamma-hat 0.939 on every COM, gamma_lin 1.000, slip 0: the plant is linear there. It says nothing about rest after motion.
- Trailing gamma-hat correlates with the friction utilisation left in the window (Spearman 0.63 with `etaf_peak`), 0.33 with peak slip. Association only.
- The earlier coupled_vomega rest median of 2.6 does not reproduce: those windows started right after the ramp-down (peak slip 0.03 v_str); the new trailing windows start after the whole original rest phase (peak slip 0.001) and give 0.94. So much of the 2.6 was a settling transient inside the 'rest' window, not steady rest. The comparison is across different windows, not the same window re-scored.
- Legacy (V0 floor) protocol on the same windows: median 0.88 vs 0.94 for the new one, so the protocol change moves the median little; it matters for the amplitude dependence and for fit quality.

## Implementation notes (for whoever writes the code)

- Probe amplitude is a field of `Probe` in `src/gamma.jl` (currently 0.01/0.05/0.2 of V0w* for multisines,
  0.05 for step and chirp). The rest mode needs `v_str`-relative amplitudes and a `class` argument to
  `gamma_hat_nd`.
- `fid` is computed in `gamma_hat_nd`; add the absolute metric alongside it rather than replacing it, so
  motion output is unchanged.
- Rest windows are tiled by `campaign/windows.jl`; new hold phases need entries in `campaign/specs.jl` and a
  re-calibration check, since the hold changes `T_total`.
- Re-running only the rest windows is cheap; the motion windows from the first campaign stay valid.
