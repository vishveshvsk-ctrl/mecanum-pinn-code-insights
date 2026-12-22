# 07 — Tier F fixed copy — `tierF_fixed/tierF_gamma_probe_fixed.jl`, `summarize_fixed.jl`

**Purpose.** This script re-runs the archived campaign-level `γ̂` analysis
(`nonlinearity_analysis/tierF_gamma_probe.jl`, left untouched) with its sample-rate bug fixed.
The goal is to check whether the archived conclusion still stands: "median γ̂ < 1, about 30%
of windows above 1".

## The bug

The baselines `nonlinearity_analysis/results/gamma_baseline/*.jld2` are 24 archived
campaign trajectories flown by the base plant (μ = 0.5, case 1). They are logged at
**1 kHz**, but the archived script assumed **500 Hz**. This had three consequences:

1. A "2 s" window of 1000 samples actually covered **1 s** of data, so the archived run produced
   794 windows instead of 387.
2. The recorded feedforward wrench was interpolated with `dt = 1/500`. It was therefore
   replayed **stretched 2×** in time, so the replay drove the plant with a slowed-down
   version of what the loop had really commanded.
3. The fidelity check compared the 500 Hz replay against 1 kHz record indices, so it compared
   different times. This produced 299 spurious "poor fidelity" warnings.

## The fix (marked `FIX` in the code)

| Line | Change |
|---|---|
| `load_traj`, 379–380 | `fs_log = 1/median(diff(t))`, `Wsamp = round(W_WIN·fs_log)` |
| `window_gamma`, 295 | `dt_rec = 1/traj.fs_log` for the feedforward interpolation |
| `window_gamma`, 312 | the fidelity compares the record at the replay times (`ridx`) |

Nothing else changed: the replay grid (500 Hz `saveat`), the probes, the absolute amplitudes,
the units, the screens and the controller are all the same. The only infrastructure difference
is that the script loads the `lib/` stack and writes to `results/gamma_probe_fixed/`.

## Method, in one paragraph

The method is the same γ̂ as in S3 ([05](05_s3_closed_loop.md)), with a few differences:
* the windows are consecutive 2 s blocks of each campaign trajectory;
* the probe amplitudes are absolute (1e-3 … 0.12, in m/s and rad/s mixed, as archived);
* there are 5 amplitudes;
* there are `f*` probes at 4 amplitudes.

A window is **excluded** if the baseline touches the hard voltage or current limit, or if the
baseline rides the slew limit on more than 5% of ticks. `summarize_fixed.jl` compares the
result with the archived `gamma_report.md` headline and writes `gamma_fixed_summary.md`.
For plotting, it also exports `gamma_fixed_windows.csv` with one row per window.

## Result

| | archived | fixed |
|---|---|---|
| windows | 794 | 387 |
| excluded | 13.7% | 18.3% |
| median γ̂ (in E) | 0.685 | 0.700 |
| p90 / max | 1.97 / 6.86 | 1.83 / 7.49 |
| > 1 | 30.5% | 30.7% |
| fidelity ≥ 5% | 299 | 0 |

**The headline survives the fix.** The docking-hold windows fall from 2.8–6.2 to
1.5–1.9: still above 1, but no longer extreme.

**Side note.** `coupled_vomega_anchor` and `coupled_vomega_stress` are the same run (combo 12),
so their windows are counted twice in both versions. This does not move the headline.
