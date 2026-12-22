# 05 — S3: closed-loop tipping points — `s_series/s3_closed_loop.jl`

Companion files: `run_s3.sh` (launcher), `s3_control.jl` (control experiment),
`s3_aggregate.py` ([06](06_s3_aggregate.md)).

**Purpose.** S3 flies the archived PID-CT on ND reference trajectories. It decides whether
the loop is actually in its linear regime, measures the Eker–Nikolaou incremental gain `γ̂`
on the trajectory that was really flown, and bisects along `Π_a` to find where the motion
stops being "linear-controllable".

## Plant used by the loop (lines 48–55) — an important detail

The scheduler's `friction_case = 2` does two things at once: it switches the damping to case 2,
and it switches off the Adamov coupling. The study wants **low damping with coupling kept**. The
script therefore copies the case-2 `(p1, p2)` into the case-1 slots of a copied `base` dict
(`PARAMS_RUN`) and runs `friction_case = 1`. The `@assert` on line 55 guards this.

## Controller (lines 58–72)

* The gains come from the best archived `pid_v2_ct_clean` config, at fixed λ.
* `LIM` is the four-wheel `PhysicalLimits` for this plant set, so the governor protects the
  correct wheel.
* `log_diag = true` records the governor `g` and `guard_hit` at every PID tick.
* `vcmd_clamp = (2v_nl, 2v_nl, 2v_nl/h)` widens the numerical backstop, so that it never acts
  before the governor does.

## Motion classes — `motion(class, u, ν, β, Π_a)` (line 87)

All classes use a 0.3 s rest at the start (`T_PRE`).

| Class | Reference | Π_a enters as | Windows for γ̂ |
|---|---|---|---|
| `transient` | quintic smoothstep 0 → `V0` (and `Ω0 = νV0/h`) in time `T`, then a 2.5 s hold at speed | `T = 1.875 V0/(Π_a μ g)`, the smoothstep peak acceleration equals `Π_a μ g` | `ramp` (start), `ramp_end` (if T > 2 s), `cruise` (final 2 s) |
| `reversal` | two periods of `V0 sin(2πt/T_p)` along β, plus the matching yaw | `T_p = 2πV0/(Π_a μ g)`; skipped if `T_p > 6 s` | centred on the 2nd and 3rd velocity zero crossings |
| `creep` | smoothstep to `V0 = k·v_str` in 1 s, hold 3 s, return to 0, rest | not used (Π_a = 0) | `creep` (moving), `hold` (standstill, reported separately) |

The heading reference `ψ(t)` is the analytic integral of `Ω0·s(t)` (`_SI`), so pose and
velocity references are consistent. They are converted to a world-frame `PosRef`, because the
loop tracks pose.

The closures are deliberately anonymous: named local functions in Julia are hoisted, so
branches would overwrite each other's definitions.

## A-priori gate — `prior_eta` / `util_max` (lines 136–168)

This is the S1 utilisation using the smoothstep envelope: acceleration ∝ √(1 − (2s−1)²) at
speed fraction s. A point with `η > 1` is labelled `infeasible` and not simulated.

## Closed-loop run — `run_closed_loop` (line 171)

The run uses `SchedulerMod.run_hybrid` with the oracle-clean estimator: the true state plus
calibrated clean noise, the same as in the tuning campaign. It returns the 1 kHz probe log
(state, `v_cmd`) and the governor logs.

## Run metrics and bins — `run_metrics` (line 215), `evaluate` (line 402)

The metrics are non-dimensional:
* `ev_nd`: velocity error rms over `V0`, with yaw weighted by `(h+l)`;
* `ep_nd`: peak position error over `h`.

Saturation is screened **on moving samples only**: samples where the reference speed exceeds
`min(2v_str, 0.5V0)`.
* *Why.* At standstill the linear loop chatters against the pre-sliding spring at the 200 V/s
  slew limit. Counting those samples flagged almost every run as "saturated". This chatter is
  reported separately as `rest_chatter`, and its median value is 0.85 of rest ticks: a real
  finding about the hold regime.
* `ride_{v,i,s}`: the fraction of moving samples at more than 98% of the voltage, current or
  slew limit. Slew is measured tick to tick.
* `gov_active`, `guard`: the fraction of moving PID ticks with `g < 1` or `guard_hit`. PID
  ticks are mapped to log samples proportionally (approximately).
* `etaf_peak`, `etaf_t90`: the **measured** friction utilisation `|F|/(μN)`, recomputed from
  the logged bristle states via `lugre_dyn_rates`, decimated to 100 Hz. `slip_over_vstr` is
  the peak contact slip in units of v_str.

The point is then binned:

| Bin | Rule | γ̂ computed? |
|---|---|---|
| `infeasible` | `prior_eta > 1` | no (not simulated) |
| `governed` | `gov_active` > 5%, or `guard` > 5%, or `ride` > 5% | **no**: the γ fields are written as 0, which means "not computed", not "linear" |
| `poor_track` | `ev_nd` > 5% | yes |
| `tracks` | otherwise | yes |

A point is **`linear` if and only if it is in the `tracks` bin and `γ̂ < 1`**.

## γ̂ on a window — `window_gamma` (line 353), `replay` (line 266)

This follows the archived Tier F construction, with deliberate differences that are listed
in the file header.

1. **Cut the window** from the *recorded time vector*: 2 s at the true 1 kHz log rate.
   Getting this right is the fix for the archived bug.
2. **Reconstruct the commanded wrench** `M_ff(t) = T2W · motor_torque(v_cmd, ω)`. This is
   exact, so no null-space component is lost. `M_ff(t)` is then linearly interpolated in
   recorded time.
3. **Baseline replay** `δ = 0` runs from the recorded state `x0`. It uses its own 1 kHz tick:
   the motor inverse map, then the slew limit, with counts of ticks that ride a limit. Its
   **fidelity** against the record is a sanity check, and the median fidelity was 1.3%.
4. **Probes** `δ` are velocity-error-like signals, injected *through Q*:
   `M = M_ff + Q[δ]`. Q is integrated as a first-order state per axis.
   * Probe set: random-phase multisines in three bands (0.1–3, 3–10 and 10–30 Hz) × amplitudes
     {1%, 5%, 20%} of `V0` × axes {x, y, ψ, all}; plus a step and a chirp; plus single sines at
     the `γ_lin` argmax `f*`. That makes 46 replays per window.
   * The yaw amplitude is scaled by `V0/(h+l)`.
5. **Increment of the mismatch**. Because `L Q = 1/(1+λs)` exactly,
   ```
   T(δ) − T(0) = [v_N(M_ff + Qδ) − v_N(M_ff)] − lowpass_λ[δ]
   γ̂ = max over probes ‖S(T(δ)−T(0))‖₂ / ‖Sδ‖₂,   S = diag(1, 1, h+l)
   ```
6. **Saturation screen per probe.** A probe is rejected if it rides limits on more than 2% more
   ticks than the baseline does. γ is a small-gain statement about the *unsaturated* operator.
7. **Early exit.** When bisecting, a `tracks` point stops probing as soon as `γ̂ > 1`. The answer
   is already "not linear". The control experiment uses `early = false`.

**Reading γ̂.** `γ̂ < 1` means that, along this trajectory, the linear PID-CT designed on
the no-slip model `L` is guaranteed by small gain to remain stable, and to keep its nominal
performance up to the mismatch. `γ̂` is a *lower bound* on the true incremental norm: probes
can only find gain, never prove its absence. The `f*` probes from `γ_lin` reduce that gap.

## Lines and bisection — `lines_for`, `run_line` (lines 450–479)

* **Transient**: u ∈ {0.1, 0.2, 0.3, 0.45} × 9 values of ν × 8 values of β.
* **Reversal**: u ∈ {0.1, 0.2, 0.3} × ν ∈ {0, ±0.5, ±1} × 8 values of β.
* **Creep**: k ∈ {0.5, 1, 2, 5, 10} × 8 values of β, plus ν = ±0.5 at β = 0.

The bisection evaluates `Π_a = lo`:
* if that point is not linear, the line is nonlinear from the start, and the search stops;
* otherwise it evaluates `hi = 0.95·Π_a(η=1)` from S1, and if that is linear the line is
  linear up to the envelope edge;
* otherwise it runs 4 log-bisection steps.

The `lo` value for reversals is raised so that `T_p ≤ 6 s`.

## Launch — `run_s3.sh`; control experiment — `s3_control.jl`

* `run_s3.sh <mu> <case>` starts 14 transient, 8 reversal and 2 creep single-thread processes.
  Each one writes `results/s_series/s3/<tag>/<class>_shard<k>.csv` and a log.
* `s3_control.jl` evaluates **36 fixed points** with no early exit:
  u ∈ {0.1, 0.2, 0.3} × ν ∈ {0, 0.5} × β ∈ {0, 90, 225} × Π_a ∈ {0.02, 0.1}.
  The points are identical on any plant set, which separates *plant* effects from *pipeline*
  effects.

  | Median γ̂ | base plant (μ = 0.5, case 1) | μ = 0.8, case 2 |
  |---|---|---|
  | Π_a = 0.02 | 0.64 | 1.70 |
  | Π_a = 0.10 | 0.49 | 0.85 |

  The base-plant values reproduce the archived Tier F median, so the large γ̂ comes from the
  plant set, not from the pipeline.
