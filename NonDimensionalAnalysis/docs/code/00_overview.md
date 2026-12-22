# 00 — Overview: what the code does and in which order

The study asks one question: **for which motions is a linear controller adequate on the
full mecanum plant (LuGre–Adamov contact, motor, rollers), and for which is the
nonlinearity strong enough to need a nonlinear or robust design?** The code answers it
in three stages of increasing cost, plus one fix to an archived analysis:

| Stage | File | Cost | Question it answers |
|---|---|---|---|
| S1 | `s_series/s1_utilisation.jl` | 2 s | Is the motion physically reachable, and which limit binds first (no-slip inverse dynamics)? |
| S2 | `s_series/s2_cruise_linearity.jl` | 12 s | Around a steady cruise, how far is the exact linearisation from the controller's design model? (`γ_lin`) |
| S3 | `s_series/s3_closed_loop.jl` (+ `run_s3.sh`, `s3_aggregate.py`, `s3_control.jl`) | ≈1.3 h on 24 cores | Flying the archived PID-CT on real ND trajectories, where does `γ̂` cross 1 (tipping point)? |
| Tier F fix | `tierF_fixed/tierF_gamma_probe_fixed.jl` (+ `summarize_fixed.jl`) | 67 min | Does the archived campaign's `γ̂` headline survive the sample-rate fix? |

Shared infrastructure, all copies of archived files (originals untouched):

| File | Doc | Role |
|---|---|---|
| `lib/tune_controller.jl` | [02](02_controller.md) | Loads `run_one.jl` (contact law, `PlatformParams`) and the `hybrid_ctrl/` stack (plant, mixer, scheduler) |
| `lib/tune_controller_v2.jl` | [02](02_controller.md) | Adds `hybrid_ctrl_v2` controllers and `build_controller_v2` |
| `lib/controllers_v2.jl` | [02](02_controller.md) | `PhysicalLimits`, friction-circle governor (`vcmd_limits`, new four-wheel gate), IMC PID-CT |
| `../hybrid_ctrl/plant.jl`, `../run_one.jl` (archived, read-only) | [01](01_plant.md) | Voltage-input 30-state plant, motor map, LuGre–Adamov rates |

## Dependency graph

```
run_one.jl  (PlatformParams, LuGreParams, lugre_dyn_rates, sawtooth_approx)
   └── hybrid_ctrl/{plant,mixer,scheduler,...}.jl   (PlantMod.plant_rhs!, motor maps, run_hybrid)
         └── lib/tune_controller.jl  ──>  lib/tune_controller_v2.jl  ──>  lib/controllers_v2.jl
                                                 │
        ┌────────────────────────────────────────┼─────────────────────────────┐
  s1_utilisation.jl                   s2_cruise_linearity.jl     tierF_fixed/tierF_gamma_probe_fixed.jl
  (writes s1_<tag>_edges.csv) ──read──>   │ (lin_AB, gamma_lin, consts)
                                          └── included by s3_closed_loop.jl ── included by s3_control.jl
                                                         │ shards (run_s3.sh)
                                                         └──> s3_aggregate.py ──> s3_report.md
```

## The non-dimensional motion coordinates used everywhere

| Symbol | Definition | Code |
|---|---|---|
| `u` | `V0 / v_nl`, `v_nl = R·V_max/(K_b G) = 1.386 m/s` (no-load rim speed) | `VNL` |
| `ν` | `h Ω0 / V0` (rotation share; signed) | `nu`, `NUS` |
| `Π_a` | `a / (μ g)` (acceleration demand as a fraction of grip) | `Pia`, `PIAS` |
| `β` | translation direction in the body frame | `beta_deg` |
| `k` (creep only) | `V0 / v_str`, `v_str = 0.01 m/s` (Stribeck velocity) | `u` re-used in the creep class |

Physical motion from ND: `V0 = u v_nl`, `Ω0 = ν V0/h`, `a = Π_a μ g` along β, `α = ν a/h`.

## The plant set (outer loop) used so far

`--mu 0.8 --case 2 --com 1.0`: grippy floor, **lowest viscous damping** (friction case 2:
`p1 = 0.011`, `p2 = 5.78e-4`), base COM offset. The base campaign plant
(`μ = 0.5`, case 1) was used as a control.

## How to run (from `NonDimensionalAnalysis/`)

```bash
export MECANUM_JULIA_PROJECT=$PWD          # lean env; archived scripts would activate the repo root env
JL=~/.juliaup/bin/julia
$JL --project=. -t 24 $PWD/s_series/s1_utilisation.jl --mu 0.8 --case 2      # absolute path: main guard
$JL --project=. -t 24 $PWD/s_series/s2_cruise_linearity.jl --mu 0.8 --case 2
s_series/run_s3.sh 0.8 2                                                    # 24 single-thread processes
python3 s_series/s3_aggregate.py results/s_series/s3/mu0.80_case2_com1.0
$JL --project=. -t 24 $PWD/tierF_fixed/tierF_gamma_probe_fixed.jl && $JL --project=. tierF_fixed/summarize_fixed.jl
```

Two gotchas, both structural:
1. **Absolute script paths.** The scripts `cd` to the repo root before the
   `abspath(PROGRAM_FILE) == @__FILE__` main guard; a relative path makes the guard false and
   the script silently does nothing.
2. **Processes, not threads, for S3.** The closed-loop stack keeps global state
   (`Profiles.CURRENT_REF`, `SchedulerMod.ESTIMATOR_PROBE_LOG`), so concurrent runs in one
   process would read each other's reference. S1/S2/Tier F are pure functions and thread fine.
