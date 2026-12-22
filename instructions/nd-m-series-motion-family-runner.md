# ND-native simulator, PID-CT probe and M-series campaign

> **Generated:** 2026-12-01 (restructured: ND rewrite of plant and controller)
> **Stack:** Julia 1.12 with the folder-local env `NonDimensionalAnalysis/Project.toml` (OrdinaryDiffEq, DiffEqCallbacks, StaticArrays, ForwardDiff, JSON, TOML, Serialization); Python 3 with pandas (aggregation only)
> **Scope:** Standalone ND simulation code base (plant, controller, γ̂ probe, trajectories) → validation against the legacy code → M-series campaign (205 closed-loop runs). No ML.

## 1. Overview
Build a **new, standalone, non-dimensional (ND) simulation code base** in
`NonDimensionalAnalysis/nd_sim/`. It contains:
- the full LuGre–Adamov mecanum plant, written directly in the ND equations of `nd_analysis.tex`, with the two known modelling quirks fixed;
- the PID-CT cascade (the linear probe controller), rewritten in ND form;
- the γ̂ incremental-gain probe, in ND form;
- the five motion families, generated from ND knobs.

It is then used to run the stage-1 **M-series**: 41 trajectories × 5 COM offsets = 205 closed-loop runs, at **μ = 0.5, friction case 2 (low viscous damping), Adamov coupling on**. Each run is cut into labelled windows, and each window gets ND descriptors, utilisation and stick indicators, bins, and γ̂.

The legacy code (`run_one.jl`, `hybrid_ctrl/`, `NonDimensionalAnalysis/lib/`, `s_series/`) is touched **only** by the validation scripts. Their job is to prove that the ND code with the quirk fixes switched **off** reproduces the legacy code exactly. The campaign then runs with the fixes **on**.

Contract: base parameters in `nd_sim/data/base.toml` + campaign config → per-window and per-run CSV tables, plus decimated raw trajectories (gitignored).

## 2. Architecture Pattern
**Layered ND simulation library + validation harness + batch campaign.**
- **`NDParams`** is the single source of truth: every coefficient the equations use, built once per plant set from the dimensional base values and the reference scales.
- The **plant**, **controller**, **γ̂ probe** and **trajectories** depend only on `NDParams` and the ND state.
- **Validation** is a separate layer. It is the only code allowed to load the legacy code, and it runs in "legacy mode" (quirk fixes off).
- The **campaign** is a sharded, embarrassingly parallel batch over (COM set, trajectory). Shards are separate OS processes.

This keeps the ND formulation testable as a unit (P4 similarity becomes a property of `NDParams`), and keeps the legacy dependency out of production code.

## 3. Technology Constraints
- **Julia:** 1.12, `julia --project=NonDimensionalAnalysis -t 1`. Any package in the folder-local env may be used. Don't add packages without asking.
- **Python:** pandas, for aggregation only.
- **Parallelism:** ≤ 28 concurrent single-threaded processes (32 cores, ~110 GB free RAM). The user authorised exceeding the repo's 8-thread rule for this campaign.
- **Disk:** ~22 GB free. Raw dumps ≤ 1 GB in total, at 100 Hz. Abort the launch if < 5 GB is free.
- **Standalone rule:**
  - **Production code** (`nd_sim/src/`, `nd_sim/campaign/`) may `include` or read only files inside `nd_sim/`, plus Julia packages.
  - It must not touch `run_one.jl`, `profiles.jl`, `datastore.jl`, `hybrid_ctrl*/`, `NonDimensionalAnalysis/lib/`, `s_series/`, `tierF_fixed/` or `trajectory_files_run_*`.
  - Numeric inputs that come from those places are copied **once** into `nd_sim/data/` with a provenance note: the base parameters → `base.toml`; the archived PID tuning → `pid_tuning.json`, kept as dimensional λ values and converted to ND in code.
  - **Validation code** (`nd_sim/validation/`) is the only place allowed to `include` legacy code and read archived results.
- **Do not modify any legacy file.** Do not write under `data/`. Add `NonDimensionalAnalysis/results/m_series/raw/` to `.gitignore`.

## 4. Component Breakdown

### Phase ND-0: plant

### `nd_sim/data/base.toml`, `pid_tuning.json`, `PROVENANCE.md`
- **Type:** data files
- **Responsibility:** Frozen dimensional inputs.
  - `base.toml` is a copy of `trajectory_files_run_0p5_main/base.toml` plus the LuGre, motor and roller constants. The legacy code hard-codes those last three in `LuGreParams()`, `MotorParams()` and `PlatformParams`; copy their values, don't import them.
  - `pid_tuning.json` holds λ_x, λ_y, λ_ψ, N and the feedforward flag. Take them from the lowest-score `hybrid_ctrl_v2/runs_pid_v3/seed*/pid_v2_ct_clean/best_config.json`, chosen the same way S3 `PID_GAINS` does, and record the seed.
  - `PROVENANCE.md` lists every value with its source file and line, the git commit, and the date.

### `NDParams` (struct, `src/params.jl`)
- **Type:** immutable struct plus a constructor
- **Responsibility:** All ND coefficients of one plant set.
- **Built from:** `base.toml`, μ, the friction case, and the absolute COM (aX, aY). Is is updated by the parallel-axis theorem with I_G fixed.
- **Reference scales:**
  - time `t_x = m̃R²/(4p₁)` (m̃ = m_s(1+4ĵ_w));
  - velocity `V_ref = μ g t_x`;
  - yaw rate `Ω_ref = V_ref/h`;
  - wheel speed `V_ref/R`; roller and contact spin `V_ref/r_r`;
  - force `m_s g`; torques `m_s g R` (wheel), `m_s g r_r` (roller), `m_s g (h+l)` (yaw);
  - length `h`;
  - bristle deflection `μ/σ₀` (translational) and `μ/(χσ₀ₛ)` (spin);
  - voltage `V_max`.

  t_x does **not** depend on the COM. For one friction case, all 5 COM sets share t_x and V_ref.
- **Fields:**
  - the `nd_analysis.tex` constants r_m, Λ, ι (COM-dependent), ι_aug, ĵ_w, ĵ_r, ρ, ρ_a, κ_χ, κ_σ, r_s, ζ_b, ζ_bs, χ̂, ε_X, ε_Y, τ̂_V, τ̂_i, τ̂_f, q;
  - the time-scale ratios t_y/t_x and t_ψ/t_x;
  - the coefficients as evaluated at V_ref: Π_t (= 1), β₁ (= (1+4ĵ_w)/4), β₂, β_m, Π_b, v̂ = v_str/V_ref, ω̂_b, ε_reg/V_ref, the slew ratio V̇_max·t_x/V_max, and the kinematic group μ g t_x²/h;
  - the static N_i\*;
  - the wheel geometry: δ_i, sign pattern s_x and s_y, n_r;
  - the flags `fix_roller_sign::Bool` and `fix_yaw_arm::Bool`;
  - the dimensional scales, kept only for converting outputs back.
- **Plant sets for the campaign:** μ = 0.5, case 2. The 5 COM sets (aX, aY in m):

  | Label | aX | aY |
  |---|---|---|
  | `c0` | 0 | 0 |
  | `w1` | +0.0772 | +0.0493 |
  | `w2` | +0.0772 | −0.0493 |
  | `w3` | −0.0772 | +0.0493 |
  | `w4` | −0.0772 | −0.0493 |

  The `w*` sets are 3× the as-built magnitude toward the wheel corners.

### `plant_rhs_nd!` (function, `src/plant.jl`)
- **Type:** in-place ODE right-hand side
- **Responsibility:** The ND derivative of the 30-state ND vector. The state layout mirrors the legacy order, so validation can map index by index:
  - body V\*_x, V\*_y, ψ̇\*;
  - ψ;
  - wheel angles θ_i;
  - wheel speeds ω\*_i;
  - roller speeds γ̇\*_i;
  - position x\*, y\* (world, in units of h);
  - bristles ẑ_x,i, ẑ_y,i, ẑ_s,i.

  The derivative is taken with respect to t\* = t/t_x.
- **Equations:** `nd_analysis.tex` §§2–8, with every coefficient taken from `NDParams`:
  - body force and yaw balances (with the COM terms);
  - wheel torque balance with the ND motor map (voltage input, back-EMF, current clamp, τ̂_f sign term);
  - roller balance with the Â/B̂/Ĉ levers on the sawtooth contact angle;
  - bristle rates with the Adamov sliding speeds and Stribeck shape;
  - friction laws with micro-damping;
  - contact-slip kinematics.
- **Must replicate from the legacy code, even though not documented in the tex:**
  - the smooth sawtooth approximation;
  - the ε_reg regularisation;
  - the f_sl form;
  - static normal loads (no load transfer);
  - Adamov coupling on.

  Write each in a comment as an ND expression, with the legacy line it reproduces.
- **Quirk fixes (both behind `NDParams` flags):**
  - `fix_roller_sign`: the roller equation uses **+Ĉ·M_z** (virtual-power consistent with ω_z). Legacy uses −Ĉ·M_z.
  - `fix_yaw_arm`: the body yaw moment uses the arm **p_y + DY**, consistent with the contact velocity. Legacy uses p_y.
- **Inputs:** `du, u` (ND state, 30), `p::NDPlantInput` (NDParams plus the current ND wheel voltages V\*_i ∈ [−1, 1]), `t*`.
- **Outputs:** `du`, written in place.

### `inverse_util_nd` (function, `src/inverse.jl`)
- **Type:** pure function
- **Responsibility:** No-slip rigid inverse dynamics. From the ND body velocity and acceleration (V\*, ψ̇\*, dV\*/dt\*, ψ̈\*), compute the per-wheel friction, voltage and current utilisations, and their maximum η.
- **Used by:** calibration, the a-priori features, and the governor.
- It is the ND form of S3 `util_max` (four-wheel, COM-dependent N_i, drag-relocation terms).

### Phase ND-1: controller and γ̂

### `PIDCT_ND` (struct + `step!`, `src/controller.jl`)
- **Type:** mutable controller state plus a step function
- **Responsibility:** The archived PID-CT cascade in ND form, built on the ND design model.
- **Stages:**
  - **pose outer loop:** K_p,pos = 1/(N·λ\*_k), with λ\*_k = λ_k/t_x;
  - **four-wheel friction-circle governor:** scales only the correction so the binding wheel stays at ≤ 0.9 μN\*_i; logs g and guard_hit;
  - **inner IMC-PI** with the computed-torque feedforward M_eq: K_p = m\*_eff,k/λ\*_k, K_i = d\*_eff,k/λ\*_k, and a bounded integral;
  - **mixer:** wrench → wheel torque → ND voltage through the inverse motor map, with the slew limit and the voltage/current clamps.
- The design model, m\*_eff and d\*_eff, comes from `NDParams` for the set's own case-2 damping. λ is kept at the archived seconds values (converted to λ/t_x), so the IMC pole cancellation K_i/K_p = 1/t_k still holds.
- **Rates:** the controller and mixer update rates match the legacy scheduler, expressed as Δt\* = Δt/t_x.
- **Inputs:** the ND oracle state and the ND reference sample (pose, body velocity, acceleration feedforward).
- **Outputs:** V\* (4); a diagnostics record (g, guard_hit, the commanded body velocity, the integrator state).
- **Legacy sources to port the logic from** (not to include): `NonDimensionalAnalysis/lib/controllers_v2.jl` (`pose_outer_loop_v2`, the four-wheel `vcmd_limits`, `imc_gains`, the PID v2 inner loop) and `hybrid_ctrl/mixer.jl`.

### `simulate_nd` (function, `src/sim.jl`)
- **Type:** function
- **Responsibility:** Closed-loop simulation. The ODE solve uses `plant_rhs_nd!` with a periodic callback at the mixer rate. The callback runs the oracle (the ND state), `PIDCT_ND.step!` at its own rate, then the mixer and slew, and logs samples. The plant stays stiff, so use FBDF.
- **Tolerances:** per-state absolute tolerances in ND units. Translational states are O(1e-4–1e-1); creep and pre-sliding states are O(1e-5). Bristle tolerances are set relative to ẑ ≈ 1.
- **Inputs:** `NDParams`, an `NDRef`, the run length T\*, and the log rate.
- **Outputs:** a `RunRecord` with t\*, state[30, n], V\*[4, n], and the controller diagnostics.

### `gamma_hat_nd` (function, `src/gamma.jl`)
- **Type:** function
- **Responsibility:** The Eker–Nikolaou incremental gain on one window, in ND form. It is S3's construction:
  1. replay the window's recorded wrench feedforward from the recorded initial state, both with no probe and with each probe δ through Q;
  2. compute T(δ) − T(0) − L·Q·δ;
  3. γ̂ = sup over probes of the norm ratio.
- **ND conventions:**
  - axes compared as velocities, with yaw as (h+l)·ψ̇;
  - probe amplitudes as fractions of the window's V0w\* (floored at 0.05 m/s / V_ref);
  - probe frequencies in units of 1/t_x;
  - the same probe families and seeds as S3 (multisine at 3 bands × 3 amplitudes × 4 axis sets, step, chirp, plus γ_lin-guided sines at f\*);
  - the same actuator-riding rejection rule;
  - **no early exit**.
- **Also returns:** `γ_lin` (the local-Jacobian bound, ND form of S2 `gamma_lin`) and the replay fidelity.

### Phase ND-2: trajectories and campaign

### `NDRef` (struct, `src/refs.jl`) and the five family generators
- **Type:** struct plus generator functions
- **Responsibility:** ND references, generated directly from ND knobs: body-frame V\*, ψ̇\*, their t\*-derivatives, ψ, and world position (in units of h). Rotation-consistent: ψ̇\* is the derivative of ψ.
- **Family math:** port from `profiles.jl` (`build_octagon`, `build_ellipse` in fixed and tangent mode, `build_coupled_vomega` in ramp/ramp mode, `build_spin_creep`). Port the math, never include the file. Speeds are given as u = V/v_nl and converted to V\* inside the generator.
- **Ellipse:** generated in world position; body velocity by rotating through ψ. Accelerations are analytic (ForwardDiff is allowed), not finite differences.

### `trajectory_specs()` (function, `campaign/specs.jl`)
- **Responsibility:** The 41 uncalibrated specs. Demand-level targets: peak a-priori η = 0.30 (L), 0.55 (M), 0.80 (H).

  | Family | Fixed | Varied | Knob, range | # |
  |---|---|---|---|---|
  | Octagon | 8 legs, θ0 0°, accel_frac 0.25, dwell_frac 0.10, 2 wiggle waves, heading fixed; wiggle amplitude 0.3·cruise | u ∈ {0.20, 0.45} × L, M, H | leg period T_period, [6, 30] s (as t\*), decreasing | 6 |
  | Crab circle | heading fixed, a = 0.20 m (0.85 h), ratio 1, 2 laps, 3 s warm-up | L, M, H | orbit rate φ̇, [0.2, 15] rad/s (as φ̇·t_x), increasing | 3 |
  | Crab ellipse | a = 0.40 m, ratio 0.5 | orientation Δ ∈ {0, 45, 90, 135}° × M, H | φ̇, same range | 8 |
  | Tangent ellipse | tangent heading, a = 0.50 m, ratio 0.5, 2 laps | traversal ± × L, M, H | \|φ̇\|, same range | 6 |
  | coupled_vomega | ramp/ramp bump: t0 1, tu 2, th 3, td 2, total 9.5 s; Ω_peak = ν·V_peak/h | δ ∈ 0:45:315 × ν ∈ {0.5, 1.5}, at H | V_peak, [0.02, 1.3] m/s, increasing | 16 |
  | spin_creep | T_pre 1.5, tu 1, th 2, td 1, dwell 1; yaw pulses Y·[1/3, −1/3, 2/3, −2/3, 1, −1] | v_creep ∈ {0, 0.05} m/s, at H | Y, [0.1, 20] rad/s, increasing | 2 |

  All times and rates are converted to t\* units with the campaign t_x.

### `calibrate` (function, `campaign/calibrate.jl`)
- **Responsibility:** Log-bisection of each knob so that the maximum over the 5 COM sets of max over t\* of η_prior equals the target. Use `inverse_util_nd` sampled at Δt\* = 0.01 s / t_x. If the target can't be reached inside the range, clamp to the bound and set `calib_status` to `floor` or `cap`.
- **Output:** `results/m_series/m_plan.json`, with 41 entries: `id, family, level, target, knobs (ND and dimensional), calib_status, eta_prior_by_com, T_total*, n_windows`.

### `windows_for` (function, `campaign/windows.jl`)
- **Responsibility:** Labelled windows `(t0*, W*, label)`. W is clipped to [0.5, 2.0] s, expressed in t\* units. A phase shorter than 0.5 s gets a 0.5 s window centred on it.
  - **Octagon:** per leg, `up_k` / `cruise_k` / `down_k`, giving 24 windows labelled with the leg heading.
  - **Ellipses:** `warmup` plus the four quarters `q1`–`q4` of lap 2 (lap boundaries found from the orbit angle φ).
  - **coupled_vomega:** `up`, `hold`, `down`, `rest` (rest is a standstill window, outside the decision).
  - **spin_creep:** per pulse, `up_k` / `hold_k` / `down_k`, giving 18 windows labelled with the signed amplitude.

### `window_metrics` (function, `campaign/metrics.jl`)
- **Responsibility:** One window's descriptor row (columns in §6).
- **Bin:**
  - `governed` if governor-active, guard or actuator-riding is > 5% of the window;
  - otherwise `poor_track` if the velocity error rms / V0w > 5%;
  - otherwise `tracks`.

  γ̂ is computed for every window, whatever its bin.

### `run_campaign.jl`, `run_m.sh`, `m_aggregate.py`
- **`run_campaign.jl`:** one process per (COM label, shard). CLI: `--com c0|w1..w4 --shard k --nshards n [--ids …] [--smoke]`. For each trajectory: build the ref, simulate, compute the run metrics, compute metrics and γ̂ per window, flush each CSV row, write the raw dump, free memory.
- **`run_m.sh`:** 5 COM × NSH shards (default 5). Order work by estimated cost in a snake pattern. `SMOKE=1` runs 5 ids (one per family) on `c0`.
- **`m_aggregate.py`:** concatenates the shards into `m_windows.csv` / `m_runs.csv`, adds log10 columns for the groups and a `decision_window` flag, and writes `m_summary.md` (bin counts, γ̂ median/p90 per family × COM, timing).

### Validation layer (`nd_sim/validation/`, the only code that loads legacy code)
- **`v_a_rhs.jl`:** at 1000 random physical states and voltages, at μ = 0.5, case 2, as-built COM, plus 2 other COM sets, with both quirk flags **off**: the ND RHS, converted back to physical units, equals legacy `PlantMod.plant_rhs!` to a relative error ≤ 1e-10 per component. With each flag **on**, only the expected rows change.
- **`v_b_openloop.jl`:** one 10 s open-loop run with legacy-mode flags, using a multisine voltage set with a slew-limited ramp. The ND trajectory, unscaled, matches the legacy solve to within the solver tolerance (relative 1e-6 on body velocity, 1e-4 on bristles).
- **`v_c_closedloop.jl`:** one S3 transient point, legacy-mode flags, at the as-built COM and **μ = 0.5, case 1** (the archived S3 base-plant set). `ev_nd` and γ̂ match the corresponding row of `results/s_series/s3/mu0.50_case1_com1.0/` to 1e-6. Then the same point at μ = 0.5, case 2, flags on, run to confirm completion (no target value).
- **`v_d_similarity.jl`:** P4 by construction. Two dimensionally different plant sets with identical `NDParams` (scale the robot geometrically, and scale V₀, T and μ together) give identical ND trajectories to the solver tolerance.

## 5. File & Directory Structure
```
NonDimensionalAnalysis/
├── nd_sim/                        # STANDALONE ND code base (production code reads only inside nd_sim/)
│   ├── data/
│   │   ├── base.toml              # frozen dimensional inputs (platform, LuGre, motor, roller)
│   │   ├── pid_tuning.json        # archived λ_x, λ_y, λ_ψ, N, feedforward flag (+ seed)
│   │   └── PROVENANCE.md          # value → source file/line, commit, date
│   ├── src/
│   │   ├── NDSim.jl               # module root: includes the files below, exports the API
│   │   ├── params.jl              # NDParams, reference scales, COM/parallel-axis, quirk flags
│   │   ├── plant.jl               # plant_rhs_nd! (30-state ND plant), ND motor map
│   │   ├── inverse.jl             # inverse_util_nd (a-priori η)
│   │   ├── controller.jl          # PIDCT_ND: pose loop, 4-wheel governor, IMC-PI + CT FF, mixer/slew
│   │   ├── sim.jl                 # simulate_nd, RunRecord
│   │   ├── gamma.jl               # gamma_hat_nd, gamma_lin_nd, probes, replay
│   │   └── refs.jl                # NDRef + 5 family generators
│   ├── validation/                # ONLY place allowed to include legacy code / read archived results
│   │   ├── v_a_rhs.jl  v_b_openloop.jl  v_c_closedloop.jl  v_d_similarity.jl
│   │   └── VALIDATION.md          # results table of the four checks
│   └── campaign/
│       ├── specs.jl  calibrate.jl  windows.jl  metrics.jl
│       ├── run_campaign.jl  run_m.sh  m_aggregate.py
└── results/m_series/
    ├── m_plan.json  m_windows.csv  m_runs.csv  m_summary.md
    ├── <com>/windows_shard<k>.csv  runs_shard<k>.csv  logs/
    └── raw/<com>/<id>.jls          # gitignored
```

## 6. Key Interfaces

```julia
# src/params.jl
struct NDParams
    # reference scales (dimensional, for unscaling only): t_x, V_ref, Omega_ref, F_ref, h, ...
    # ND constants and coefficients: see §4; quirk flags fix_roller_sign, fix_yaw_arm
end

function NDParams(base::Dict{String,Any}; mu::Float64, friction_case::Int,
                  aX::Float64, aY::Float64, fix_roller_sign::Bool = true,
                  fix_yaw_arm::Bool = true)::NDParams
    """Build all ND coefficients for one plant set. Is via parallel axis (I_G fixed).
    t_x, V_ref independent of (aX, aY)."""
    ...
end

function to_physical_state(p::NDParams, xs::AbstractVector)::Vector{Float64}
    """ND state (30) -> legacy physical state (30), same ordering. Used by validation and raw dumps."""
    ...
end
function to_nd_state(p::NDParams, x::AbstractVector)::Vector{Float64}
    """Inverse of to_physical_state."""
    ...
end

# src/plant.jl
function plant_rhs_nd!(du::AbstractVector, u::AbstractVector, inp, tstar::Float64)::Nothing
    """d(state)/dt* for the ND plant. inp carries NDParams and current ND wheel voltages V*[4]."""
    ...
end

# src/inverse.jl
function inverse_util_nd(p::NDParams, v::SVector{3,Float64}, a::SVector{3,Float64})::NamedTuple
    """No-slip inverse dynamics. v=(V*x,V*y,psidot*), a=d/dt* of v (body components).
    Returns (eta, eta_f::SVector{4}, eta_V::SVector{4}, eta_I::SVector{4}, binding_wheel, mechanism)."""
    ...
end

# src/controller.jl
function PIDCT_ND(p::NDParams, tuning::Dict{String,Any})
    """Construct controller state: lambda* = lambda/t_x per axis, gains from ND design model."""
    ...
end
function step!(c, p::NDParams, xstar::AbstractVector, ref_sample::NamedTuple, tstar::Float64)::NamedTuple
    """One controller update. Returns (Vstar::SVector{4}, g::Float64, guard::Bool, vcmd::SVector{3})."""
    ...
end

# src/sim.jl
function simulate_nd(p::NDParams, ref, Tstar::Float64; log_rate_hz::Float64 = 1000.0,
                     controller = nothing, Vstar_open = nothing)::NamedTuple
    """Closed loop (controller) or open loop (Vstar_open::Function t*->SVector{4}).
    Returns RunRecord (t*, state[30,n], Vstar[4,n], diag)."""
    ...
end

# src/gamma.jl
function gamma_hat_nd(p::NDParams, rec, t0star::Float64, Wstar::Float64, V0w_star::Float64)::NamedTuple
    """Full (no early exit) incremental gain on one window. Returns (ghat, glin, fid, nrej, nprobe)."""
    ...
end

# src/refs.jl
function make_ref(family::Symbol, knobs::Dict{String,Any}, p::NDParams)::NamedTuple
    """NDRef: callables Vx*, Vy*, psidot*, dVx*, dVy*, psiddot*, psi, xw*, yw* of t*, plus T_total*, V0*."""
    ...
end

# campaign/calibrate.jl
function calibrate(spec, plants::Vector{NDParams})::Dict{String,Any}
    """Bisect spec knob so max over plants and t* of inverse_util_nd(...).eta = spec.target."""
    ...
end

# campaign/windows.jl
function windows_for(family::Symbol, knobs::Dict{String,Any}, ref, p::NDParams)::Vector{Tuple{Float64,Float64,String}}
    """Labelled (t0*, W*, label) per §4 rules."""
    ...
end

# campaign/metrics.jl
function window_metrics(p::NDParams, rec, ref, t0star::Float64, Wstar::Float64)::NamedTuple
    """Descriptor row for one window (columns below, minus gamma fields)."""
    ...
end
```

**Windows CSV columns** (one row per window; ND unless the name says `_s`):
- **Identity:** `run_id, family, com_label, aX, aY, level, calib_status, win_label, t0_s, W_s`.
- **Speed and direction (reference):**
  - `u_mean, u_max`: reference speed / v_nl;
  - `Vstar_max`;
  - `nu_med`: h|ψ̇|/max(|V|, 1e-3 m/s), capped at 50;
  - `beta_mean_deg, beta_span_deg`: speed-weighted circular mean and range (NaN at zero speed).
- **Commanded demand** (peak reference values / μg; yaw as h|ψ̈|):
  - `Pia_cmd`, and per axis `Pia_cmd_x, Pia_cmd_y, Pia_cmd_psi`;
  - `util_ax_x, util_ax_y, util_ax_psi`: per-axis peak |a_k| / a_cap,k;
  - `Pic_max`: peak |ψ̇|·|V| / μg.
- **Achieved demand:** `Pia_ach`: measured acceleration, central difference with a 20 ms moving average.
- **Utilisation:**
  - `eta_prior_peak`, with its mechanism and binding wheel;
  - `etaf_peak, etaf_t90`: measured, 100 Hz.
- **Stick indicators:**
  - `slip_peak_over_vstr`;
  - `stick_frac`: fraction of samples with minimum wheel slip < v_str;
  - `wheel_ref_crossings`.
- **Tracking and saturation:**
  - `ev_nd`: velocity error rms / V0w, yaw as (h+l)ψ̇;
  - `ride, ride_v, ride_i, ride_s, gov_active, guard`;
  - `bin`.
- **γ̂ and run quality:** `gamma_hat, gamma_lin, fid, probes_rejected, nprobe, V0w_star, wall_s`.

**Runs CSV:** `run_id, family, com_label, level, calib_status, T_total_s`, the run-level ev/ride/governor/η_f/slip summaries, `n_windows, wall_sim_s, wall_gamma_s, status`.

**Raw dump** (100 Hz, physical units via `to_physical_state`): t, body velocity, ψ, wheel speeds, position, wheel voltages, per-wheel η_f and slip, reference body velocity, plus metadata.

## 7. Data Flow
1. **ND-0:** `base.toml` + (μ = 0.5, case 2, COM) → `NDParams`. The ND state, ND voltages and NDParams go to `plant_rhs_nd!`, which returns d/dt\*. Validation checks (a) and (b) compare it with the legacy plant in legacy mode.
2. **ND-1:**
   - `NDRef` + `PIDCT_ND` + `plant_rhs_nd!` → `simulate_nd` → `RunRecord`.
   - For a window, the recorded state at t0\* and the recorded wrench feedforward go to `gamma_hat_nd`. It runs the replays (no probe and each probe through Q) and returns γ̂, γ_lin and fidelity.
   - Validation (c) runs in legacy mode against the archived S3 row; (d) checks similarity.
3. **ND-2:**
   - `trajectory_specs` → `calibrate` (against the 5 COM `NDParams`) → `m_plan.json`. **Gate: user review.**
   - Each process: (COM label → `NDParams`) × its shard of plan entries → `make_ref` → `simulate_nd` → run metrics, then `windows_for` → (`window_metrics` + `gamma_hat_nd`) per window → CSV rows + raw dump.
   - `m_aggregate.py` → tables and summary.
   - **Gate:** a smoke run of 5 trajectories on `c0` and user review before the full launch.

## 8. Implementation Sequence
1. **`data/` files + `PROVENANCE.md`.** Every later component reads them.
2. **`params.jl` (`NDParams`, state conversions).** All equations depend on it. Test: the printed constants match the `nd_analysis.tex` table at μ = 0.5, case 1, as-built COM (r_m 0.843, Λ 0.638, ι 0.838, ĵ_w 0.066, τ̂_V 0.535, …). At case 2, t_x = 2.56 s, Π_t = 1, β₁ = (1+4ĵ_w)/4.
3. **`plant.jl`, then validation (a).** Exact RHS match with the flags off; only the expected rows change with them on.
4. **`sim.jl` open-loop mode, then validation (b).**
5. **`inverse.jl`.** Test: equals the legacy S3 `util_max` at 100 random points (validation script).
6. **`controller.jl`, `sim.jl` closed-loop mode.**
7. **`gamma.jl`, then validation (c).** Matches the archived μ = 0.5 case 1 S3 row.
8. **Validation (d) similarity.** Write `VALIDATION.md`. **Stop for user review.**
9. **`refs.jl`.** Test: for each family, the reference kinematics are consistent (ψ̇ = dψ/dt\*; ellipse body velocity agrees with the world derivative rotated by −ψ); tangent ellipse V_y ≈ 0; crab ψ̇ ≈ 0.
10. **`specs.jl`, `calibrate.jl` → `m_plan.json`.** **Stop for user review** (knob values, `floor`/`cap`).
11. **`windows.jl`, `metrics.jl`, `run_campaign.jl`, `run_m.sh` SMOKE.** Report time per simulation and per window, and the projected campaign time = Σ(sim + n_windows × window time)/28. **Stop for user review.**
12. **Full launch (205 runs), then `m_aggregate.py`.**

## 9. Numerical and Simulation Considerations
- **Scaling and tolerances:** with V_ref = μ g t_x ≈ 12.5 m/s, campaign speeds are V\* ≲ 0.1 and creep is near 1e-4. Set absolute tolerances **per state** in ND units:
  - body and wheel speeds ~1e-9;
  - bristles relative to ẑ ~ 1, so ~1e-7;
  - reltol 1e-9, as in S3.

  Check that validation (b) passes at these settings before relaxing anything.
- **Stiffness:** pre-sliding stick at ~20 Hz; the roller time constant t_r/t_x ≈ 0.008; bristle relaxation is fast. Use FBDF with dtmax equal to the mixer period. Set the solver tstops at reference phase boundaries.
- **Discrete rates:** keep the legacy mixer rate (1 kHz) and controller rate in seconds; convert to Δt\* with the campaign t_x. The slew limit is applied per mixer tick, as in legacy.
- **Quirk flags:** validation (a)–(c) **must** run with both flags off. The campaign runs with both on. Record the flag values in every CSV header and log.
- **Ellipse references:** compute body accelerations analytically or with ForwardDiff, never by finite differences of a wrapped closure.
- **Measured accelerations:** central difference with a 20 ms moving average. Don't average away the 20 Hz mode entirely.
- **ν and β at zero speed:** ν is capped at 50; β is NaN when speed < 1e-3 m/s.
- **Short windows:** 0.5 s windows can't resolve the 0.1–3 Hz probe band. Record W and keep γ̂; stratify later.
- **Failures:** catch every run and window failure, write a row with `bin=run_failed` and log the error, and continue the shard.
- **Memory:** release each `RunRecord` after its windows. Runs of up to 120 s at 1 kHz are about 30 MB.
- **Reproducibility:**
  - oracle (clean) and probe RNG seed 7, as in S3;
  - every log header carries the git commit, the SHA-256 of `data/` and of `m_plan.json`, and the quirk flags.

## 10. Success Criteria
- [ ] **Standalone:** production code (`src/`, `campaign/`) loads only files inside `nd_sim/` plus Julia packages. A grep finds no path outside `nd_sim/` except in `validation/`.
- [ ] No legacy file is modified (`git status` shows changes only under `nd_sim/`, `results/m_series/` and `.gitignore`).
- [ ] **(a)** RHS relative error ≤ 1e-10 in legacy mode; with the flags on, only the roller-row and yaw-row changes.
- [ ] **(b)** Open-loop trajectory matches within the tolerances in §4.
- [ ] **(c)** The closed-loop S3 point (μ = 0.5, case 1) reproduces the archived `ev_nd` and γ̂ to 1e-6.
- [ ] **(d)** The similarity pair gives identical ND trajectories.
- [ ] `m_plan.json`: 41 entries reviewed by the user. The smoke test passes and its timing is reported.
- [ ] The campaign gives 205 run rows and the expected window count, with any `run_failed` listed. Raw dumps ≤ 1 GB, gitignored.
- [ ] `m_summary.md` gives bin counts and γ̂ median/p90 per family × COM.

## 11. Out of Scope
- The additive and log-multiplicative boundary diagnostics on the window table (next brief).
- Other plant sets (μ = 0.3 and 0.8, case 1 campaigns, rubber), P5, P6; nonlinear controllers (stage 2).
- Retuning λ; load transfer (static N_i is kept); any change to legacy files.
- Updating `nd_analysis.tex` / `plan.tex` (the reference-scale choice V_ref = μ g t_x and the quirk fixes should be documented there afterwards).
