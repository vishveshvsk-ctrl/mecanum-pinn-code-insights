# 04 — S2: local linearity at cruise — `s_series/s2_cruise_linearity.jl`

**Purpose.** S2 picks every steady motion inside the S1 envelope with `η_cruise < 0.95`. At
each one it solves the *exact* equilibrium of the full plant, linearises the plant there,
and measures two things:
* how much the linear model changes across operating points (Tier C);
* how far it is from the controller's design model, as seen through the controller (`γ_lin`).

This is cheap (12 s), and it serves as the **analytic backstop** for the expensive `γ̂` in S3.

## Exact steady state — `ss_residual`, `solve_ss`, `solve_ss_path` (lines 86–120)

* **Unknowns** (23): a task-space voltage `y[1:3]`, which is mapped to the wheels by the
  pattern matrix `P_PAT`; the wheel speeds `ω`; the roller spins `γ`; and the 12 bristle states `z`.
  The body velocity is fixed at the target `v*`.
* **Equations** (23): the mechanical rows of `plant_rhs!` (`ROWS23`; the kinematic rows for
  position, heading and roller phase are dropped) with zero right-hand side. The voltage enters
  as a linear torque `B_WHEEL·V`. The motor is linear here: no clamp, back-EMF included.
* **Solver**: damped Newton with a ForwardDiff Jacobian and a backtracking line search.
* **Continuation** `solve_ss_path`: the target is approached in steps
  ρ = 0.1, 0.25, …, 1 of `v*`, so Newton never has to jump from rest into the sliding regime.
  The result is then re-checked against the true clamped motor map (`rx < 1e-6`).
  All 308/308 points converged.
* This is the same construction as archived Tier A+C. P0 reproduced its `ν_A = 0.0508`.

Note: the roller phase θ is frozen at 0. The plant is periodic in θ, so "steady state" here
means the steady state at one roller phase. The ripple over θ is not part of this measure.

## Linearisation — `lin_AB` (line 124)

`A = ∂f/∂x` (23×23) by ForwardDiff at the exact operating point, including the bristle
Jacobian. `Bv` is the per-wheel voltage input matrix.

## Tier C — `G_volt` (line 137)

This is the task-space-volt → body-velocity transfer `C(jωI − A)⁻¹ Bv P`, evaluated at
0.1, 0.3, 1 and 3 Hz. It reports:
* the diagonal magnitudes, whose spread over the envelope is the gain spread;
* the cross-coupling `max_{i≠j} |G_ij|/|G_jj|`.

The Tier C rule flips the label at a gain spread of more than 2×.

## γ_lin — `gamma_lin(A, Bv)` (line 140)

The real loop drives the plant through the motor inverse map, which cancels back-EMF. The
composite system is therefore built as:

```
A_eff = A + Bv·Kc        (Kc adds back the K_b G ω cancellation on the wheel rows)
B_eff = Bv·Km            (Km = R_a/(G η K_t) · W2T: wrench → wheel torque → volts)
G_w(jω) = C (jωI − A_eff)⁻¹ B_eff       wrench → velocity, 3×3
M(jω)   = (G_w − diag L_k) · diag Q_k
γ_lin   = sup_ω σ̄(M(jω)),   ω on 40 log-spaced points, 0.05–30 Hz
```

* **Interpretation.** `σ̄((G−L)Q)` is the small-gain loop gain of the model error
  `Δ = G − L`, seen through the IMC parameter `Q`. If `γ_lin < 1` at an operating point, the
  linear loop designed on `L` is robustly stable around that point, to first order.
* **ND scaling.** The yaw axis is scaled as `(h+l)ψ̇`, so all three axes are velocities
  (`S M S⁻¹`). The archived code takes the singular value of a matrix with mixed m/s and rad/s,
  so it is unit-dependent. Both values are written: `gamma_lin_raw` (archive-compatible) and
  `gamma_lin_nd`.
* **Validation.** `γ_lin` matches the archived Tier F implementation to 5 significant
  figures at the same point.
* **Limitation.** This is an *infinitesimal* measure. At low slip it can see micro-slip
  resonances at 1e-5 m/s scales that no finite probe excites. It is a backstop and a bracketing
  tool, not the verdict.

## Outputs and result (μ = 0.8, case 2)

* Outputs: `s2_<tag>.csv`, with one row per point (1 Hz gains, coupling, `γ_lin` raw/ND,
  argmax frequency, slowest pole), and `s2_<tag>_summary.md`.
* **Result: `γ_lin,ND` is about 1–2 across the cruise envelope**, peaking at low frequency.
  On the base plant (μ = 0.5, case 1) it is about 0.45. The lower viscous damping removes
  the margin that was hiding the contact-model mismatch.
* The x/y gain spread is about 2×. The yaw gain spread is huge (15–640×) because yaw
  damping is almost entirely contact-provided at low ψ̇.
