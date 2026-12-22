# 03 — S1: a-priori utilisation map — `s_series/s1_utilisation.jl`

**Purpose.** Before simulating anything, decide which motion points are *physically
reachable*, and which hardware or contact limit binds first. To do this, assume the robot
is rigid and does not slip, compute the forces and torques that motion would require, and
compare them with the limits. This is the inverse-dynamics feasibility envelope. S3 uses it
to bracket its bisection and to label points "infeasible" without running them.

## Model — `utilisation(v, a)` (line 59)

Given body velocity `v = (Vx, Vy, ψ̇)` and acceleration `a = (ax, ay, α)`:

1. **Required body wrench `b`** (lines 62–64): rigid-body equations with Coriolis
   and COM terms, minus the roller-drag relocation `Φ = (0, Φ_y Vy, Φ_ψ ψ̇)`.
   At no-slip, roller-axle viscous drag appears as a body-level drag force. Moving it into
   `b` gives the demand that the *parallel* (traction) forces must supply.
2. **Min-norm allocation** `F_par = A_par⁺ b`. There are four wheels and three DOF; the
   pseudo-inverse picks the least-norm force split. The real loop's allocation is the
   O-config matrix, which coincides for the symmetric geometry.
3. **Per-wheel limits.**
   * **Friction circle**: `η_f,i = √(F_par,i² + F_perp,i²)/(μN_i)`, where
     `F_perp,i = kperp_i(Vy + ψ̇ x_i)` is the roller-axle drag force.
   * **Voltage**: no-slip wheel speed `ω_i` and acceleration `ω̇_i` give the wheel torque
     `τ = J_w ω̇ + p1 ω + R F_x,i`, then the current `i`, then `V = R_a i + K_b G ω`
     (back-EMF included). `η_V = |V|/V_max`.
   * **Current**: `η_I = |i|/i_max`.

## Motion class — `ramp_peak` (line 86)

This models an aggressive transient: a ramp from rest to the target `(u, ν, β)` at constant
acceleration `Π_a μ g`. The function sweeps 21 points along the ramp, and returns the peak
`η = max(η_f, η_V, η_I)` together with its mechanism and wheel. `Π_a = 0` gives the cruise slice.

**Conservatism.** The ramp combines *peak acceleration with full speed*. A smoothstep
reference, as used in S3, reaches its peak acceleration at half speed, so S1 slightly
underestimates the reachable `Π_a` (by back-EMF headroom only). For that reason S3 uses its
own `prior_eta` with the smoothstep envelope as its infeasibility gate.

## Edges — `pia_at` (line 106)

For each line `(u, ν, β)`, `pia_at` bisects on `Π_a` (tolerance 1e-4) to find where the peak
utilisation reaches 0.8 and 1.0. It returns 0 if the cruise point itself is already over the
target, and `Inf` if the target is not reached by `Π_a = 3`.

## Grid and outputs (lines 118–121, 136–206)

* Grid: `u ∈ {0.05 … 0.9}` (8 values) × `ν ∈ {0, ±0.25, ±0.5, ±1, ±2}` × `β` every 15° ×
  `Π_a ∈ {0, 10^-2 … 10^0}`, giving 15 552 points and 1 728 lines. It runs in 2.4 s on 24 threads.
* Outputs:
  * `s1_<tag>_grid.csv`: every point, with `η`, `η_f`, `η_V`, `η_I`, the binding mechanism,
    the wheel, and the ramp fraction at the peak.
  * `s1_<tag>_edges.csv`: per line, cruise `η`, `Π_a` at `η = 0.8` and at `η = 1`, and the
    binding mechanism at the edge.
  * `s1_<tag>_summary.md`.

## What it showed at μ = 0.8, case 2

* **Cruise is motor-bound**, not friction-bound. The u_max is about 0.68 when ν = 0, and
  drops to 0.2 when ν = ±2: back-EMF on the fastest wheel limits the speed.
* **The acceleration edge is friction-bound** on 718 of 964 lines. Wheel 3 is most often the
  binding wheel, because the COM offset unloads it (`μN = (63.7, 84.1, 55.6, 76.0)` N).
* **Headroom** is `Π_a ≈ 0.48` at low speed with ν = 0. It shrinks with rotation and speed.
  The no-slip plant can therefore accelerate at about half the grip limit. The other half is
  consumed by load asymmetry and the min-norm split.
