# 02 — Controller and limits: `lib/controllers_v2.jl`, `lib/tune_controller*.jl`

## Why there is a `lib/` folder

The study needed two changes to shared code: a per-plant-set governor, and a lean Julia
environment. Archived code must stay byte-identical, because it backs past campaigns.
So the three files were **copied** into `lib/`, their includes were repointed, and the
changes were made only in the copies. Each copy starts with a provenance header.

| Copy | Change vs original |
|---|---|
| `lib/tune_controller.jl` | `Pkg.activate(get(ENV,"MECANUM_JULIA_PROJECT","."))`; includes resolved against the repo root |
| `lib/tune_controller_v2.jl` | `ROOT` = repo root; includes the two lib copies; same env override |
| `lib/controllers_v2.jl` | `PhysicalLimits(...; friction_case, four_wheel)` + `_vcmd_limits_4w`. Defaults reproduce the original exactly |

The env override is the only reason the archived stack loads at all from the lean
`NonDimensionalAnalysis/Project.toml`, because the root env is not instantiated. `build_controller_v2`
(`lib/tune_controller_v2.jl:292`) builds the PID from a gains NamedTuple.

## The design model — `PhysicalLimits` (`lib/controllers_v2.jl:130`)

Per axis, the controller assumes a decoupled first-order **rigid, no-slip** plant
`m_eff v̇ + d_eff v = W`, with

```
m_eff = (R m̃, R m̃, I_ψ,aug)
d_eff = (R·4p1/R²,  R·(4p1/R² + 8p2/(R−Ra)²),  4p1(l+h)²/R² + 8p2 h²/(R−Ra)²)
```

The wrench is in the controller's R-scaled units (N m), and `d_eff` is viscous damping
reflected through rigid-roller kinematics. At μ = 0.8, case 2: `m_eff = (2.25, 2.25, 5.81)`,
`d_eff = (0.88, 1.98, 3.82)`. **This `L_k = 1/(m_eff,k s + d_eff,k)` is the "linear
no-slip model"** that every γ measure compares against.

What the study added (lines ~156–170):
* `friction_case` selects `(p1, p2)` (the original hard-wired case 1).
* The four-wheel envelope geometry:
  * `A_par` (3×4 map from the roller-parallel forces to the body wrench) and its pseudo-inverse,
    which gives the min-norm allocation;
  * `kperp_i = p2/(|cos δ_i|(R−Ra)²)`, the no-slip roller-axle drag force per unit lateral
    velocity;
  * the drag relocation `Φ = (0, Φ_y Vy, Φ_ψ ψ̇)`;
  * per-wheel `μN_i`.

  At case 1 with the base COM this reproduces the archived hand-coded numbers
  (`Φ_y = 109.96 ≈ 110`, `Φ_ψ = 2.197 ≈ 2.20`), which is the P0 validation.

## The control law (PID-CT, IMC cascade)

1. **Outer pose loop** — `pose_outer_loop_v2` (`:1291`).
   * The world pose error is rotated into the body frame: `e_body`.
   * `V_cmd = V_ff − Kp_pos e_body`, with `Kp_pos = 1/(N λ)` and `N = 4`. Since `p` integrates `v`,
     this gives `ζ = √N/2 = 1`, i.e. critical damping.
2. **Friction-circle reference governor** — `vcmd_limits` (`:428`).
   * Only the *correction* is scaled, by a scalar `g ∈ [0,1]`. `V_ff` always passes, so the path
     direction is kept.
   * The correction implies an acceleration `a_corr = correction/λ`.
   * Through the master envelope, the predicted parallel force of the binding wheel must satisfy
     `|F_par| ≤ √((s μN)² − F_perp²)`, with `s = 0.9`.
   * If the circle is already exhausted by the current state, then `g = 0` and `guard_hit = true`.
   * Archived version: wheel 3 only, with base-plant numerics (`0.354/0.918`, `110 Vy`, `2.20 ψ̇`).
   * **Study version** `_vcmd_limits_4w` (`:503`):
     * the same demand vector `b(a)`, rebuilt from the plant set;
     * `F_par = A_par⁺ b` for all four wheels;
     * `g = min_i g_i`.

     It is used whenever `four_wheel=true`, which is what S1–S3 construct.
3. **Inner velocity loop** — `pid_wrench!` (`:1395`). With `e = v − V_cmd`:
   ```
   W = M_eq(a_ref, V_cmd, Coriolis, COM) − (Kp e + Ki ∫e)
   Kp = m_eff/λ,  Ki = d_eff/λ        (imc_gains, :211)
   ```
   * The PI zero `−Ki/Kp = −d_eff/m_eff` cancels the design-model pole exactly. The nominal loop is
     then `L·C = 1/(λ s)`, the complementary sensitivity is `1/(1+λs)`, and `Kd = 0` follows from
     the design.
   * `M_eq` is the computed-torque feedforward on the *same* model: the "CT" in PID-CT.
   * Anti-windup bounds the integral contribution at a measured residual budget.
4. **Mixer and motor inverse**: see [01](01_plant.md). These steps cancel back-EMF, clamp
   voltage and current, and apply the 200 V/s slew limit.

**Gains used**: `λ = (0.0981, 0.114, 0.0371) s` from the best archived config
`hybrid_ctrl_v2/runs_pid_v3/seed5/pid_v2_ct_clean/best_config.json`. These are tuned at
μ = 0.5, case 1, and **kept fixed** in the sweep. The sweep therefore tests *one* linear design across
plant sets. It does not test the best linear design per set.

## IMC sensitivity weight Q — the object every γ uses

```
Q_k(s) = C/(1 + L C) = (m_eff,k s + d_eff,k) / (1 + λ_k s),      L_k Q_k = 1/(1 + λ_k s)
```

In code `Q` is integrated as `(b1 s + b0)/(s + a0)` with `a0 = 1/λ`, `b1 = m_eff/λ`,
`b0 = d_eff/λ` (`qco` in S3, `q_coeffs` in Tier F). The archived Tier F header records an
earlier algebra slip, `λ(1+λs)` in the denominator, which inflated every gain by `1/λ`.
