# 01 — The plant (archived, read-only): `hybrid_ctrl/plant.jl`, `run_one.jl`

Nothing here is modified by the study; every stage calls `PlantMod.plant_rhs!` directly
or through the scheduler. Knowing its structure is what makes the γ measures readable.

## Parameters — `run_one.jl:57` `PlatformParams`, `:92` constructor

Built from `trajectory_files_run_0p5_main/base.toml` with `mu_friction` as a keyword
(the sweep variable). Notable derived quantities:

* `ms = m + 4 m_wheel` (total mass), roller angles `δ = (−π/4, π/4, π/4, −π/4)`, wheel
  centres `(±h, ±l)`.
* **Static normal loads** with the COM offset `(aX, aY)`:
  `N_i = (N_tot/4)(1 ± aX/h ± aY/l) + m_wheel g`. There is no dynamic load transfer in the
  plant (pitch/roll are not modelled), so `N_i` is constant along a run. This is why the
  binding wheel is a fixed function of the COM offset.
* `M_aug` adds the wheel inertia reflected to the body: `m̃ = ms + 4J_w/R²`,
  `I_ψ,aug = Is + 4(l+h)²J_w/R²`. The controller's design model is built on `M_aug`.
* Two viscous **friction cases**: `(p1, p2)` per case. `p1` is wheel-axle damping
  [N m s/rad], `p2` roller-axle damping. Case 2 is the low-damping set.

## State and equations — `hybrid_ctrl/plant.jl:108` `plant_rhs!`

30 states (quasi-static electrics; `dynamic_electrical=false`):

| idx | state | equation |
|---|---|---|
| 1–3 | body velocity `(Vx, Vy, ψ̇)` | `M ṽ = ΣF + Coriolis + COM terms` (`M_inv`, plant uses the *body* mass matrix; wheel inertia enters through the wheel ODEs) |
| 4 | `ψ` | `ψ̇` |
| 5–8 | roller phase `θ_i` | `ω_i` (enters through a smoothed sawtooth `sawtooth_approx`, `run_one.jl:239`) |
| 9–12 | wheel speed `ω_i` | `J_w ω̇ = τ_motor − R F_x,i − p1 ω` |
| 13–16 | roller spin `γ_i` | roller torque balance with `p2` and the contact forces projected on the roller axis |
| 17–18 | world position | kinematics |
| 19–30 | bristles `z_x, z_y, z_s` per wheel | LuGre rate equations |

**Contact-patch slip** (lines ~127–133): the contact-point velocity `(V_px, V_py)` and
spin `w_z` are computed from body motion, wheel and roller speeds, with the roller-phase
offset `DY = R_a tanδ tanθ`. This is what makes the plant *not* a rigid no-slip mecanum:
the slip is a state-dependent function of five velocities and the roller phase.

## Contact law — `run_one.jl:294` `lugre_dyn_rates` (`LuGreParams` at `:275`)

Per wheel, a 3-DOF LuGre model (translation x/y, drilling spin) with Adamov coupling:

```
s_t  = f_sl(z)·(8/3π)|w_z|χ + |V_p|           translational slip measure (spin adds to it)
s_s  = (16/3π)|w_z|χ + 5|V_p|                 spin slip measure (translation adds to it)
g(s) = μ (1 + (μ_s/μ_c − 1) e^{−(s/v_str)²})  Stribeck curve
ż_x  = V_px − σ0 s_t/g(s_t) · z_x             (same for y; spin with σ0_s, s_s)
F_x  = −N (σ0 z_x + σ1 ż_x)                   M_z = −N χ² (σ0_s z_s + σ1_s ż_s)
```

* `f_sl` is a **Mindlin ramp** on the bristle deflection: coupling from spin to
  translation fades in as the bristle approaches breakaway `δ* = μ_s/σ0`. At small
  deflection (pre-sliding) the contact is a stiff, damped spring, `F ≈ −Nσ0 z`.
* The parameters (`σ0 = 1640 /m`, `σ1 = 1.6 s/m`, `v_str = 0.01 m/s`, `μ_s/μ_c = 1.1`)
  are polyurethane estimates. They are normalised by N, so `σ0` here is `σ0/N` in usual
  LuGre notation.
* Regularisation `eps_reg = 1e-4 m/s` keeps the RHS C∞ so ForwardDiff Jacobians exist
  everywhere, including at rest. S2 and the γ_lin backstop rely on this.

**Three nonlinear regimes follow directly**, and they are the mechanisms the S3
aggregator names:
1. **Gross sliding / friction saturation**: `|F| → μN`, i.e. the friction circle (`η_f → 1`).
2. **Pre-sliding / stick**: at velocity reversals `s_t → 0`, `g/s_t` becomes large, and the
   contact behaves like a spring with a different (much stiffer) linearisation.
3. **Spin–translation coupling** (Adamov): yaw motion changes the translational slip
   measure, so rotation-heavy motions linearise differently from straight ones.

## Motor — `plant.jl:21` `MotorParams`, `:53` `motor_torque`, `:66` `motor_torque_inverse`

Quasi-static DC motor behind a gearbox `G = 25.84`:
`i = clamp((V − K_b G ω)/R_a, ±i_max)`, `τ_wheel = Gη(K_t i − τ_f sgn ω_m)`.
`V_max = 24 V`, `i_max = 12.8 A`, slew `dV_max = 200 V/s` (enforced in the mixer).

`motor_torque_inverse` solves this for V **with back-EMF cancelled**. Inside the control
loop the actuator therefore looks like a pure torque source until it saturates. That is
why the γ measures are formulated in the *wrench* domain (`M → v`), not in volts: in volts,
the back-EMF alone would make the mismatch about 4× at DC (a lesson recorded in the archived
`tierF_gamma_probe.jl` header).

## Mixer — `hybrid_ctrl/mixer.jl:18` `mix_and_allocate!`

Wrench `W = (Mx, My, Mψ)` → four wheel torques via the O-configuration allocation
(`¼[1 −1 −λ; 1 1 λ; 1 1 −λ; 1 −1 λ]`, `λ = R/(l+h)`) → smooth torque saturation →
motor inverse → **200 V/s per-wheel slew limit**. The slew limit is the actuator limit
that dominates at standstill in S3 (see the "rest chatter" finding).

## Scheduler — `hybrid_ctrl/scheduler.jl:181` `run_hybrid`

Multi-rate co-simulation: the ODE (`FBDF`) runs continuously, and periodic callbacks
implement sensors, the 100 Hz PID, and the 1 kHz mixer (zero-order hold on `bus.v_cmd`). With
`estimator = :oracle` (S3) the controller sees the true state plus calibrated clean
noise. The 1 kHz probe log in `ESTIMATOR_PROBE_LOG` is the trajectory that S3 records.
