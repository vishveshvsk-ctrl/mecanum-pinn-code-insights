#!/usr/bin/env python3
"""Build code_walkthrough.ipynb (markdown + Python result cells) and execute the code
cells in-process so the notebook opens with figures already rendered.

Usage (from anywhere):  python3 NonDimensionalAnalysis/notebooks/_build_notebook.py
Needs only numpy + matplotlib (no Jupyter install required to build). Re-run after new
results land to refresh the figures; or open the notebook in Jupyter and run all.
"""
import base64, contextlib, io, json, os, sys, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

# =============================================================================
md(r"""
# Non-dimensional nonlinearity study — code walkthrough

**Question.** For which motions does a *linear* controller, designed on the rigid
no-slip mecanum model, remain adequate on the full plant? The full plant has LuGre–Adamov
contact, roller dynamics and a DC motor behind a gearbox. For which motions is the plant
nonlinear enough to need a nonlinear or robust design?

The notebook follows the pipeline from cheapest to most expensive stage. Each section:
1. names the file and the key line numbers;
2. states the model or measure in engineering terms (equations, assumptions, what is
   neglected);
3. loads the stage's results and plots them.

Each code file also has a reference page in `docs/code/`:

| § | Code | Reference |
|---|---|---|
| 0 | pipeline, ND coordinates, how to run | [00_overview.md](../docs/code/00_overview.md) |
| 1 | archived plant `hybrid_ctrl/plant.jl`, `run_one.jl` (contact law) | [01_plant.md](../docs/code/01_plant.md) |
| 2 | `lib/controllers_v2.jl`, `lib/tune_controller*.jl` | [02_controller.md](../docs/code/02_controller.md) |
| 3 | `s_series/s1_utilisation.jl` | [03_s1_utilisation.md](../docs/code/03_s1_utilisation.md) |
| 4 | `s_series/s2_cruise_linearity.jl` | [04_s2_cruise_linearity.md](../docs/code/04_s2_cruise_linearity.md) |
| 5 | `s_series/s3_closed_loop.jl`, `run_s3.sh`, `s3_control.jl` | [05_s3_closed_loop.md](../docs/code/05_s3_closed_loop.md) |
| 6 | `s_series/s3_aggregate.py` | [06_s3_aggregate.md](../docs/code/06_s3_aggregate.md) |
| 7 | `tierF_fixed/tierF_gamma_probe_fixed.jl`, `summarize_fixed.jl` | [07_tierF_fixed.md](../docs/code/07_tierF_fixed.md) |

The simulation code is Julia. The cells here are Python (numpy and matplotlib only), and they
**read the results the Julia stages wrote**; they do not re-run them. The theory and design
rationale are in `plan.tex` and `nd_analysis.tex`, and this notebook does not repeat them.
""")

code(r"""
import csv, glob, math, os, re
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import matplotlib.pyplot as plt

# locate NonDimensionalAnalysis/ (the folder holding plan.tex) from wherever the kernel starts
ND = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "plan.tex").exists()
          or (p / "NonDimensionalAnalysis" / "plan.tex").exists())
ND = ND if (ND / "plan.tex").exists() else ND / "NonDimensionalAnalysis"
RES = ND / "results"
TAG = "mu0.80_case2_com1.0"          # plant set of the first sweep
BASE_TAG = "mu0.50_case1_com1.0"     # base campaign plant (control)

def read_csv(path):
    "CSV -> list of dicts with floats where possible."
    out = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            for k, v in r.items():
                if v in ("True", "False"): r[k] = float(v == "True"); continue
                try: r[k] = float(v)
                except (TypeError, ValueError): pass
            out.append(r)
    return out

def read_shards(d, pattern):
    return [r for f in sorted(glob.glob(str(d / pattern))) if not f.endswith("_smoke.csv")
            for r in read_csv(f)]

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
print("study folder:", ND)
""")

# =============================================================================
md(r"""
## 0 · Pipeline and ND coordinates — [00_overview.md](../docs/code/00_overview.md)

```
S1  no-slip inverse dynamics   -> is the motion reachable? which limit binds?     (seconds)
S2  exact cruise linearisation -> gamma_lin = sup_w sigma((G-L)Q)                 (seconds)
S3  closed-loop PID-CT flights -> bins + brute-force gamma_hat, bisect along Pi_a (hours)
Tier F fix                     -> archived campaign gamma_hat with the 1 kHz log rate fixed
```

The motion coordinates are:
* `u = V0/v_nl`, where `v_nl = R V_max/(K_b G) = 1.386 m/s` is the no-load rim speed. This is
  the distance to the back-EMF limit.
* `ν = hΩ0/V0`, the rotation share.
* `Π_a = a/(μg)`, the acceleration demand as a fraction of grip.
* `β`, the direction in the body frame.
* `k = V0/v_str`, used for creep.

The **plant set** is `μ = 0.8`, friction case 2 (lowest viscous damping), base COM. This
combination gives high actuation headroom and removes the linear damping that might hide the
contact nonlinearity.

**Code hygiene rule.** Archived files are never edited. Anything that had to change was
copied into `lib/` or `tierF_fixed/` and changed there, with a provenance header.
""")

md(r"""
## 1 · The plant (archived, read-only) — [01_plant.md](../docs/code/01_plant.md)

`PlantMod.plant_rhs!` (`hybrid_ctrl/plant.jl:108`) has 30 states:

| Index | State |
|---|---|
| 1–3 | body velocity |
| 4 | ψ |
| 5–8 | roller phase |
| 9–12 | wheel speed |
| 13–16 | roller spin |
| 17–18 | position |
| 19–30 | 12 LuGre bristle states (x, y and spin for each wheel) |

The input is the wheel voltage, held by a ZOH at 1 kHz.

**Contact-point slip** combines five velocities:
`V_px = Vx − ψ̇(y_i + DY_i) − Rω_i + γ_i sinδ(R_a cosθ − R) + …`.
The roller-phase offset `DY = R_a tanδ tanθ` makes the slip periodic in the roller phase.

**Contact law** (`run_one.jl:294` `lugre_dyn_rates`). This is a LuGre bristle model with
Stribeck friction, normalised by `N`. Its Adamov coupling makes the translational slip measure
`s_t = f_sl·(8/3π)|w_z|χ + |V_p|` depend on spin, and vice versa. A Mindlin ramp `f_sl(|z|)`
fades the coupling in as the bristle approaches breakaway.

The law produces three separate nonlinear regimes. These are the mechanisms the analysis
later names:
1. **Gross sliding.** `|F| → μN`; this is friction-circle saturation.
2. **Pre-sliding / stick.** Near `V_p = 0` the contact behaves as a stiff spring,
   `F ≈ −Nσ0 z`. Velocity reversals cross this regime.
3. **Spin–translation coupling.** Rotation-heavy motion linearises differently from straight
   motion.

**Motor.** The motor is quasi-static: `i = clamp((V − K_b G ω)/R_a, ±i_max)`, with `V_max = 24 V`
and `i_max = 12.8 A`. The mixer applies a slew limit of 200 V/s and then uses
`motor_torque_inverse`, which cancels back-EMF. Inside the loop the actuator is therefore a
torque source until it saturates. For this reason every γ is posed in the **wrench → velocity**
domain.

**Normal loads** are static: `N_i = (N/4)(1 ± aX/h ± aY/l) + m_w g`. The model has no pitch
or roll load transfer. The COM offset fixes which wheel binds.
""")

md(r"""
## 2 · Design model, governor and PID-CT — [02_controller.md](../docs/code/02_controller.md)

**Design model.** The controller treats each axis as a decoupled, rigid, first-order plant
with no slip:

$$L_k(s)=\frac{1}{m_{\mathrm{eff},k}\,s+d_{\mathrm{eff},k}},\qquad
m_{\mathrm{eff}}=(R\tilde m,\;R\tilde m,\;I_{\psi,\mathrm{aug}}),\quad
d_{\mathrm{eff}}\ \text{from } p_1,p_2 \text{ through rigid-roller kinematics}$$

This is built by `PhysicalLimits`, `lib/controllers_v2.jl:130`. At μ = 0.8, case 2 the values
are `m_eff = (2.25, 2.25, 5.81)` and `d_eff = (0.88, 1.98, 3.82)`.

**Control law.** The archived best controller is `pid_v2_ct_clean`, run with gains
`λ = (0.098, 0.114, 0.037) s`. The gains are fixed for the whole sweep.

| Stage | What it does | Where |
|---|---|---|
| Outer pose loop | `V_cmd = V_ff − e_body/(Nλ)`, with N = 4 (critical damping) | `:1291` |
| Governor | Scales **only the correction** by `g ∈ [0,1]` so the predicted wheel force stays within `0.9 μN_i` | `vcmd_limits`, `:428` |
| Inner IMC-PI with CT feedforward | `W = M_eq(a_ref, V_cmd) − (m_eff/λ) e − (d_eff/λ)∫e` | `:1395` |

The study changed the governor. The archived version checks wheel 3 only, using hard-coded
base-plant numbers. The study version, `_vcmd_limits_4w` (`:503`), checks all four wheels and
builds the numbers from the plant set. At the base plant it reproduces the archived constants:
`Φ_y = 109.96` against 110, and `Φ_ψ = 2.197` against 2.20.

The PI zero cancels the plant pole, so the nominal complementary sensitivity is
`1/(1+λs)`. The IMC parameter

$$Q_k=\frac{C}{1+L C}=\frac{m_{\mathrm{eff},k}s+d_{\mathrm{eff},k}}{1+\lambda_k s},\qquad L_kQ_k=\frac{1}{1+\lambda_k s}$$

is the weight through which every γ "sees" the model error.
""")

# =============================================================================
md(r"""
## 3 · S1 — a-priori utilisation map — [03_s1_utilisation.md](../docs/code/03_s1_utilisation.md)

`utilisation(v, a)` (line 59) works from the rigid no-slip inverse dynamics. The required body
wrench `b` comes from the rigid-body equations, minus the roller-drag relocation `Φ`. The
wheel forces are the min-norm allocation `F_par = A_par⁺ b`. Each wheel then gets three
utilisations:

$$\eta_{f,i}=\frac{\sqrt{F_{\parallel,i}^2+F_{\perp,i}^2}}{\mu N_i},\qquad
\eta_{V,i}=\frac{|R_a i_i+K_bG\omega_i|}{V_{\max}},\qquad \eta_{I,i}=\frac{|i_i|}{i_{\max}}$$

`ramp_peak` (line 86) takes the maximum over a ramp from rest at constant `Π_a μ g`.
`pia_at` (line 106) bisects for the `Π_a` at which η reaches 0.8 or 1.

The ramp is mildly conservative: it combines the peak acceleration with full speed.
""")

code(r"""
E = read_csv(RES / "s_series" / f"s1_{TAG}_edges.csv")
us  = sorted({r["u"] for r in E}); nus = sorted({r["nu"] for r in E})
H = np.full((len(us), len(nus)), np.nan)
for i, u in enumerate(us):
    for j, n in enumerate(nus):
        v = [r["Pi_a_eta1"] for r in E if r["u"] == u and r["nu"] == n]
        fin = [x for x in v if math.isfinite(x)]
        H[i, j] = np.median(v) if len(fin) >= len(v) / 2 else 3.0
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
im = ax[0].imshow(np.where(H > 0, H, np.nan), origin="lower", aspect="auto", cmap="viridis",
                  vmin=0, vmax=0.5)
ax[0].set_xticks(range(len(nus)), [f"{n:+g}" for n in nus]); ax[0].set_yticks(range(len(us)), us)
ax[0].set_xlabel("ν = hΩ0/V0"); ax[0].set_ylabel("u = V0/v_nl")
ax[0].set_title("S1: Π_a at η = 1 (median over β)\nblank = infeasible at cruise"); ax[0].grid(False)
plt.colorbar(im, ax=ax[0])
cnt = Counter((r["binding_at_edge"], int(r["wheel_at_edge"])) for r in E
              if math.isfinite(r["Pi_a_eta1"]) and r["Pi_a_eta1"] > 0)
for k, mech in enumerate(["friction", "voltage"]):
    ax[1].bar(np.arange(1, 5) + (k - 0.5) * 0.38, [cnt[(mech, w)] for w in range(1, 5)], 0.38, label=mech)
ax[1].set_xticks(range(1, 5), [f"wheel {w}" for w in range(1, 5)])
ax[1].set_title("binding limit at the acceleration edge"); ax[1].legend()
plt.tight_layout(); plt.show()
print(open(RES / "s_series" / f"s1_{TAG}_summary.md").read().split("## Acceleration")[0])
""")

md(r"""
**Reading the map.**
* **Cruise is limited by the motor.** Back-EMF on the fastest wheel sets `u_max ≈ 0.68` at
  ν = 0, falling to 0.2 at ν = ±2.
* **The acceleration edge is limited by friction**, mostly on wheel 3. The COM offset unloads
  that wheel (μN ≈ 56 N against 84 N on wheel 2).
* **Usable headroom is about half the grip** (`Π_a ≈ 0.48`) even at low speed. The rest is
  lost to load asymmetry.
""")

# =============================================================================
md(r"""
## 4 · S2 — exact cruise linearisation and γ_lin — [04_s2_cruise_linearity.md](../docs/code/04_s2_cruise_linearity.md)

For every cruise point inside the S1 envelope:

1. **Solve for the exact equilibrium.** The 23 mechanical rows of `plant_rhs!` are set to zero
   and solved for the task-space voltage, the wheel and roller speeds, and the bristles. The
   solver is damped Newton with ForwardDiff Jacobians, plus radial continuation from rest
   (`solve_ss_path`, line 111).
2. **Linearise at that point.** `lin_AB` (line 124) gives the full 23×23 Jacobian, including
   the bristle dynamics.
3. **Fold the loop's motor inverse into the plant.** This uses `A_eff = A + B_v K_c` and
   `B_eff = B_v K_m`, and gives the **wrench → velocity** map `G_w(jω)`.
4. **Compute the small-gain loop gain of the model error** (`gamma_lin`, line 140):

$$\gamma_{\mathrm{lin}}=\sup_\omega\ \bar\sigma\!\left(S\,[G_w(j\omega)-L(j\omega)]\,Q(j\omega)\,S^{-1}\right),\qquad S=\mathrm{diag}(1,1,h+l)$$

`S` puts yaw in velocity units (ND). The archived version mixed m/s and rad/s inside
`svdvals`. To first order, `γ_lin < 1` means the IMC loop on `L` is robustly stable at that
operating point.
""")

code(r"""
S2 = [r for r in read_csv(RES / "s_series" / f"s2_{TAG}.csv") if r["converged"] == 1]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
cm = plt.get_cmap("coolwarm")
for n in sorted({r["nu"] for r in S2}):
    s = [r for r in S2 if r["nu"] == n]
    jit = (np.random.default_rng(0).random(len(s)) - 0.5) * 0.02
    ax[0].scatter(np.array([r["u"] for r in s]) + jit, [r["gamma_lin_nd"] for r in s], s=14,
                  color=cm((n + 2) / 4), label=f"ν={n:+g}")
ax[0].axhline(1, color="k", lw=1, ls="--"); ax[0].set_xlabel("u"); ax[0].set_ylabel("γ_lin (ND)")
ax[0].set_title(f"S2: γ_lin across the cruise envelope ({len(S2)} points)"); ax[0].legend(fontsize=7, ncol=3)
ax[1].hist([r["f_nd"] for r in S2], bins=np.geomspace(0.05, 30, 20), color="C2")
ax[1].set_xscale("log"); ax[1].set_xlabel("argmax frequency f* [Hz]"); ax[1].set_title("where the sup is attained")
plt.tight_layout(); plt.show()
print(f"gamma_lin ND: median {np.median([r['gamma_lin_nd'] for r in S2]):.2f}, "
      f"fraction > 1: {np.mean([r['gamma_lin_nd'] > 1 for r in S2]):.0%}")
""")

md(r"""
**Reading S2.**
* **On the low-damping plant, γ_lin is 1–2 almost everywhere.** It peaks at low frequency and
  grows with u. On the base plant (μ = 0.5, case 1) it is about 0.45.
* **Physically**, the case-1 viscous terms dominate `d_eff`. When they are removed, the
  steady-state slip damping of the contact becomes the controlling term, and the
  rigid-no-slip `L` does not contain that term.
* **Caveat**: γ_lin is *infinitesimal*. Near zero slip it can see micro-slip resonances at
  around 1e-5 m/s that no finite probe would excite. It is a backstop and a bracketing tool.
  The decision uses γ̂ from S3.
""")

# =============================================================================
md(r"""
## 5 · S3 — closed-loop flights, bins, γ̂ and tipping points — [05_s3_closed_loop.md](../docs/code/05_s3_closed_loop.md)

**Plant in the loop.** The scheduler's `friction_case = 2` would also switch the Adamov
coupling off. To get case-2 damping *with* coupling, the case-2 `p1, p2` are written into the
case-1 slots (lines 48–55).

**Motion classes.** `motion()` (line 87) defines three classes:
* *Transient*: a quintic smoothstep to `V0` with peak acceleration `Π_a μ g`
  (`T = 1.875 V0/(Π_a μ g)`).
* *Reversal*: two sine periods with peak acceleration `Π_a μ g`.
* *Creep*: `V0 = k v_str`, held, then returned to standstill.

**Bins.** `evaluate()` (line 402) uses metrics computed **on moving samples only**
(`run_metrics`, line 215). Standstill slew chatter is logged separately.

| Bin | Rule |
|---|---|
| infeasible | prior η > 1 |
| governed | governor or actuator active on more than 5% of samples (γ̂ not computed, written as 0) |
| poor_track | `‖e_v‖_rms/V0 > 5%` |
| tracks | otherwise |

A point is **linear** if and only if it `tracks` and has γ̂ < 1.

**γ̂.** `window_gamma()` (line 353) works on 2 s windows of the flown trajectory, cut from the
recorded 1 kHz time vector. It replays the window from the recorded state with the
reconstructed wrench `M_ff(t)` plus probes injected through `Q`:

$$\hat\gamma=\max_{\delta}\frac{\big\|S\big([v_N(M_{ff}+Q\delta)-v_N(M_{ff})]-\tfrac{1}{1+\lambda s}\delta\big)\big\|_2}{\|S\delta\|_2}$$

The probes are multisines in three bands, three amplitudes (fractions of V0) and four axis
sets, plus a step, a chirp, and sines at the γ_lin argmax: 46 replays per window. A probe that
pushes the actuator into limits beyond the baseline is rejected.

γ̂ is a **lower bound** on the incremental gain, because a probe can only find gain. Between
the S1 bracket and the envelope edge, `run_line()` (line 462) log-bisects `Π_a`.
""")

code(r"""
P = read_csv(RES / "s_series" / "s3" / TAG / "s3_points.csv")
bins = ["infeasible", "governed", "poor_track", "tracks"]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
cls = ["transient", "reversal", "creep"]
bottom = np.zeros(3)
for b, c in zip(bins + ["linear"], ["0.6", "C3", "C1", "C0", "C2"]):
    if b == "linear":
        v = [sum(1 for r in P if r["class"] == k and r["linear"] == 1) for k in cls]
        ax[0].scatter(range(3), v, color=c, marker="D", zorder=3, label="linear (tracks & γ̂<1)")
        continue
    v = np.array([sum(1 for r in P if r["class"] == k and r["bin"] == b) for k in cls])
    ax[0].bar(range(3), v, bottom=bottom, color=c, label=b); bottom += v
ax[0].set_xticks(range(3), cls); ax[0].set_title(f"S3 bins ({len(P)} evaluations)"); ax[0].legend(fontsize=7)

T = [r for r in P if r["class"] == "transient" and r["bin"] != "governed"]
for n, c in [(0.0, "C0"), (0.5, "C1"), (-0.5, "C1"), (1.0, "C3"), (-1.0, "C3")]:
    s = [r for r in T if r["nu"] == n]
    ax[1].scatter([r["Pi_a"] for r in s], [r["gamma_hat"] for r in s], s=10, color=c,
                  label=f"|ν|={abs(n):g}" if n >= 0 else None, alpha=0.7)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].axhline(1, color="k", ls="--", lw=1)
ax[1].set_xlabel("Π_a"); ax[1].set_ylabel("γ̂"); ax[1].set_title("transient: γ̂ vs demand"); ax[1].legend(fontsize=7)

Tip = read_csv(RES / "s_series" / "s3" / TAG / "s3_tipping.csv")
tt = [t for t in Tip if t["cls"] == "transient"]
for st, c in [("tips", "C2"), ("linear_to_edge", "C0"), ("nonlinear_from_start", "C3")]:
    v = [sum(1 for t in tt if t["u"] == u and t["status"] == st) for u in sorted({t["u"] for t in tt})]
    ax[2].plot(sorted({t["u"] for t in tt}), v, "o-", color=c, label=st)
ax[2].set_xlabel("u"); ax[2].set_ylabel("lines (all ν, β)"); ax[2].set_title("transient line outcomes"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.show()
print(open(RES / "s_series" / "s3" / TAG / "s3_report.md").read())
""")

md(r"""
**Reading S3** (μ = 0.8, case 2, fixed archived gains).

| Class | Outcome |
|---|---|
| **Transient** | Most lines are *non-linear from the gentlest demand*: γ̂ is just above 1 although tracking is good. Lines that tip do so at `Π_a* ≈ 0.27` (u = 0.1–0.2, ν = 0) and `≈ 0.5` (u = 0.3). Rotation lowers the tipping point. The dominant mechanism is `model`: slip and coupling dynamics that are absent from `L`, not friction saturation. |
| **Pure diagonals (β = 45°, 135°, …), ν = 0** | Governed. Two wheels have zero no-slip speed, and they chatter at the slew limit. |
| **Reversal** | Non-linear: the `stick` mechanism at zero crossings. |
| **Creep and docking** | Fail. Many points are governed. γ̂ at hold is 10–56. |
| **Standstill** | The PID-CT rides the slew limit on 85% of rest ticks. |

Gentle ramps score *worse* than moderate ones, because they spend longer in the low-slip
creep regime.
""")

md(r"""
### 5b · Control experiment — `s_series/s3_control.jl`

Are the large γ̂ values a property of the plant, or an artefact of the pipeline? To check, the
same 36 ND points are run through the same pipeline with no early exit, on two plant sets:
* the base campaign plant (μ = 0.5, case 1);
* the sweep plant (μ = 0.8, case 2).
""")

code(r"""
C = {t: {(r["u"], r["nu"], r["beta_deg"], r["Pi_a"]): r
         for r in read_shards(RES / "s_series" / "s3" / t, "control_shard*.csv")} for t in (BASE_TAG, TAG)}
keys = [k for k in C[BASE_TAG] if C[BASE_TAG][k]["bin"] != "governed" and C[TAG][k]["bin"] != "governed"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for pa, mk in [(0.02, "o"), (0.1, "s")]:
    ks = [k for k in keys if k[3] == pa]
    ax[0].scatter([C[BASE_TAG][k]["gamma_hat"] for k in ks], [C[TAG][k]["gamma_hat"] for k in ks],
                  marker=mk, label=f"Π_a={pa}")
lim_ = [0.1, 10]; ax[0].plot(lim_, lim_, "k-", lw=0.8); ax[0].axhline(1, ls="--", c="0.5"); ax[0].axvline(1, ls="--", c="0.5")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("γ̂, base plant (μ=0.5, case 1)")
ax[0].set_ylabel("γ̂, μ=0.8, case 2"); ax[0].set_title(f"same ND point, both plants ({len(keys)} tracked pairs)"); ax[0].legend()
rows = []
for t in (BASE_TAG, TAG):
    for pa in (0.02, 0.1):
        g = [C[t][k]["gamma_hat"] for k in C[t] if k[3] == pa and C[t][k]["bin"] != "governed"]
        rows.append((t, pa, np.median(g), np.mean(np.array(g) > 1), len(g)))
labels = [f"{'base' if t == BASE_TAG else 'μ0.8 c2'}\nΠ_a={pa}" for t, pa, *_ in rows]
ax[1].bar(range(4), [r[2] for r in rows], color=["C0", "C0", "C3", "C3"])
ax[1].axhline(1, ls="--", c="k", lw=1); ax[1].set_xticks(range(4), labels); ax[1].set_title("median γ̂ (non-governed points)")
plt.tight_layout(); plt.show()
for t, pa, m, f, n in rows:
    print(f"{t:22s} Pi_a={pa:<5} median gamma_hat {m:.2f}  ({f:.0%} > 1, n={n})")
""")

md(r"""
The base-plant medians (about 0.5–0.65) agree with the archived campaign's Tier F median of
0.69, so the pipeline reproduces known results. The excess on the sweep plant is therefore a
property of the plant. **Removing the viscous damping exposes the contact-model mismatch to the
loop.**
""")

# =============================================================================
md(r"""
## 6 · Aggregation and mechanism attribution — [06_s3_aggregate.md](../docs/code/06_s3_aggregate.md)

`s3_aggregate.py` defines the tipping point of each line as `Π_a* = √(lo·hi)`, where:
* `lo` is the largest Π_a evaluated as linear;
* `hi` is the next non-linear Π_a above it.

Each line gets one of three outcomes: `tips`, `linear_to_edge` or `nonlinear_from_start`.
The mechanism at the first non-linear point is assigned by the first rule that applies:

| Order | Mechanism | Rule |
|---|---|---|
| 1 | motor | actuator riding a limit |
| 2 | governor | friction-circle governor active |
| 3 | friction | measured `η_f ≥ 0.9` |
| 4 | stick | reversal class |
| 5 | model | anything else |

Two caveats when reading the report:
* γ̂ = 0 on a governed point means "not computed".
* In creep rows, `gamma_hat_cruise` holds the **hold**-window γ̂.
""")

code(r"""
mech = defaultdict(Counter)
for t in Tip:
    if t["mech"]: mech[t["cls"]][t["mech"]] += 1
fig, ax = plt.subplots(figsize=(7, 3))
ms_ = ["model", "stick", "friction", "motor", "governor"]
left = np.zeros(len(mech))
for m_, c in zip(ms_, ["C0", "C4", "C1", "C3", "C5"]):
    v = np.array([mech[k][m_] for k in mech]); ax.barh(list(mech), v, left=left, color=c, label=m_); left += v
ax.set_xlabel("lines / points"); ax.set_title("mechanism at the first non-linear point"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

# =============================================================================
md(r"""
## 7 · Tier F fixed copy — [07_tierF_fixed.md](../docs/code/07_tierF_fixed.md)

**The bug.** The archived `nonlinearity_analysis/tierF_gamma_probe.jl` assumed that the
campaign baselines were logged at 500 Hz. They are logged at 1 kHz. As a result:
1. each "2 s" window held only 1 s of data (794 windows instead of 387);
2. the recorded feedforward was replayed **stretched 2×** in time;
3. the fidelity check compared samples taken at different times (299 spurious warnings).

**The fix.** The copy `tierF_fixed/tierF_gamma_probe_fixed.jl` makes three changes, each marked
`FIX`:
* it reads `fs_log` from the time vector (lines 379–380);
* it interpolates the feedforward in recorded time (line 295);
* it compares fidelity at equal times (line 312).

Everything else is unchanged.
""")

code(r"""
W = read_csv(RES / "gamma_probe_fixed" / "gamma_fixed_windows.csv")
Ein = [r for r in W if r["excluded"] == 0]
g = np.array([r["gamma_hat"] for r in Ein])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].hist(g, bins=np.geomspace(max(g.min(), 0.05), g.max() * 1.05, 30), color="C0")
ax[0].set_xscale("log"); ax[0].axvline(1, c="k", ls="--"); ax[0].axvline(np.median(g), c="C3", label=f"median {np.median(g):.3f}")
ax[0].set_xlabel("γ̂ per 2 s window (in E)"); ax[0].set_title(f"fixed Tier F: {len(Ein)}/{len(W)} windows in E"); ax[0].legend()
by = defaultdict(list)
for r in Ein: by[r["traj"]].append(r["gamma_hat"])
order = sorted(by, key=lambda k: np.median(by[k]))
ax[1].boxplot([by[k] for k in order], vert=False, labels=order, showfliers=True, flierprops={"markersize": 3})
ax[1].set_xscale("log"); ax[1].axvline(1, c="k", ls="--"); ax[1].tick_params(axis="y", labelsize=7)
ax[1].set_title("per campaign trajectory")
plt.tight_layout(); plt.show()
fid = np.array([r["fidelity"] for r in Ein if not math.isnan(r["fidelity"])])
print(f"median {np.median(g):.3f} (archived 0.685) | p90 {np.quantile(g, 0.9):.2f} (1.97) | max {g.max():.2f} (6.86) | "
      f">1: {np.mean(g > 1):.1%} (30.5%) | fidelity>=5%: {np.sum(fid >= 0.05)} (299) | median fidelity {np.median(fid):.4f}")
""")

md(r"""
**Reading Tier F.** The archived headline survives the fix:
* median γ̂ 0.70, about 31% of windows above 1;
* the above-1 windows lie in the same regimes as before: reversal-dense multisines,
  spin-creep and docking;
* replay fidelity is now clean.

The docking-hold windows drop from 2.8–6.2 to 1.5–1.9. That is still above 1, so docking is
still not certified for linear control.

Note that `coupled_vomega_anchor` and `coupled_vomega_stress` are the same run (combo 12), so
their windows are counted twice.
""")

# =============================================================================
md(r"""
## 8 · Known limitations of the current code (relevant when choosing next steps)

1. **Fixed gains.** λ was tuned at μ = 0.5, case 1. The sweep tests *one* linear design per
   plant set, not the best linear design for each set. γ̂ scales with the bandwidth seen
   through Q, so a gentler λ could enlarge the linear region.
2. **γ̂ is a lower bound.** It comes from finite probes over 2 s windows. The γ_lin argmax
   probes narrow the gap, but they cannot close it.
3. **Roller phase frozen in S2.** The steady state is computed at θ = 0, so the roller ripple
   is outside γ_lin.
4. **Static normal loads.** The plant has no dynamic load transfer, so the COM sweep changes
   which wheel binds but not how loads transfer during acceleration.
5. **Coarse β grid in S3.** S3 uses 45° steps. The diagonal chatter feature is sharp in β, and a
   15° refinement around 45° would resolve it.
6. **Only one plant set swept** (plus the base plant as a control). The μ, COM and χ̂ axes from
   `plan.tex` are not yet covered.
7. **Creep and hold are dominated by the slew limiter.** The linear loop chatters against the
   pre-sliding spring. That is a controller and actuator interaction, separate from the
   plant's own nonlinearity, so it needs its own treatment (dead-band, a hold mode, or an
   observer-based hold).
""")

md(r"""
## 9 · Reproducing every number here

The commands below are run from `NonDimensionalAnalysis/` with Julia 1.12 and the lean
`Project.toml`.

```bash
export MECANUM_JULIA_PROJECT=$PWD; JL=~/.juliaup/bin/julia
$JL --project=. -t 24 $PWD/s_series/s1_utilisation.jl --mu 0.8 --case 2        # ~2 s
$JL --project=. -t 24 $PWD/s_series/s2_cruise_linearity.jl --mu 0.8 --case 2    # ~12 s
s_series/run_s3.sh 0.8 2                                                       # ~1.3 h, 24 processes
python3 s_series/s3_aggregate.py results/s_series/s3/mu0.80_case2_com1.0
for k in 0 1 2 3 4 5; do $JL --project=. -t 1 $PWD/s_series/s3_control.jl --mu 0.5 --case 1 --shard $k --nshards 6 & done
$JL --project=. -t 24 $PWD/tierF_fixed/tierF_gamma_probe_fixed.jl                # ~67 min
$JL --project=. tierF_fixed/summarize_fixed.jl
python3 notebooks/_build_notebook.py                                           # rebuild this notebook
```

The base-plant control run also needs `s1_mu0.50_case1_com1.0_edges.csv`. To produce it, run
S1 with `--mu 0.5 --case 1`.

Always give the script as an **absolute path**. If the path is relative, the main guard is
skipped and the script does nothing.
""")

# =============================================================================
# build + execute
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as _plt

ns = {"__name__": "__main__"}
os.chdir(HERE)
nb_cells = []
count = 0
for kind, src in cells:
    lines = src.splitlines(keepends=True)
    if kind == "markdown":
        nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        continue
    count += 1
    outputs = []
    buf = io.StringIO()
    shown = []
    def _show(*a, **k):
        fig = _plt.gcf(); b = io.BytesIO(); fig.savefig(b, format="png", bbox_inches="tight")
        shown.append(base64.b64encode(b.getvalue()).decode()); _plt.close(fig)
    _plt.show = _show
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"<cell {count}>", "exec"), ns)
    except Exception:
        tb = traceback.format_exc(); print(tb, file=sys.stderr)
        outputs.append({"output_type": "error", "ename": "Error", "evalue": "see traceback",
                        "traceback": tb.splitlines()})
    text = buf.getvalue()
    if text:
        outputs.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})
    for png in shown:
        outputs.append({"output_type": "display_data", "data": {"image/png": png, "text/plain": ["<Figure>"]},
                        "metadata": {}})
    nb_cells.append({"cell_type": "code", "execution_count": count, "metadata": {},
                     "outputs": outputs, "source": lines})

nb = {"cells": nb_cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
out = HERE / "code_walkthrough.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out} ({len(nb_cells)} cells, {count} executed)")
