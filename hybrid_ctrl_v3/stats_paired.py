#!/usr/bin/env python3
"""Paired statistics as in the supplement (S9.2, Table S12), on the corrected campaign.

Unit of inference = trajectory: d_j = mean over noise seeds 101-105 of (J_ctrl - J_ref).
Reported per comparison: mean d [95% CI, cluster bootstrap over trajectories, 20000 resamples],
number of trajectories with d>0, exact two-sided Wilcoxon signed-rank p, exact sign-test p,
run-level count of runs with J_ctrl > J_ref. Sets: tuning (14), test (8), test without the
coupled-vomega anchor (7, it repeats a tuning trajectory).  Writes STATS_paired.md.
  python3 hybrid_ctrl_v3/stats_paired.py
"""
import csv, glob, os
import numpy as np
from scipy.stats import wilcoxon, binomtest

H = os.path.dirname(os.path.abspath(__file__))
ANCHOR = "coupled_vomega_anchor"
rng = np.random.default_rng(0)

def load(pattern, label=None):
    rows = []
    for f in sorted(glob.glob(os.path.join(H, pattern, "runs_seed*.csv"))):
        for r in csv.DictReader(open(f)):
            if r["ok"] == "true":
                rows.append((label or r["controller"], r["trajectory"], int(r["noise_seed"]), float(r["score"])))
    return rows

def table(tier):
    d = {}
    for lab, tr, ns, sc in load(f"runs_eskf_{tier}"):
        d.setdefault(lab, {})[(tr, ns)] = sc
    for k in (1, 2, 3, 4):
        p = f"runs_eskf_hinfnt{'' if k == 2 else k}_{tier}"
        if os.path.isdir(os.path.join(H, p)):
            rows = load(p, f"H-inf nt (s{k})")
            if len({(r[1], r[2]) for r in rows}) == (70 if tier == "train" else 40):
                d.setdefault(f"H-inf nt (s{k})", {}).update({(r[1], r[2]): r[3] for r in rows})
    for k in (1, 2, 3, 4):
        p = f"runs_eskf_hinfc{k}_{tier}"
        if os.path.isdir(os.path.join(H, p)):
            rows = load(p, f"H-inf c (s{k})")
            if len({(r[1], r[2]) for r in rows}) == (70 if tier == "train" else 40):
                d.setdefault(f"H-inf c (s{k})", {}).update({(r[1], r[2]): r[3] for r in rows})
    cs = [d[f"H-inf c (s{k})"] for k in (1, 2, 3, 4) if f"H-inf c (s{k})" in d]
    if len(cs) == 4:
        d["H-inf c (4-seed mean)"] = {key: float(np.mean([c[key] for c in cs])) for key in cs[0]}
    rows = load(f"runs_eskf_hinf_{tier}", "H-inf ESKF-tuned")
    if rows:
        d["H-inf ESKF-tuned"] = {(r[1], r[2]): r[3] for r in rows}
    return d

def compare(d, a, b, trajs):
    ks = [(t, s) for t in trajs for s in range(101, 106)]
    ds = np.array([[d[a][(t, s)] - d[b][(t, s)] for s in range(101, 106)] for t in trajs])
    dj = ds.mean(1)
    boot = np.array([dj[rng.integers(0, len(dj), len(dj))].mean() for _ in range(20000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pos = int((dj > 0).sum()); n = len(dj)
    pw = wilcoxon(dj, method="exact").pvalue if np.any(dj != 0) else 1.0
    ps = binomtest(pos, n, 0.5).pvalue
    return dj.mean(), lo, hi, pos, n, pw, ps, int((ds > 0).sum()), ds.size

def fmt_p(p): return f"{p:.2g}"

out = ["# Paired comparison, frozen corrected ESKF (counterpart of supplement Table S12)", "",
       "Unit: trajectory. d_j = mean over noise seeds 101-105 of J_ctrl - J_ref (lower J is better, so d>0 means the",
       "first controller is worse). 95% CI: cluster bootstrap over trajectories, 20 000 resamples. Wilcoxon and sign",
       "test are exact, two-sided. Run-level: runs with J_ctrl > J_ref. Test(7) drops the coupled-vomega anchor.", ""]
GROUPS = {"noisy-tuned (like for like), H-inf = mean of 4 optimiser seeds (refit weights)": ("H-inf c (4-seed mean)", "ASMC nt(s4)", "PID-CT nt(s4)"),
          "clean-tuned PI-FF / ASMC vs noisy-tuned H-inf (4-seed mean)": ("H-inf c (4-seed mean)", "ASMC ct(s5)", "PID-CT ct(s3)")}
for tier in ("train", "test"):
    pass
D = {t: table(t) for t in ("train", "test")}
def sets(d_train, d_test):
    tr = sorted({k[0] for k in next(iter(d_train.values()))})
    te = sorted({k[0] for k in next(iter(d_test.values()))})
    return [("Tuning (14)", "train", tr), ("Test (8)", "test", te), ("Test without anchor (7)", "test", [t for t in te if t != ANCHOR])]
S = sets(D["train"], D["test"])
for gname, (h, asmc, pi) in GROUPS.items():
    out += [f"## {gname}", "", "| Set | Difference | Mean [95% CI] | d_j > 0 | Wilcoxon p | sign p | Run-level |", "|---|---|---|---|---|---|---|"]
    for sname, tier, trajs in S:
        for a, b in ((h, pi), (asmc, pi), (asmc, h)):
            if a not in D[tier] or b not in D[tier]: continue
            m, lo, hi, pos, n, pw, ps, rp, rn = compare(D[tier], a, b, trajs)
            out.append(f"| {sname} | {a} - {b} | {m:+.4f} [{lo:+.4f}, {hi:+.4f}] | {pos}/{n} | {fmt_p(pw)} | {fmt_p(ps)} | {rp}/{rn} |")
    out.append("")
# robustness over the four H-inf optimiser seeds and the ESKF-tuned variant, against noisy-tuned PID-CT
out += ["## H-inf optimiser seeds (noisy-tuned) vs PID-CT noisy-tuned (s4)", "",
        "| H-inf | Set | Mean [95% CI] | d_j > 0 | Wilcoxon p | Run-level |", "|---|---|---|---|---|---|"]
for lab in ("H-inf c (s1)", "H-inf c (s2)", "H-inf c (s3)", "H-inf c (s4)", "H-inf c (4-seed mean)", "H-inf nt (s2)", "H-inf ESKF-tuned"):
    for sname, tier, trajs in S:
        if lab in D[tier]:
            m, lo, hi, pos, n, pw, ps, rp, rn = compare(D[tier], lab, "PID-CT nt(s4)", trajs)
            out.append(f"| {lab} | {sname} | {m:+.4f} [{lo:+.4f}, {hi:+.4f}] | {pos}/{n} | {fmt_p(pw)} | {rp}/{rn} |")
means = ["", "## Mean score over all runs", "", "| config | train (70 runs) | test (40 runs) |", "|---|---|---|"]
for lab in sorted(set(D["train"]) & set(D["test"])):
    means.append(f"| {lab} | {np.mean(list(D['train'][lab].values())):.4f} | {np.mean(list(D['test'][lab].values())):.4f} |")
open(os.path.join(H, "STATS_paired.md"), "w").write("\n".join(out + means) + "\n")
print("\n".join(out + means))
