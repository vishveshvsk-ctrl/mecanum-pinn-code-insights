# p1 sweep tables: mean scores and paired H-inf / ASMC vs PID-CT at each p1 level, both tunings.
import glob, csv, os, numpy as np
from scipy.stats import wilcoxon
H = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(0)
SC = ("0.1", "0.3", "0.5", "0.7", "1.0")
ANCHOR = "coupled_vomega_anchor"
def load(path, lab=None):
    d = {}
    for f in glob.glob(os.path.join(H, path, "runs_seed*.csv")):
        for r in csv.DictReader(open(f)):
            if r["ok"] == "true": d.setdefault(lab or r["controller"], {})[(r["trajectory"], int(r["noise_seed"]))] = float(r["score"])
    return d
def short(l): return l.replace("(s5)","").replace("(s4)","").replace("(s3)","").replace("(s2)","").replace(" nt"," nt").strip()
def cell(tuning, scale, tier):
    d = {}
    if tuning == "nom" and scale == "1.0":
        for l, v in load(f"runs_eskf_{tier}").items(): d[l] = v
        hs = [load(f"runs_eskf_hinfc{k}_{tier}", "H").get("H", {}) for k in (1,2,3,4)]
    else:
        for l, v in load(f"runs_p1sweep/{tuning}_p{scale}_base_{tier}").items(): d[l] = v
        hs = [load(f"runs_p1sweep/{tuning}_p{scale}_h{k}_{tier}", "H").get("H", {}) for k in (1,2,3,4)]
    keep = {}
    for l, v in d.items():
        k = ("ASMC ct" if l.startswith("ASMC ct") else "ASMC nt" if l.startswith("ASMC nt") else
             "PID-CT ct" if l.startswith("PID-CT ct") else "PID-CT nt" if l.startswith("PID-CT nt") else None)
        if k: keep[k] = v
    if all(hs):
        keep["H-inf (4-seed mean)"] = {key: float(np.mean([h[key] for h in hs])) for key in hs[0]}
        for i, h in enumerate(hs, 1): keep[f"H-inf s{i}"] = h
    return keep
def cmp(d, a, b, trajs):
    ds = np.array([[d[a][(t, s)] - d[b][(t, s)] for s in range(101, 106)] for t in trajs]); dj = ds.mean(1)
    boot = np.array([dj[rng.integers(0, len(dj), len(dj))].mean() for _ in range(5000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = wilcoxon(dj, method="exact").pvalue if np.any(dj != 0) else 1.0
    return dj.mean(), lo, hi, int((dj > 0).sum()), len(dj), p
out = ["# p1 (drivetrain damping) sweep, frozen corrected ESKF", "",
       "Plant AND every controller model (ASMC/PI-FF d_eff, H-inf design plant) get the same p1 at each level (matched); gains fixed at tuned values; ESKF frozen (does not use p1). 'nom' = controllers tuned at 1.0x p1;",
       "'p1' = controllers retuned at 0.1x p1 (best seed per controller by 0.1x tuning score). Lower score is better.",
       "Paired differences: unit = trajectory (mean over noise seeds 101-105), exact Wilcoxon, cluster bootstrap 95% CI; d>0 = first worse.", ""]
NAMES = ["ASMC ct", "ASMC nt", "PID-CT ct", "PID-CT nt", "H-inf (4-seed mean)"]
for tier, lab in (("train", "Tuning set (14 trajectories)"), ("test", "Test set (8 trajectories)")):
    out += [f"## Mean score, {lab}", "", "| tuning | controller | " + " | ".join(f"{s}x" for s in SC) + " |", "|---|---|" + "---|" * len(SC)]
    C = {(t, s): cell(t, s, tier) for t in ("nom", "p1") for s in SC}
    for t in ("nom", "p1"):
        for n in NAMES:
            row = [f"{np.mean(list(C[(t,s)][n].values())):.4f}" if n in C[(t,s)] else "-" for s in SC]
            out.append(f"| {t} | {n} | " + " | ".join(row) + " |")
    out.append("")
    if tier == "train":
        out += ["### H-inf optimiser-seed spread (mean score)", "", "| tuning | seed | " + " | ".join(f"{s}x" for s in SC) + " |", "|---|---|" + "---|" * len(SC)]
        for t in ("nom", "p1"):
            for k in (1,2,3,4):
                out.append(f"| {t} | s{k} | " + " | ".join(f"{np.mean(list(C[(t,s)][f'H-inf s{k}'].values())):.4f}" if f"H-inf s{k}" in C[(t,s)] else "-" for s in SC) + " |")
        out.append("")
D = {tier: {(t, s): cell(t, s, tier) for t in ("nom", "p1") for s in SC} for tier in ("train", "test")}
trs = {tier: sorted({k[0] for k in next(iter(D[tier][("nom", "1.0")].values()))}) for tier in D}
for tier in ("train", "test"):
    sets = [("Tuning (14)", trs["train"])] if tier == "train" else [("Test (8)", trs["test"]), ("Test without anchor (7)", [x for x in trs["test"] if x != ANCHOR])]
    for sname, trajs in sets:
        out += [f"## Paired differences, {sname}", "", "| tuning | p1 | comparison | mean diff [95% CI] | d>0 | Wilcoxon p |", "|---|---|---|---|---|---|"]
        for t in ("nom", "p1"):
            for s in SC:
                d = D[tier][(t, s)]
                for a, b in (("H-inf (4-seed mean)", "PID-CT nt"), ("H-inf (4-seed mean)", "PID-CT ct"), ("ASMC nt", "PID-CT nt"), ("ASMC ct", "PID-CT ct")):
                    if a in d and b in d:
                        m, lo, hi, pos, n, p = cmp(d, a, b, trajs)
                        out.append(f"| {t} | {s}x | {a} - {b} | {m:+.4f} [{lo:+.4f}, {hi:+.4f}] | {pos}/{n} | {p:.2g} |")
        out.append("")
open(os.path.join(H, "STATS_p1.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out[:60]))
