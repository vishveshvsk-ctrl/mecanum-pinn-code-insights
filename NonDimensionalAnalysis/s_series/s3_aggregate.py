#!/usr/bin/env python3
"""Aggregate S3 shard CSVs into tipping points and a motion-class table.

Usage: python3 s_series/s3_aggregate.py results/s_series/s3/<tag>
Writes <dir>/s3_points.csv (all evaluations), s3_tipping.csv (one row per line)
and s3_report.md.

Tipping point along a line (fixed class, u, nu, beta; increasing Pi_a):
  the geometric mean of the largest Pi_a evaluated "linear" (bin == tracks and
  gamma_hat < 1) and the smallest Pi_a evaluated "not linear" above it.
Mechanism at the first non-linear point (in order of precedence):
  motor        actuator riding a voltage/current/slew limit on > 5% of moving samples
  governor     friction-circle governor active (g < 1 or guard) on > 5% of PID ticks
  friction     measured peak friction utilisation eta_f >= 0.9
  stick        reversal class with gamma_hat > 1 below eta_f 0.9 (pre-sliding / Stribeck)
  model        gamma_hat > 1 or poor tracking with eta_f < 0.9 (mismatch to the no-slip model,
               i.e. creep / coupling dynamics the design model does not contain)
"""
import csv, glob, math, os, statistics, sys
from collections import defaultdict

d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, "*_shard*.csv"))):
    if f.endswith("_smoke.csv"):
        continue
    with open(f) as fh:
        rows.extend(csv.DictReader(fh))
num = lambda r, k: float(r[k]) if r[k] not in ("", "NaN", "nan") else math.nan
for r in rows:
    for k in ("u", "nu", "Pi_a", "gamma_hat", "gamma_hat_cruise", "gamma_lin_nd", "ev_nd", "ride", "gov_active",
              "guard", "etaf_peak", "slip_over_vstr", "fid_max", "rest_chatter", "eta_prior", "wall_s"):
        r[k] = num(r, k)
    r["beta_deg"] = int(r["beta_deg"]); r["linear"] = r["linear"] == "1"

with open(os.path.join(d, "s3_points.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def mechanism(r):
    if r["bin"] == "governed":
        return "motor" if r["ride"] > 0.05 else "governor"
    if r["etaf_peak"] >= 0.9:
        return "friction"
    if r["class"] == "reversal":
        return "stick"
    return "model"

lines = defaultdict(list)
for r in rows:
    if r["bin"] in ("infeasible", "out_of_range", "run_failed"):
        continue
    lines[(r["class"], r["u"], r["nu"], r["beta_deg"])].append(r)

tip = []
for key, rs in sorted(lines.items()):
    cls, u, nu, b = key
    rs.sort(key=lambda r: r["Pi_a"])
    if cls == "creep":
        r = rs[0]
        tip.append(dict(cls=cls, u=u, nu=nu, beta=b, status="linear" if r["linear"] else "nonlinear",
                        pia_star=math.nan, lo=math.nan, hi=math.nan,
                        mech="" if r["linear"] else mechanism(r), gamma=r["gamma_hat"],
                        gamma_hold=r["gamma_hat_cruise"], etaf=r["etaf_peak"], ev=r["ev_nd"]))
        continue
    lin = [r for r in rs if r["linear"]]
    non = [r for r in rs if not r["linear"]]
    if not non:
        status, lo, hi, m, g = "linear_to_edge", rs[-1]["Pi_a"], math.nan, "", max(r["gamma_hat"] for r in rs)
    elif not lin:
        status, lo, hi, m, g = "nonlinear_from_start", math.nan, rs[0]["Pi_a"], mechanism(rs[0]), rs[0]["gamma_hat"]
    else:
        lo = max(r["Pi_a"] for r in lin)
        above = [r for r in non if r["Pi_a"] > lo]
        first = min(above, key=lambda r: r["Pi_a"]) if above else None
        if first is None:
            status, hi, m, g = "linear_to_edge", math.nan, "", max(r["gamma_hat"] for r in lin)
        else:
            status, hi, m, g = "tips", first["Pi_a"], mechanism(first), first["gamma_hat"]
    star = math.sqrt(lo * hi) if status == "tips" else math.nan
    tip.append(dict(cls=cls, u=u, nu=nu, beta=b, status=status, pia_star=star, lo=lo, hi=hi, mech=m,
                    gamma=g, gamma_hold=math.nan, etaf=max(r["etaf_peak"] for r in rs),
                    ev=max(r["ev_nd"] for r in rs)))

with open(os.path.join(d, "s3_tipping.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(tip[0].keys())); w.writeheader(); w.writerows(tip)

def med(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return statistics.median(xs) if xs else math.nan

def fmt(x, p=3):
    return "–" if (x is None or (isinstance(x, float) and math.isnan(x))) else f"{x:.{p}f}"

out = []
P = out.append
P(f"# S3 — closed-loop tipping points ({os.path.basename(d.rstrip('/'))})\n")
bins = defaultdict(int)
for r in rows:
    bins[(r["class"], r["bin"])] += 1
P(f"{len(rows)} evaluations, {len(tip)} lines/points. Wall time per evaluation: median "
  f"{fmt(med([r['wall_s'] for r in rows]), 0)} s.\n")
P("| class | infeasible | governed | poor_track | tracks | linear (tracks & gamma<1) |")
P("|---|---|---|---|---|---|")
for cls in ("transient", "reversal", "creep"):
    n_lin = sum(1 for r in rows if r["class"] == cls and r["linear"])
    P(f"| {cls} | {bins[(cls,'infeasible')]} | {bins[(cls,'governed')]} | {bins[(cls,'poor_track')]} | "
      f"{bins[(cls,'tracks')]} | {n_lin} |")
P("")

for cls in ("transient", "reversal"):
    T = [t for t in tip if t["cls"] == cls]
    if not T:
        continue
    P(f"## {cls}: tipping acceleration demand Pi_a* (median over beta)\n")
    us = sorted({t["u"] for t in T}); nus = sorted({t["nu"] for t in T}, key=lambda x: (abs(x), x))
    P("| u \\ nu | " + " | ".join(f"{n:+.2f}" for n in nus) + " |")
    P("|---|" + "---|" * len(nus))
    for u in us:
        cells = []
        for n in nus:
            s = [t for t in T if t["u"] == u and t["nu"] == n]
            if not s:
                cells.append("–"); continue
            tips = [t["pia_star"] for t in s if t["status"] == "tips"]
            n_edge = sum(t["status"] == "linear_to_edge" for t in s)
            n_start = sum(t["status"] == "nonlinear_from_start" for t in s)
            c = fmt(med(tips)) if tips else ""
            tag = []
            if n_edge: tag.append(f"{n_edge}L")
            if n_start: tag.append(f"{n_start}N")
            cells.append((c + (" (" + ",".join(tag) + ")" if tag else "")) or "–")
        P(f"| {u:.2f} | " + " | ".join(cells) + " |")
    P("\n(nL = lines linear up to the S1 envelope edge, nN = non-linear already at the gentlest demand.)\n")
    mech = defaultdict(int)
    for t in T:
        if t["mech"]:
            mech[t["mech"]] += 1
    P("Mechanism at the tipping point: " + ", ".join(f"{k} {v}" for k, v in sorted(mech.items(), key=lambda x: -x[1])) + "\n")
    P("By direction (median Pi_a* over u, nu; lines that tip):\n")
    P("| beta | " + " | ".join(str(b) for b in range(0, 360, 45)) + " |")
    P("|---|" + "---|" * 8)
    P("| Pi_a* | " + " | ".join(fmt(med([t["pia_star"] for t in T if t["beta"] == b and t["status"] == "tips"]))
                              for b in range(0, 360, 45)) + " |\n")

C = [t for t in tip if t["cls"] == "creep"]
if C:
    P("## creep / docking (V0 = k * v_str)\n")
    P("| k | nu | n | linear | gamma_hat median / max | hold gamma_hat median | eta_f peak max |")
    P("|---|---|---|---|---|---|---|")
    for k in sorted({t["u"] for t in C}):
        for n in sorted({t["nu"] for t in C}):
            s = [t for t in C if t["u"] == k and t["nu"] == n]
            if not s:
                continue
            P(f"| {k:g} | {n:+.1f} | {len(s)} | {sum(t['status']=='linear' for t in s)} | "
              f"{fmt(med([t['gamma'] for t in s]))} / {fmt(max(t['gamma'] for t in s))} | "
              f"{fmt(med([t['gamma_hold'] for t in s]))} | {fmt(max(t['etaf'] for t in s))} |")
    P("")
P(f"Standstill chatter (fraction of rest ticks riding the slew limit): median "
  f"{fmt(med([r['rest_chatter'] for r in rows]))}.")
P(f"Replay fidelity (worst window per point): median {fmt(med([r['fid_max'] for r in rows]))}.")
with open(os.path.join(d, "s3_report.md"), "w") as fh:
    fh.write("\n".join(out) + "\n")
print("\n".join(out))
