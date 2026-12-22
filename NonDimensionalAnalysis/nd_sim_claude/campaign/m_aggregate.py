#!/usr/bin/env python3
"""Concatenate shard CSVs into m_windows.csv / m_runs.csv, add log10 columns and the
decision-window flag, and write m_summary.md.  Standard library only (pandas is not
installed on this machine).  Usage: m_aggregate.py [--smoke] [--res DIR]
DIR defaults to the first M-series results; run_campaign.jl now writes to results/m_series_claude/v2."""
import csv, glob, math, os, re, statistics as st, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results", "m_series_claude"))
smoke = "--smoke" in sys.argv
if "--res" in sys.argv:
    RES = os.path.abspath(sys.argv[sys.argv.index("--res") + 1])
sfx = "_smoke" if smoke else ""
LOGCOLS = ["Pia_cmd", "Pia_ach", "Pic_max", "u_mean", "Vstar_max", "gamma_hat", "gamma_lin", "etaf_peak",
           "eta_prior_peak", "slip_peak_over_vstr"]


def load(kind):
    files = sorted(glob.glob(os.path.join(RES, "*", f"{kind}_shard*{sfx}.csv")))
    if not smoke:
        files = [f for f in files if "_smoke" not in os.path.basename(f)]
    rows, header = [], None
    for f in files:
        with open(f) as fh:
            lines = [l for l in fh if not l.startswith("#")]
        rd = csv.DictReader(lines)
        header = header or rd.fieldnames
        rows += list(rd)
    return rows, header, files


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def write(path, rows, cols):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


V0_REST = 0.0045                       # ND; windows at the 0.05 m/s reference-speed floor are rest
FID_MAX = 0.01
QS = re.compile(r"^(cruise|hold|q\d)")    # quasi-steady phases: octagon cruise, holds, ellipse quarters
CELLS = ["lin<1,hat<1", "lin<1,hat>1", "lin>=1,hat<1", "lin>=1,hat>1"]


def add_gamma_cols(r, hat="gamma_hat"):
    """rho = gamma_hat / gamma_lin and the (gamma_lin, gamma_hat) >< 1 cell."""
    g, l = num(r.get(hat)), num(r.get("gamma_lin"))
    ok = not math.isnan(g) and not math.isnan(l) and l > 0
    r["rho"] = f"{g / l:.8g}" if ok else "NaN"
    r["gamma_cell"] = (f"lin{'<1' if l < 1 else '>=1'},hat{'>1' if g > 1 else '<1'}") if ok else "NaN"


def q90(v):
    v = sorted(v)
    return v[min(len(v) - 1, int(math.ceil(0.9 * len(v))) - 1)]


def rho_tables(rows, keys, title):
    gr = defaultdict(list)
    for r in rows:
        if r["rho"] != "NaN":
            gr[tuple(r[k] for k in keys)].append(r)
    body = []
    for k in sorted(gr):
        v = gr[k]
        rho = [num(r["rho"]) for r in v]
        n = len(v)
        body.append((*k, n, f"{st.median(rho):.3f}", f"{q90(rho):.3f}",
                     *[sum(r["gamma_cell"] == c for r in v) for c in CELLS]))
    return f"## {title}\n\n" + table(list(keys) + ["n", "rho med", "rho p90"] + CELLS, body)


def table(head, body):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(out) + "\n\n"


W, wcols, wf = load("windows")
R, rcols, rf = load("runs")
if not W:
    sys.exit("no shard files found")
for r in W:
    for c in LOGCOLS:
        v = num(r.get(c))
        r["log10_" + c] = f"{math.log10(v):.8g}" if v > 0 else "NaN"
    if "protocol" in r:          # windows classified before scoring; rest rows carry rest-protocol values
        r["decision_window"] = int(r["bin"] != "run_failed")
    else:
        r["decision_window"] = int(not (r["family"] == "coupled_vomega" and r["win_label"] == "rest")
                                   and r["bin"] != "run_failed")
for r in W:
    add_gamma_cols(r)
    if "win_class" in r:
        r["motion_window"] = int(r["decision_window"] == 1 and r["win_class"] == "motion" and r["mixed"] != "1")
    else:
        r["motion_window"] = int(r["decision_window"] == 1 and num(r["V0w_star"]) > V0_REST)
    r["quasi_steady"] = int(bool(QS.match(r["win_label"])))
write(os.path.join(RES, f"m_windows{sfx}.csv"), W,
      [c for c in wcols if c not in ("rho", "gamma_cell")] + ["log10_" + c for c in LOGCOLS]
      + ["decision_window", "rho", "gamma_cell", "motion_window", "quasi_steady"])
write(os.path.join(RES, f"m_runs{sfx}.csv"), R, rcols)

D = [r for r in W if r["decision_window"] == 1]
bad = [r for r in R if r["status"] != "ok"]
bins = sorted({r["bin"] for r in D})
out = [f"# M-series summary{' (smoke)' if smoke else ''}\n\n",
       f"{len(R)} run rows, {len(W)} window rows from {len(wf)} shard files; {len(D)} decision windows.\n\n",
       f"Failed runs: {len(bad)}\n\n"]
if bad:
    out.append(table(["run_id", "com", "status"], [(r["run_id"], r["com_label"], r["status"]) for r in bad]))
out.append("## Bin counts (decision windows)\n\n")
cnt = defaultdict(lambda: defaultdict(int))
for r in D:
    cnt[(r["family"], r["com_label"])][r["bin"]] += 1
out.append(table(["family", "com"] + bins, [(f, c, *[cnt[(f, c)][b] for b in bins]) for (f, c) in sorted(cnt)]))
new = "win_class" in wcols
out.append("## gamma_hat median / p90 per family x COM (" + ("motion windows" if new else "decision windows") + ")\n\n")
gg = defaultdict(list)
for r in ([r for r in D if r["motion_window"] == 1] if new else D):
    g = num(r["gamma_hat"])
    if not math.isnan(g):
        gg[(r["family"], r["com_label"])].append(g)
rows = []
for k in sorted(gg):
    v = sorted(gg[k])
    p90 = v[min(len(v) - 1, int(math.ceil(0.9 * len(v))) - 1)]
    rows.append((*k, len(v), f"{st.median(v):.4f}", f"{p90:.4f}"))
out.append(table(["family", "com", "n", "median", "p90"], rows))
M = [r for r in D if r["motion_window"] == 1]
MF = [r for r in M if num(r["fid"]) < FID_MAX]
if new:
    for name, sel in (("spin windows (motion protocol)", [r for r in D if r["win_class"] == "spin" and r["mixed"] != "1"]),
                      ("rest windows (rest protocol)", [r for r in D if r["win_class"] == "rest" and r["mixed"] != "1"]),
                      ("mixed windows (widened dwells, kept apart)", [r for r in D if r["mixed"] == "1"])):
        if sel:
            for r in sel:
                r["phase"] = re.sub(r"(_\d+_.*|\.t\d+of\d+)$", "", r["win_label"])
            out.append(rho_tables(sel, ["family", "phase", "win_class"], f"rho and 2x2 cells, {name}"))
out.append("rho = gamma_hat / gamma_lin; gamma_lin is taken at the window-start state only, so use medians. "
           "gamma_hat is a maximum over a finite probe set (a lower bound on the supremum).\n\n")
out.append(f"Motion windows: {len(M)}; with fid < {FID_MAX}: {len(MF)}; quasi-steady among motion: "
           f"{sum(r['quasi_steady'] for r in M)}.\n\n")
out.append(rho_tables(MF, ["family", "com_label"], f"rho and 2x2 cells, motion windows with fid < {FID_MAX}"))
out.append(rho_tables(M, ["family"], "rho and 2x2 cells, all motion windows"))
out.append(rho_tables([r for r in M if r["quasi_steady"]], ["family"], "rho and 2x2 cells, quasi-steady motion windows"))
out.append(rho_tables([r for r in M if not r["quasi_steady"]], ["family"], "rho and 2x2 cells, transient motion windows"))
rest_files = [f for f in glob.glob(os.path.join(RES, "rest", "*", f"rest_windows_shard*{sfx}.csv"))
              if smoke or "_smoke" not in os.path.basename(f)]
RW = []
for f in sorted(rest_files):
    with open(f) as fh:
        RW += list(csv.DictReader([l for l in fh if not l.startswith("#")]))
if RW:
    for r in RW:
        add_gamma_cols(r, hat="gamma_hat_rest")
    write(os.path.join(RES, f"m_rest_windows{sfx}.csv"), RW,
          [c for c in RW[0] if c not in ("rho", "gamma_cell")] + ["rho", "gamma_cell"])
    out.append(rho_tables(RW, ["win_label", "family"], "rho and 2x2 cells, rest protocol windows"))
out.append("## Window length W_s (decision windows)\n\n")
ww = defaultdict(list)
for r in D:
    ww[r["family"]].append(num(r["W_s"]))
out.append(table(["family", "n", "min", "median", "max"],
                 [(f, len(v), f"{min(v):.3f}", f"{st.median(v):.3f}", f"{max(v):.3f}") for f, v in sorted(ww.items())]))
ws = [num(r["wall_sim_s"]) for r in R]
wv = [num(r["wall_s"]) for r in W if not math.isnan(num(r["wall_s"]))]
out.append("## Timing\n\n")
out.append(f"- per simulation (s): median {st.median(ws):.1f}, max {max(ws):.1f}\n")
out.append(f"- per window incl. metrics and gamma-hat (s): median {st.median(wv):.1f}, mean {st.mean(wv):.1f}, max {max(wv):.1f}\n")
out.append(f"- single-core totals: simulations {sum(ws) / 3600:.2f} h, windows {sum(wv) / 3600:.2f} h\n")
text = "".join(out)
open(os.path.join(RES, f"m_summary{sfx}.md"), "w").write(text)
print(text)
