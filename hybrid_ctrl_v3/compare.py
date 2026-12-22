#!/usr/bin/env python3
"""Compare corrected-code optima with the previously reported hybrid_ctrl_v2 results.
Writes RESULTS.md next to this file.

A gain is flagged as changed when |mean_corrected - mean_previous| exceeds the larger of the two
seed ranges (max - min). Safe to run while the campaign is in progress."""
import json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "..", "hybrid_ctrl_v2")
CTRL = {"pid": ("PID-CT", "pid_v2_ct", ["lam_inner_x", "lam_inner_y", "lam_inner_psi"]),
        "asmc": ("ASMC", "asmc_v2", ["lam_x_max", "lam_y_max", "lam_psi_max", "rho_auth"])}
SOURCES = [("previous", lambda c: os.path.join(V2, "runs_%s_v3" % c)),
           ("corrected", lambda c: os.path.join(HERE, "runs_" + c))]


def load(root, label, noise):
    out = []
    for s in range(1, 6):
        p = os.path.join(root, "seed%d" % s, "%s_%s" % (label, noise), "best_config.json")
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


lines = ["# ASMC and PID-CT optima: previous results vs corrected code", ""]
for noise, nseeds in (("clean", 5), ("noisy", 4)):
    for key, (name, label, gains) in CTRL.items():
        runs = {src: load(f(key), label, noise) for src, f in SOURCES}
        lines += ["## %s, %s feedback" % (name, noise), ""]
        if noise == "noisy":
            lines += ["Warm-started from the same seed's clean optimum (BOBYQA only), as in v2.", ""]
        lines += ["| value | " + " | ".join("%s (%d/%d)" % (s, len(r), nseeds) for s, r in runs.items())
                  + " | corrected vs previous | beyond seed spread |", "|---" * 5 + "|"]
        for g in ["score"] + gains:
            cells, stats = [], {}
            for src, r in runs.items():
                if not r:
                    cells.append("pending")
                    continue
                v = [c["best_score"] if g == "score" else c["best_gains"][g] for c in r]
                best = min(r, key=lambda c: c["best_score"])
                bv = best["best_score"] if g == "score" else best["best_gains"][g]
                stats[src] = (st.mean(v), max(v) - min(v))
                cells.append("%.4g (%.4g to %.4g)" % (bv, min(v), max(v)))
            if "previous" in stats and "corrected" in stats:
                d = stats["corrected"][0] - stats["previous"][0]
                cells.append("%+.1f%%" % (100 * d / stats["previous"][0]))
                complete = len(runs["previous"]) == nseeds and len(runs["corrected"]) == nseeds
                flag = "yes" if abs(d) > max(stats["previous"][1], stats["corrected"][1]) else "no"
                cells.append(flag if complete else flag + " (incomplete)")
            else:
                cells += ["", ""]
            lines.append("| %s | %s |" % (g, " | ".join(cells)))
        notes = ["%s seed %d: %s" % (s, c["seed"], c["stop_reason"]) for s, r in runs.items()
                 for c in r if c["stop_reason"] not in ("plateau", "no_refine_gain")]
        lines += ["", "Cells: best seed's value (range over seeds). Change is between seed means."]
        if notes:
            lines.append("Runs that stopped on the evaluation cap: " + "; ".join(notes))
        lines.append("")
open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(lines))
print("\n".join(lines))
