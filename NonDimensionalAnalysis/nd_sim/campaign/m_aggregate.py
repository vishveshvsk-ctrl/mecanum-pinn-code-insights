#!/usr/bin/env python3
# =============================================================================
# m_aggregate.py — concatenate the M-series shards into m_windows.csv /
# m_runs.csv, add log10 grouping columns and a decision_window flag, and write
# m_summary.md (bin counts, gamma_hat median/p90 per family x COM, timing).
# =============================================================================
import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NDROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MS = os.path.join(NDROOT, "results", "m_series")
COMS = ["c0", "w1", "w2", "w3", "w4"]
# rest/motion bins (user direction 2026-12-03): rest windows (peak reference
# translation and yaw-equivalent speed both < v_str) are binned on the tracking
# error normalised by v_str*; motion windows on ev_nd (V0w-normalised).
V_REF = 12.538963636363638   # mu g t_x at mu=0.5, case 2
V_STR = 0.01                 # m/s (base.toml lugre.v_str)


def apply_rest_bins(win):
    """Merge rest flags (native columns from newer runs, else rest_flags.csv
    sidecar), recompute ev_rest and replace bin. Idempotent."""
    if "rest" not in win.columns:
        flags = os.path.join(MS, "rest_flags.csv")
        if os.path.exists(flags):
            f = pd.read_csv(flags)
            win = win.merge(f, on=["run_id", "win_label"], how="left")
        else:
            win["rest"] = 0
    win["rest"] = win["rest"].fillna(0).astype(int)
    vstr_star = V_STR / V_REF
    ev_nd = pd.to_numeric(win["ev_nd"], errors="coerce")
    v0w = pd.to_numeric(win["V0w_star"], errors="coerce")
    if "ev_rest" not in win.columns:
        win["ev_rest"] = ev_nd * v0w / vstr_star
    ev_bin = win["ev_rest"].where(win["rest"] == 1, ev_nd)
    governed = (pd.to_numeric(win["gov_active"], errors="coerce") > 0.05) | \
               (pd.to_numeric(win["guard"], errors="coerce") > 0.05) | \
               (pd.to_numeric(win["ride"], errors="coerce") > 0.05)
    win["bin"] = "tracks"
    win.loc[ev_bin > 0.05, "bin"] = "poor_track"
    win.loc[governed, "bin"] = "governed"
    win.loc[win["bin"] == "run_failed", "bin"] = "run_failed"
    return win


def read_shards(pattern):
    frames = []
    for f in sorted(glob.glob(pattern)):
        if "_smoke" in f or "_ids" in f:
            continue
        df = pd.read_csv(f, comment="#")
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def add_group_columns(df):
    out = df.copy()
    for col in ["u_mean", "nu_med", "Pia_cmd", "Pic_max", "eta_prior_peak",
                "etaf_peak", "gamma_hat", "gamma_lin", "slip_peak_over_vstr"]:
        if col in out.columns:
            out["log10_" + col] = pd.to_numeric(out[col], errors="coerce").apply(
                lambda v: None if pd.isna(v) or v <= 0 else __import__("math").log10(v))
    if {"win_label", "family"}.issubset(out.columns):
        out["decision_window"] = ~out["win_label"].isin(["rest"]) & (out["bin"] != "run_failed")
    return out


def main():
    # v2 (three window classes, per-class probe protocols) lives in MS/v2;
    # aggregate it when present, else the first campaign at the MS root.
    v2 = os.path.isdir(os.path.join(MS, "v2")) and \
        bool(glob.glob(os.path.join(MS, "v2", "*", "windows_shard*.csv")))
    src = os.path.join(MS, "v2") if v2 else MS
    sfx = "_v2" if v2 else ""
    win = read_shards(os.path.join(src, "*", "windows_shard*.csv"))
    runs = read_shards(os.path.join(src, "*", "runs_shard*.csv"))
    win = win[~win["win_label"].astype(str).isin(["run_failed"])] if "win_label" in win else win
    if win.empty or runs.empty:
        print("no shard outputs found under", src)
        sys.exit(1)

    if v2:
        # v2 bins are native (rest-class windows binned on ev_rest at source)
        win = add_group_columns(win.drop(columns=["decision_window"], errors="ignore"))
        win["decision_window"] = (win["bin"] != "run_failed") & (win["win_label"] != "run")
    else:
        win = apply_rest_bins(win)
        win = add_group_columns(win)
    win.to_csv(os.path.join(MS, f"m_windows{sfx}.csv"), index=False)
    runs.to_csv(os.path.join(MS, f"m_runs{sfx}.csv"), index=False)

    lines = [f"# M-series summary ({'v2: classes rest|spin|motion, per-class protocols' if v2 else 'v1'})\n"]
    lines.append(f"Runs: {len(runs)} ({(runs['status'] == 'ok').sum()} ok, "
                 f"{(runs['status'] != 'ok').sum()} failed). "
                 f"Windows: {len(win)}.\n")

    lines.append("## Bin counts (decision windows)\n")
    dw = win[win["decision_window"].fillna(False)] if "decision_window" in win else win
    bc = dw.groupby(["family", "bin"]).size().unstack(fill_value=0)
    lines.append(bc.to_markdown())
    lines.append("")

    lines.append("## gamma_hat median / p90 per family x COM (decision windows, motion class)\n")
    g = pd.to_numeric(dw["gamma_hat"], errors="coerce").dropna()
    if v2:
        dwm = dw[(dw["win_class"] == "motion") & (dw["mixed"] != 1)]
    else:
        dwm = dw[dw["rest"] == 0]
    if len(g):
        med = dwm.assign(g=pd.to_numeric(dwm["gamma_hat"], errors="coerce")).groupby(
            ["family", "com_label"])["g"].agg(["median", lambda s: s.quantile(0.9)])
        med.columns = ["median", "p90"]
        lines.append(med.to_markdown())
    lines.append("")

    if v2:
        dws = dw[(dw["win_class"] == "spin") & (dw["mixed"] != 1)]
        lines.append(f"## Spin-class windows ({len(dws)} decision windows; motion protocol, reported apart)\n")
        if len(dws):
            sp = dws.assign(g=pd.to_numeric(dws["gamma_hat"], errors="coerce"),
                            gl=pd.to_numeric(dws["gamma_lin"], errors="coerce")).groupby(
                ["family", "com_label"]).agg(
                n=("g", "size"), gamma_median=("g", "median"),
                gamma_p90=("g", lambda s: s.quantile(0.9)), glin_median=("gl", "median"))
            lines.append(sp.to_markdown())
        else:
            lines.append("none")
        lines.append("")
        dwr = dw[dw["win_class"] == "rest"]
    else:
        dwr = dw[dw["rest"] == 1]
    lines.append(f"## Rest-class windows ({len(dwr)} decision windows; "
                 f"{'rest protocol' if v2 else 'error normalised by v_str'})\n")
    if len(dwr):
        agg = dict(n=("g", "size"), gamma_median=("g", "median"),
                   ev_rest_max=("e", "max"))
        if v2:
            agg["fid_abs_max"] = ("fa", "max")
            agg["nrej_total"] = ("nr", "sum")
        rst = dwr.assign(g=pd.to_numeric(dwr["gamma_hat"], errors="coerce"),
                         e=pd.to_numeric(dwr["ev_rest"], errors="coerce"),
                         fa=pd.to_numeric(dwr.get("fid_abs"), errors="coerce"),
                         nr=pd.to_numeric(dwr.get("probes_rejected"), errors="coerce")).groupby(
            ["family", "com_label"]).agg(**agg)
        lines.append(rst.to_markdown())
    else:
        lines.append("none")
    lines.append("")

    if v2:
        dwx = dw[dw["mixed"] == 1]
        lines.append(f"## Mixed windows (widened dwells overlapping ramps; kept apart): {len(dwx)}\n")
        if len(dwx):
            mx = dwx.assign(g=pd.to_numeric(dwx["gamma_hat"], errors="coerce")).groupby(
                ["family"])["g"].agg(["size", "median"])
            lines.append(mx.to_markdown())
        lines.append("")

    # gamma_hat vs gamma_lin: ratio stats and the 2x2 (gamma_hat </>= 1) x
    # (gamma_lin </>= 1) classification. Motion decision windows with a
    # trustworthy replay (fid < 0.01); gamma_lin is a window-start frozen
    # linearisation, so use medians, never maxima.
    lines.append("## gamma_hat / gamma_lin (motion decision windows, fid < 0.01)\n")
    gl = dwm.copy()
    gl["g"] = pd.to_numeric(gl["gamma_hat"], errors="coerce")
    gl["gl"] = pd.to_numeric(gl["gamma_lin"], errors="coerce")
    gl["fidn"] = pd.to_numeric(gl["fid"], errors="coerce")
    gl = gl[(gl["fidn"] < 0.01) & gl["g"].notna() & gl["gl"].notna() & (gl["gl"] > 0)]
    if len(gl):
        gl["rho"] = gl["g"] / gl["gl"]
        rho = gl.groupby(["family", "com_label"])["rho"].agg(
            ["median", lambda s: s.quantile(0.9)])
        rho.columns = ["rho_median", "rho_p90"]
        lines.append(rho.to_markdown())
        lines.append("")
        lines.append("### 2x2 counts per family: rows gamma_hat </>= 1, cols gamma_lin </>= 1\n")
        gl["ghat_ge1"] = gl["g"] >= 1.0
        gl["glin_ge1"] = gl["gl"] >= 1.0
        cnt = gl.groupby(["family", "ghat_ge1", "glin_ge1"]).size().unstack(
            ["ghat_ge1", "glin_ge1"], fill_value=0)
        cnt.columns = [f"ghat{'>=1' if c[0] else '<1'},glin{'>=1' if c[1] else '<1'}"
                       for c in cnt.columns]
        lines.append(cnt.to_markdown())
        nlin_unstable = int(((gl["g"] >= 1) & (gl["gl"] < 1)).sum())
        lines.append("")
        lines.append(f"Windows linearly stable but incrementally unstable "
                     f"(gamma_lin < 1, gamma_hat >= 1): **{nlin_unstable}** of {len(gl)}")
    lines.append("")

    # Rest-protocol campaign (rest_campaign.jl): amplitudes as fractions of
    # v_str, absolute fit error, amplitude sweep. Aggregated separately from
    # the motion windows, never pooled.
    rest_files = [f for f in sorted(glob.glob(os.path.join(MS, "rest", "*", "rest_windows_shard*.csv")))
                  if "_smoke" not in f]
    rest = pd.concat([pd.read_csv(f, comment="#") for f in rest_files],
                     ignore_index=True) if rest_files else pd.DataFrame()
    if not rest.empty:
        rest["g"] = pd.to_numeric(rest["gamma_hat_rest"], errors="coerce")
        rest["gl"] = pd.to_numeric(rest["gamma_lin"], errors="coerce")
        ok = rest["g"].notna() & rest["gl"].notna() & (rest["gl"] > 0)
        rest["rho"] = (rest["g"] / rest["gl"]).where(ok)
        rest["gamma_cell"] = None
        rest.loc[ok, "gamma_cell"] = ("lin" + (rest.loc[ok, "gl"] < 1).map({True: "<1", False: ">=1"})
                                      + ",hat" + (rest.loc[ok, "g"] > 1).map({True: ">1", False: "<1"}))
        rest.drop(columns=["g", "gl"]).to_csv(os.path.join(MS, "m_rest_windows.csv"), index=False)
        lines.append(f"## Rest-protocol windows ({len(rest)}; amplitudes over v_str, fid_abs)\n")
        amp_cols = [c for c in rest.columns if c.startswith("g_a")]
        rest["ghat"] = pd.to_numeric(rest["gamma_hat_rest"], errors="coerce")
        rtab = rest.groupby(["win_label", "family"]).agg(
            n=("ghat", "size"), gamma_median=("ghat", "median"),
            rho_median=("rho", "median"), rho_p90=("rho", lambda s: s.quantile(0.9)),
            fid_abs_max=("fid_abs", lambda s: pd.to_numeric(s, errors="coerce").max()),
            nrej_total=("nrej", "sum"))
        lines.append(rtab.to_markdown())
        lines.append("")
        if amp_cols:
            lines.append("### gamma_hat vs probe amplitude (median over windows, share >= 1)\n")
            at = rest[amp_cols].apply(pd.to_numeric, errors="coerce")
            amp_tab = pd.DataFrame({
                "amp_over_vstr": [c[2:].replace("p", ".") for c in amp_cols],
                "median": [at[c].median() for c in amp_cols],
                "share_ge1": [(at[c] >= 1).mean() for c in amp_cols]})
            lines.append(amp_tab.to_markdown(index=False))
        lines.append("")

    lines.append("## Timing\n")
    for col in ["wall_sim_s", "wall_gamma_s"]:
        if col in runs.columns:
            t = pd.to_numeric(runs[col], errors="coerce").dropna()
            if len(t):
                lines.append(f"- {col}: total {t.sum()/3600:.2f} h, mean {t.mean():.1f} s, "
                             f"max {t.max():.1f} s")
    fails = runs[runs["status"] != "ok"]
    if len(fails):
        lines.append("\n## Failed runs\n")
        for _, r in fails.iterrows():
            lines.append(f"- {r['run_id']} ({r['com_label']})")

    with open(os.path.join(MS, f"m_summary{sfx}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(MS, f"m_windows{sfx}.csv"))
    print("wrote", os.path.join(MS, f"m_runs{sfx}.csv"))
    print("wrote", os.path.join(MS, f"m_summary{sfx}.md"))


if __name__ == "__main__":
    main()
