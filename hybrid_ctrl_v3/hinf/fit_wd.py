#!/usr/bin/env python3
"""Mismatch weight W_Delta from the corrected noisy-oracle closed-loop data, in the published form
W_D(s) = k (s+z)^2/(s+p)^2  (k = high-frequency gain, DC gain k z^2/p^2).

Data: |tau_d(f)|/|tau(f)| per 4.096 s Hann window (50% overlap) of every run, 95th percentile over windows
per bin, then the maximum within 80 log bands (same spectra as fit_weights.py). Fit: log-magnitude least squares
on the bands up to 100 Hz (above that the ratio falls back to 1 because tau is then mostly command noise the
model cannot explain), asymmetric loss: a model below the data counts 1000x, so the weight bounds the data (94-96% of the bands).
W_U is taken from weights_nt.json. Writes weights_c.json.
  HINF_DATA=hinf_weight_data_nt python3 hinf/fit_wd.py
"""
import glob, json, os
import numpy as np
from scipy.optimize import least_squares
import fit_weights_lib as F  # spectra, envelope helpers

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "..", "data", os.environ.get("HINF_DATA", "hinf_weight_data_nt"))
FMAX, UNDER = 100.0, 1000.0

def model_mag(th, w):
    k, z, p = np.exp(th)
    return k * (w**2 + z**2) / (w**2 + p**2)

def fit(w, env):
    sel = w <= 2 * np.pi * FMAX
    w, y = w[sel], np.log(env[sel])
    def res(th):
        r = np.log(model_mag(th, w)) - y
        return np.where(r < 0, np.sqrt(UNDER) * r, r)
    best = None
    for k0 in (env.max(), 5.0):
        for z0 in (3.0, 30.0, 300.0):
            for p0 in (10.0, 100.0, 1000.0):
                s = least_squares(res, np.log([k0, z0, p0]), bounds=(np.log([1e-2, 1e-2, 1e-2]), np.log([1e3, 1e5, 1e5])))
                if best is None or s.cost < best.cost: best = s
    k, z, p = np.exp(best.x)
    cover = float(np.mean(model_mag(best.x, w) >= env[sel] * 0.999))
    return dict(k=k, z=z, p=p, dc=k * z * z / (p * p), hf=k, cost=best.cost, covered=cover)

def main():
    runs = [np.fromfile(q).reshape(12, -1).T for q in sorted(glob.glob(os.path.join(DATA, "*.f64")))]
    print("runs:", len(runs))
    f = np.fft.rfftfreq(F.NSEG, 1 / F.FS)
    out = json.load(open(os.path.join(HERE, "weights_nt.json")))
    for ax, name in enumerate(("x", "y", "psi")):
        tau = np.array([s for r in runs for s in F.spectra(r[:, 6 + ax])])
        dis = np.array([s for r in runs for s in F.spectra(r[:, 9 + ax])])
        w, env = F.envelope(f[1:], np.percentile(dis / np.maximum(tau, 1e-12), 95, axis=0)[1:])
        r = fit(w, env)
        print("%-3s k=%.3f z=%.3f p=%.3f   DC %.3f  HF %.3f   bands covered %.0f%%" % (name, r["k"], r["z"], r["p"], r["dc"], r["hf"], 100 * r["covered"]))
        out[name]["WD_kzp"] = [r["k"], r["z"], r["p"]]
        out[name]["WD_data"] = {"w": w.tolist(), "env": env.tolist()}
    json.dump(out, open(os.path.join(HERE, "weights_c.json"), "w"))

main()
