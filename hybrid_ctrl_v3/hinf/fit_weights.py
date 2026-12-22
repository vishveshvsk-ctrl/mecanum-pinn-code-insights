#!/usr/bin/env python3
"""Fit the data-driven H-infinity weights from collect_data.jl output. Writes weights.json.

W_U     : 90th percentile over segments of the one-sided amplitude spectrum of the ESKF
          velocity error.
W_Delta : 95th percentile over segments of |tau_d(f)| / |tau(f)| (relative mismatch of the
          applied wrench, i.e. the multiplicative input uncertainty).

Choices the paper does not fix: 4.096 s Hann segments with 50% overlap, DC bin dropped, the
envelope taken as the maximum within each of 80 log-spaced bands from 0.24 to 500 Hz.
Fits are stable, minimum-phase, least squares on log magnitude, second order as the
supplement states (six-state generalised plant; the RMS error of orders 1-3 is printed); the
gain is then raised until the fit is above the data everywhere."""
import glob, json, os
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "..", "data", os.environ.get("HINF_DATA", "hinf_weight_data"))
FS, NSEG, NBAND, ORDER = 1000.0, 4096, 80, 2


def spectra(x):
    w = np.hanning(NSEG)
    return [np.abs(np.fft.rfft(x[i:i + NSEG] * w)) * 2 / w.sum()
            for i in range(0, len(x) - NSEG + 1, NSEG // 2)]


def envelope(f, a):
    edges = np.logspace(np.log10(f[1] * 0.999), np.log10(f[-1] * 1.001), NBAND + 1)
    fo, ao = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = np.where((f >= lo) & (f < hi))[0]
        if len(k):
            j = k[np.argmax(a[k])]
            fo.append(f[j]); ao.append(a[j])
    return 2 * np.pi * np.array(fo), np.array(ao)


def factors(q, order):
    """Monic stable polynomials from log-parameters: quadratics, then one first-order."""
    out, i = [], 0
    for _ in range(order // 2):
        wn, z = np.exp(q[i]), np.exp(q[i + 1]); i += 2
        out.append(np.array([1.0, 2 * z * wn, wn * wn]))
    if order % 2:
        out.append(np.array([1.0, np.exp(q[i])]))
    return out


def poly(q, order):
    p = np.array([1.0])
    for fac in factors(q, order):
        p = np.convolve(p, fac)
    return p


def model(theta, w, order):
    num, den = poly(theta[1:1 + order], order), poly(theta[1 + order:], order)
    return np.exp(theta[0]) * np.abs(np.polyval(num, 1j * w) / np.polyval(den, 1j * w))


def fit_order(w, a, order):
    lo = [-30.0] + ([np.log(0.3), np.log(0.3)] * (order // 2) + [np.log(0.3)] * (order % 2)) * 2
    hi = [30.0] + ([np.log(6000), np.log(5.0)] * (order // 2) + [np.log(6000)] * (order % 2)) * 2
    rng, best = np.random.default_rng(0), None
    for _ in range(60):
        x0 = [np.log(np.median(a))]
        for _side in range(2):
            for _ in range(order // 2):
                x0 += [rng.uniform(np.log(1), np.log(2000)), rng.uniform(np.log(0.5), np.log(2))]
            if order % 2:
                x0.append(rng.uniform(np.log(1), np.log(2000)))
        x0 = np.clip(x0, lo, hi)
        r = least_squares(lambda t: np.log(model(t, w, order)) - np.log(a), x0, bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(np.sqrt(2 * best.cost / len(w)))


def fit(w, a):
    fits = [fit_order(w, a, n) for n in (1, 2, 3)]
    n = ORDER
    theta, rms = fits[n - 1]
    raise_by = float(np.max(a / model(theta, w, n)))
    num = poly(theta[1:1 + n], n) * np.exp(theta[0]) * raise_by
    den = poly(theta[1 + n:], n)
    return dict(order=n, num=num.tolist(), den=den.tolist(), rms_log_error=rms,
                rms_by_order=[f[1] for f in fits], gain_raise=raise_by,
                dc=float(abs(num[-1] / den[-1])), hf=float(abs(num[0])),
                zeros=[str(complex(np.round(z, 3))) for z in np.roots(num)],
                poles=[str(complex(np.round(p, 3))) for p in np.roots(den)])


def main():
    runs = [np.fromfile(p).reshape(12, -1).T for p in sorted(glob.glob(os.path.join(DATA, "*.f64")))]
    print("runs:", len(runs))
    f = np.fft.rfftfreq(NSEG, 1 / FS)
    out = {}
    for ax, name in enumerate(("x", "y", "psi")):
        err = np.array([s for r in runs for s in spectra(r[:, 3 + ax])])
        tau = np.array([s for r in runs for s in spectra(r[:, 6 + ax])])
        dis = np.array([s for r in runs for s in spectra(r[:, 9 + ax])])
        data = {"WU": np.percentile(err, 90, axis=0),
                "WD": np.percentile(dis / np.maximum(tau, 1e-12), 95, axis=0)}
        out[name] = {}
        for key, a in data.items():
            w, env = envelope(f[1:], a[1:])
            res = fit(w, env)
            res["data_w"], res["data"] = w.tolist(), env.tolist()
            out[name][key] = res
            print("%-3s %s order %d  dc %.4g  hf %.4g  rms by order %s  raise x%.2f\n      zeros %s\n      poles %s" % (
                name, key, res["order"], res["dc"], res["hf"],
                ["%.3f" % v for v in res["rms_by_order"]], res["gain_raise"], res["zeros"], res["poles"]))
    json.dump(out, open(os.path.join(HERE, os.environ.get("HINF_WEIGHTS", "weights.json")), "w"))


main()
