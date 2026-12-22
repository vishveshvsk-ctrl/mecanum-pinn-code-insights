# Per-axis mixed-sensitivity H-infinity design (supplement S8.4).
#
#   min || [WS S; WU K S; WD T] ||_inf ,  G = 1/(me s + de), WS = (s/M + wb)/(s + wb*Aeps)
#
# Central controller of the Glover-Doyle / DGKF solution, gamma bisected to 2%; then
#   1. pole nearest the origin moved to 0 (kept as a separate integrator),
#   2. balanced truncation of the stable part to 3rd order (4th with the integrator),
#   3. Tustin at 2 ms pre-warped at the loop crossover, resampled exactly to 1 ms.
# Addition needed for step 3: controller poles faster than FAST_POLE would map to the negative
# real axis under the 2 ms Tustin (no real 1 ms equivalent), so they are first replaced by their
# DC gain (singular perturbation). The same 5% test applies.
# Each step must keep the nominal loop stable with peak |S| changed by less than 5%.
module HinfSynth

using LinearAlgebra
using MatrixEquations: arec, lyapc

export SS, tf2ss, freqresp, weight_ws, augment, synthesize, design_axis

struct SS
    A::Matrix{Float64}; B::Matrix{Float64}; C::Matrix{Float64}; D::Matrix{Float64}
end

freqresp(s::SS, z::Number) = s.C * ((z * I - s.A) \ s.B) + s.D
resp1(s::SS, w) = freqresp(s, im * w)[1]

"Controllable canonical form of a proper SISO transfer function (descending coefficients)."
function tf2ss(num, den)
    a = den ./ den[1]
    n = length(a) - 1
    b = vcat(zeros(n + 1 - length(num)), num) ./ den[1]
    A = zeros(n, n); n > 0 && (A[1, :] .= -a[2:end])
    for i in 2:n; A[i, i-1] = 1.0; end
    B = zeros(n, 1); n > 0 && (B[1] = 1.0)
    C = reshape(b[2:end] .- b[1] .* a[2:end], 1, n)
    return SS(A, B, C, fill(b[1], 1, 1))
end

weight_ws(wb; M=2.0, Aeps=1e-3) = tf2ss([1 / M, wb], [1.0, wb * Aeps])

"Generalised plant: states [G; WS; WU; WD], inputs [w, u], outputs [z1 z2 z3; y = w - G u]."
function augment(me, de, ws::SS, wu::SS, wd::SS)
    ag, bg = -de / me, 1 / me
    ns, nu, nd = size(ws.A, 1), size(wu.A, 1), size(wd.A, 1)
    n = 1 + ns + nu + nd
    is, iu, id = 1 .+ (1:ns), 1 + ns .+ (1:nu), 1 + ns + nu .+ (1:nd)
    A = zeros(n, n); B1 = zeros(n, 1); B2 = zeros(n, 1)
    C1 = zeros(3, n); D11 = zeros(3, 1); D12 = zeros(3, 1); C2 = zeros(1, n)
    A[1, 1] = ag; B2[1] = bg
    A[is, is] = ws.A; A[is, 1] .= -ws.B[:]; B1[is] .= ws.B[:]
    A[iu, iu] = wu.A; B2[iu] .= wu.B[:]
    A[id, id] = wd.A; A[id, 1] .= wd.B[:]
    C1[1, 1] = -ws.D[1]; C1[1, is] .= ws.C[:]; D11[1] = ws.D[1]
    C1[2, iu] .= wu.C[:]; D12[2] = wu.D[1]
    C1[3, 1] = wd.D[1]; C1[3, id] .= wd.C[:]
    C2[1, 1] = -1.0
    return (; A, B1, B2, C1, C2, D11, D12)
end

"Central controller at level gamma, or `nothing` if gamma is not achievable."
function central(P, gam)
    du = P.D12[2]
    # reorder z to [z1, z3, z2] and scale u so that D12 = [0; 0; 1], D21 = 1
    p = [1, 3, 2]
    A, B1, B2, C1, C2 = P.A, P.B1, P.B2 ./ du, P.C1[p, :], P.C2
    D11, D12 = P.D11[p, :], P.D12[p, :] ./ du
    g2 = gam^2
    g2 > P.D11[1]^2 || return nothing
    n = size(A, 1)
    B = [B1 B2]; D1 = [D11 D12]
    R = D1' * D1; R[1, 1] -= g2
    Cb = [C1; C2]; D_1 = [D11; ones(1, 1)]
    Rt = D_1 * D_1'; for i in 1:3; Rt[i, i] -= g2; end
    local X, Y
    try
        # A'X + XA - (XB + S) R^-1 (B'X + S') + Q = 0
        X = arec(A, B, R, C1' * C1, C1' * D1)[1]
        Y = arec(Matrix(A'), Matrix(Cb'), Rt, B1 * B1', B1 * D_1')[1]
    catch
        return nothing
    end
    X, Y = (X + X') / 2, (Y + Y') / 2
    psd(M) = minimum(eigvals(Symmetric(M))) > -1e-7 * max(1.0, opnorm(M))
    (psd(X) && psd(Y)) || return nothing
    maximum(abs, eigvals(X * Y)) < g2 || return nothing
    F = -(R \ (D1' * C1 + B' * X))
    L = -(B1 * D_1' + Y * Cb') / Rt
    stable(M) = maximum(real, eigvals(M)) < 1e-7
    (stable(A + B * F) && stable(A + L * Cb)) || return nothing
    F12, F2 = F[1:1, :], F[2:2, :]
    L12, L2 = L[:, 3:3], L[:, 4:4]
    D21h = sqrt(1 - P.D11[1]^2 / g2)
    Z = inv(I - Y * X / g2)
    Bh2 = Z * (B2 + L12)
    Ch2 = -D21h .* (C2 + F12)
    Bh1 = -Z * L2
    Ah = A + B * F + Bh1 * Ch2 ./ D21h
    return SS(Ah, Bh1, F2 ./ du, zeros(1, 1))
end

"Smallest achievable gamma to within 2%, and its central controller."
function synthesize(P; tol=0.02)
    lo, hi = abs(P.D11[1]), 1.0
    K = central(P, hi)
    while K === nothing
        hi *= 2; hi > 1e5 && error("H-infinity synthesis infeasible")
        K = central(P, hi)
    end
    while hi / max(lo, 1e-9) > 1 + tol
        mid = sqrt(max(lo, 1e-3) * hi)
        Km = central(P, mid)
        Km === nothing ? (lo = mid) : (hi = mid; K = Km)
    end
    return K, hi
end

# ---------------- post-processing ----------------
const WGRID = exp10.(range(-3, log10(pi / 1e-3), length=1500))

"Peak |S|, stability and crossover of the nominal loop with continuous controller K."
function loopinfo(me, de, K::SS)
    n = size(K.A, 1)
    Acl = [-de/me (K.C ./ me); -K.B K.A]
    Acl[1, 1] -= K.D[1] / me
    L(w) = resp1(K, w) / (me * im * w + de)
    Lw = [L(w) for w in WGRID]
    k = findlast(x -> abs(x) >= 1, Lw)
    wc = k === nothing ? NaN : WGRID[k]
    return (stable=maximum(real, eigvals(Acl)) < 0, peakS=max(1.0, maximum(abs.(1 ./ (1 .+ Lw)))), wc=wc,   # sup|S| >= 1: S -> 1 as w -> inf
            
            pm=k === nothing ? NaN : 180 + rad2deg(angle(Lw[k])))
end

"""Split K = ki/(s - p0) + Ks, with p0 the real pole nearest the origin, returned as ki/s + Ks.
Real-Schur ordering and a Sylvester decoupling keep this well conditioned when the poles span
many decades (here 1e-2 to 1e6 rad/s)."""
function split_integrator(K::SS)
    F = schur(K.A)
    cplx = [abs(imag(v)) > 1e-9 * max(1, abs(v)) for v in F.values]
    cand = [i for i in eachindex(F.values) if !cplx[i]]
    j = cand[argmin(abs.(real.(F.values[cand])))]
    sel = falses(length(F.values)); sel[j] = true
    G = ordschur(F, sel)
    T, Z = G.T, G.Z
    p0 = T[1, 1]
    n = size(T, 1)
    # block-diagonalise: T12 -> 0 through  X solving  p0*X - X*T22 + T12 = 0
    X = sylvester(fill(p0, 1, 1), -T[2:end, 2:end], T[1:1, 2:end])
    B = Z' * K.B; C = K.C * Z
    b1 = B[1:1, :] - X * B[2:end, :]
    c1 = C[:, 1:1]
    c2 = C[:, 1:1] * X + C[:, 2:end]
    ki = (c1 * b1)[1]
    Ks = SS(T[2:end, 2:end], B[2:end, :], c2, K.D)
    return ki, Ks, p0
end

"Square-root balanced truncation of a stable system to order r."
function baltrunc(s::SS, r)
    P = lyapc(s.A, s.B * s.B')
    Q = lyapc(Matrix(s.A'), s.C' * s.C)
    fac(M) = (e = eigen(Symmetric((M + M') / 2)); e.vectors * Diagonal(sqrt.(max.(e.values, 0.0))))
    Lp, Lq = fac(P), fac(Q)
    F = svd(Lq' * Lp)
    Si = Diagonal(1 ./ sqrt.(F.S[1:r]))
    T = Lp * F.V[:, 1:r] * Si
    Ti = Si * F.U[:, 1:r]' * Lq'
    return SS(Ti * s.A * T, Ti * s.B, s.C * T, s.D), F.S
end

const FAST_POLE = 800.0   # rad/s; the 2 ms Tustin puts poles beyond ~1000 rad/s at z < 0

"Replace the modes with |pole| > wmax by their DC gain."
function residualise_fast(s::SS, wmax=FAST_POLE)
    F = schur(s.A)
    keep = abs.(F.values) .<= wmax
    nk = count(keep)
    nk == size(s.A, 1) && return s
    G = ordschur(F, keep)
    T, Z = G.T, G.Z
    i1, i2 = 1:nk, nk+1:size(T, 1)
    # decouple the two blocks:  T11*X - X*T22 + T12 = 0
    X = sylvester(T[i1, i1], -T[i2, i2], T[i1, i2])
    B = Z' * s.B; C = s.C * Z
    B1 = B[i1, :] - X * B[i2, :]; B2 = B[i2, :]
    C1 = C[:, i1]; C2 = C[:, i1] * X + C[:, i2]
    return SS(T[i1, i1], B1, C1, s.D - C2 * (T[i2, i2] \ B2))
end

parallel_integrator(ki, s::SS) = SS(cat(zeros(1, 1), s.A, dims=(1, 2)), [fill(1.0, 1, 1); s.B],
                                    [fill(ki, 1, 1) s.C], s.D)

"Tustin with pre-warping at w0."
function tustin(s::SS, T, w0)
    h = tan(w0 * T / 2) / w0                      # = T/2 without pre-warping
    n = size(s.A, 1)
    Mi = inv(I - h * s.A)
    Ad = Mi * (I + h * s.A)
    Bd = 2h * Mi * s.B
    Cd = s.C * Mi
    Dd = s.D + h * s.C * Mi * s.B
    return SS(Ad, Bd, Cd, Dd)
end

"Exact resampling to half the period (zero-order-hold equivalence)."
function halve(d::SS)
    Ah = sqrt(Matrix{ComplexF64}(d.A))
    maximum(abs, imag.(Ah)) < 1e-8 || error("resampling: discrete pole on the negative real axis")
    Ah = real.(Ah)
    return SS(Ah, (Ah + I) \ d.B, d.C, d.D)
end

"""
    design_axis(me, de, wb, wu, wd) -> NamedTuple

Full pipeline for one axis. `disc_i` (integrator, A = 1) and `disc_s` (stable part) are the
1 ms discrete controller, so that the integrator output can be clamped on its own.
"""
function design_axis(me, de, wb, wu::SS, wd::SS; r=3, Ts=2e-3)
    P = augment(me, de, weight_ws(wb), wu, wd)
    K, gam = synthesize(P)
    i0 = loopinfo(me, de, K)
    ki, Ks, p0 = split_integrator(K)
    maximum(real, eigvals(Ks.A)) < 0 || error("non-integrator part of K is unstable")
    i1 = loopinfo(me, de, parallel_integrator(ki, Ks))
    Kr, hsv = baltrunc(Ks, r)
    Kred = parallel_integrator(ki, Kr)
    i2 = loopinfo(me, de, Kred)
    Kr = residualise_fast(Kr)
    Kred = parallel_integrator(ki, Kr)
    i3 = loopinfo(me, de, Kred)
    wc = i3.wc
    disc_i = halve(tustin(SS(zeros(1, 1), ones(1, 1), fill(ki, 1, 1), zeros(1, 1)), Ts, wc))
    disc_s = halve(tustin(Kr, Ts, wc))
    # discrete check against the ZOH-sampled plant at 1 ms
    a = exp(-de / me * 1e-3); b = (1 - a) / de
    Kd(z) = freqresp(disc_i, z)[1] + freqresp(disc_s, z)[1]
    ws = WGRID[WGRID .< pi / 1e-3]
    peakSd = max(1.0, maximum(abs(1 / (1 + Kd(cis(w * 1e-3)) * b / (cis(w * 1e-3) - a))) for w in ws))
    nd = size(disc_s.A, 1)
    Aall = cat(disc_i.A, disc_s.A, dims=(1, 2))
    Ball = [disc_i.B; disc_s.B]; Call = [disc_i.C disc_s.C]; Dall = (disc_i.D + disc_s.D)[1]
    Acl = [a - b*Dall b*Call; -Ball Aall]
    accept(old, new) = new.stable && abs(new.peakS / old.peakS - 1) < 0.05
    checks = (synth_stable=i0.stable, integrator=accept(i0, i1), truncation=accept(i1, i2),
              discretisation=maximum(abs, eigvals(Acl)) < 1 + 1e-9 && abs(peakSd / i3.peakS - 1) < 0.10, fast_poles=accept(i2, i3))
    # robust-stability index ||WD T||_inf of the reduced continuous loop
    rs = [abs(resp1(wd, w) * (L = resp1(Kred, w) / (me * im * w + de); L / (1 + L))) for w in WGRID]
    return (; gamma=gam, K=K, Kred, disc_i, disc_s, ki, pole_moved=p0, hsv, wc, pm=i3.pm,
            peakS=i3.peakS, order=1 + size(Kr.A, 1), stages=(i0, i1, i2, i3, peakSd), rs=maximum(rs), rs_w=WGRID[argmax(rs)], checks)
end

end # module
