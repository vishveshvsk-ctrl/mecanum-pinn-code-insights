# No-slip rigid inverse dynamics (ND form of the S3 util_max / S1 utilisation).

"Wheel-force allocation matrix: rows (x, y, yaw moment/(h+l)) per unit rim-direction force."
function alloc_matrices(p::NDParams)
    sd = sin.(p.delta); cd_ = cos.(p.delta)
    yr3 = @. p.lam_h * p.sx * sd - p.lam_l * p.sy * cd_
    Apar = SMatrix{3,4,Float64}(vcat(cd_', sd', yr3'))
    pinvA = SMatrix{4,3,Float64,12}(pinv(Matrix(Apar)))
    kperp = @. -p.beta2 / abs(cd_)                                   # F_perp from roller bearing drag (resists)
    An2 = cd_
    An3 = @. p.lam_h * p.sx * cd_ + p.lam_l * p.sy * sd
    Phi_y = sum(An2 .* kperp)
    Phi_psi = sum(An3 .* kperp .* p.sx)
    return pinvA, SVector{4}(kperp), Phi_y, Phi_psi
end

"Body force demand b/(mu ms g) (yaw /(mu ms g (h+l))) at ND velocity v and acceleration a."
@inline function demand_nd(p::NDParams, v, a, Phi_y, Phi_psi)
    vx, vy, w = v[1], v[2], v[3]; ax, ay, al = a[1], a[2], a[3]
    rm, L, eX, eY, K = p.r_m, p.Lambda, p.eps_X, p.eps_Y, p.K
    return SVector(
        ax - rm * L * eY * al - K * (w * vy + rm * eX * w^2),
        ay + rm * eX * al + K * (w * vx - rm * L * eY * w^2) - Phi_y * vy,
        -rm * p.lam_l * eY * ax + rm * p.lam_h * eX * ay + p.iota * (1 + L) * al +
            K * rm * w * (p.lam_h * eX * vx + p.lam_l * eY * vy) - Phi_psi * w)
end

"""
    inverse_util_nd(p, v, a [, alloc])

v = (V*x, V*y, psidot*), a = d/dt* of v (body components).
Returns (eta, eta_f, eta_V, eta_I, binding_wheel, mechanism).
"""
function inverse_util_nd(p::NDParams, v, a, alloc = alloc_matrices(p))
    pinvA, kperp, Phi_y, Phi_psi = alloc
    vx, vy, w = v[1], v[2], v[3]; ax, ay, al = a[1], a[2], a[3]
    Fpar = pinvA * demand_nd(p, v, a, Phi_y, Phi_psi)
    Fperp = @. kperp * (vy + w * p.sx)
    ef = @. hypot(Fpar, Fperp) / p.N
    td = tan.(p.delta)
    om  = @. vx - w * p.Lambda * p.sy + td * (vy + w * p.sx)         # no-slip wheel speed (roller phase 0)
    omd = @. ax - al * p.Lambda * p.sy + td * (ay + al * p.sx)
    fx = @. Fpar * cos(p.delta) - Fperp * sin(p.delta)
    tau = @. p.jw * omd + p.beta1 * om + fx
    cur = @. tau + p.tau_f * sign(om)
    eI = abs.(cur) ./ p.tau_i
    eV = @. abs(cur + p.beta_m * om) / p.tau_V
    mf, mV, mI = maximum(ef), maximum(eV), maximum(eI)
    eta = max(mf, mV, mI)
    mech, wheel = mf >= max(mV, mI) ? (:friction, argmax(ef)) :
                  mV >= mI ? (:voltage, argmax(eV)) : (:current, argmax(eI))
    return (eta = eta, eta_f = ef, eta_V = eV, eta_I = eI, binding_wheel = wheel, mechanism = mech)
end
