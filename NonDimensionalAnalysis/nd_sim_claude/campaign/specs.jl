# The 41 uncalibrated M-series trajectory specs and their ND knob builders.
# Demand targets: peak a-priori eta = 0.30 (L), 0.55 (M), 0.80 (H).

const LEVELS = ["L" => 0.30, "M" => 0.55, "H" => 0.80]
const LEVEL_TARGET = Dict(LEVELS)
const SPIN_PULSES = [1 / 3, -1 / 3, 2 / 3, -2 / 3, 1.0, -1.0]

"""
Spec: id, family, level, target, fixed (dimensional description), knob (name, dimensional
unit), range (lo, hi in that unit), increasing (does eta grow with the knob).
"""
function trajectory_specs()
    S = NamedTuple[]
    add(; kw...) = push!(S, (; kw...))
    for u in (0.20, 0.45), (lv, tg) in LEVELS
        add(id = @sprintf("oct_u%02d_%s", round(Int, 100u), lv), family = :octagon, level = lv, target = tg,
            fixed = Dict("u" => u, "n_sides" => 8, "theta0_deg" => 0.0, "accel_frac" => 0.25, "dwell_frac" => 0.10,
                         "n_waves" => 2, "wiggle" => 0.3, "psi_des_deg" => 0.0),
            knob = "T_period_s", range = (6.0, 30.0), increasing = false)
    end
    for (lv, tg) in LEVELS
        add(id = "crc_$lv", family = :crab_circle, level = lv, target = tg,
            fixed = Dict("a_m" => 0.20, "ratio" => 1.0, "n_laps" => 2, "Twarp_s" => 3.0, "theta_e_deg" => 0.0, "psi0_deg" => 0.0),
            knob = "worbit_rad_s", range = (0.2, 15.0), increasing = true)
    end
    for d in (0, 45, 90, 135), lv in ("M", "H")
        add(id = @sprintf("cre_d%03d_%s", d, lv), family = :crab_ellipse, level = lv, target = LEVEL_TARGET[lv],
            fixed = Dict("a_m" => 0.40, "ratio" => 0.5, "n_laps" => 2, "Twarp_s" => 3.0, "theta_e_deg" => Float64(d), "psi0_deg" => 0.0),
            knob = "worbit_rad_s", range = (0.2, 15.0), increasing = true)
    end
    for sgn in (+1, -1), (lv, tg) in LEVELS
        add(id = "tge_$(sgn > 0 ? "p" : "m")_$lv", family = :tangent_ellipse, level = lv, target = tg,
            fixed = Dict("a_m" => 0.50, "ratio" => 0.5, "n_laps" => 2, "Twarp_s" => 3.0, "theta_e_deg" => 0.0, "sign" => sgn),
            knob = "worbit_rad_s", range = (0.2, 15.0), increasing = true)
    end
    for d in 0:45:315, nu in (0.5, 1.5)
        add(id = @sprintf("cvo_d%03d_n%02d_H", d, round(Int, 10nu)), family = :coupled_vomega, level = "H", target = 0.80,
            fixed = Dict("delta_deg" => Float64(d), "nu" => nu, "t0_s" => 1.0, "tu_s" => 2.0, "th_s" => 3.0, "td_s" => 2.0,
                         "T_total_s" => 9.5),
            knob = "V_peak_m_s", range = (0.02, 1.3), increasing = true)
    end
    for vc in (0.0, 0.05)
        add(id = @sprintf("spc_v%03d_H", round(Int, 1000vc)), family = :spin_creep, level = "H", target = 0.80,
            fixed = Dict("v_creep_m_s" => vc, "delta_deg" => 0.0, "T_pre_s" => 1.5, "Twarp_s" => 1.5, "tu_s" => 1.0,
                         "th_s" => 2.0, "td_s" => 1.0, "tdwell_s" => 1.0, "pulses" => SPIN_PULSES),
            knob = "Y_rad_s", range = (0.1, 20.0), increasing = true)
    end
    return S
end

"ND knob Dict (see refs.jl) for a spec at knob value x (dimensional unit of spec.knob) on plant p."
function nd_knobs(spec, x::Real, p::ND.NDParams)
    s = p.scales; tx = s.t_x; f = spec.fixed
    d = Dict{String,Any}()
    if spec.family === :octagon
        d["u"] = f["u"]; d["T_period"] = x / tx; d["accel_frac"] = f["accel_frac"]; d["dwell_frac"] = f["dwell_frac"]
        d["n_waves"] = f["n_waves"]; d["wiggle"] = f["wiggle"]; d["theta0"] = deg2rad(f["theta0_deg"])
    elseif spec.family in (:crab_circle, :crab_ellipse, :tangent_ellipse)
        d["a"] = f["a_m"] / s.h; d["ratio"] = f["ratio"]; d["n_laps"] = f["n_laps"]
        d["Twarp"] = f["Twarp_s"] / tx; d["theta_e"] = deg2rad(f["theta_e_deg"]); d["psi0"] = deg2rad(get(f, "psi0_deg", 0.0))
        d["psi_mode"] = spec.family === :tangent_ellipse ? "tangent" : "fixed"
        d["worbit"] = get(f, "sign", 1) * x * tx
    elseif spec.family === :coupled_vomega
        d["V_peak"] = x / s.V; d["nu"] = f["nu"]; d["delta"] = deg2rad(f["delta_deg"])
        d["t0"] = f["t0_s"] / tx; d["tu"] = f["tu_s"] / tx; d["th"] = f["th_s"] / tx; d["td"] = f["td_s"] / tx
        d["T_total"] = f["T_total_s"] / tx
    elseif spec.family === :spin_creep
        d["Y"] = x / s.Om; d["v_creep"] = f["v_creep_m_s"] / s.V; d["delta"] = deg2rad(f["delta_deg"])
        d["pulses"] = f["pulses"]; d["T_pre"] = f["T_pre_s"] / tx; d["Twarp"] = f["Twarp_s"] / tx
        d["tu"] = f["tu_s"] / tx; d["th"] = f["th_s"] / tx; d["td"] = f["td_s"] / tx; d["tdwell"] = f["tdwell_s"] / tx
    end
    return d
end
