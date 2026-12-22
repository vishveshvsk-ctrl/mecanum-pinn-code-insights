# =============================================================================
# nd_sim/campaign/specs.jl — the 41 uncalibrated M-series trajectory specs
#
# Demand-level targets: peak a-priori eta = 0.30 (L), 0.55 (M), 0.80 (H).
# Knob ranges are physical (s, rad/s, m/s); conversion to t* happens in
# calibrate/make_ref. family/knob conventions:
#   :octagon          u, T_period (legacy builder knob; per-leg = T_period/2)
#   :circle           phi_dot            (a=0.20, ratio 1, 2 laps, Tw=3)
#   :crab_ellipse     phi_dot, Delta_deg (a=0.40, ratio 0.5, 2 laps)
#   :tangent_ellipse  phi_dot (signed)   (a=0.50, ratio 0.5, 2 laps)
#   :coupled_vomega   V_peak, delta_deg, nu
#   :spin_creep       Y, v_creep
# =============================================================================

const LEVEL_TARGET = Dict("L" => 0.30, "M" => 0.55, "H" => 0.80)

"Campaign COM sets (brief §4 table)."
const COM_SETS = Dict("c0" => (0.0, 0.0), "w1" => (0.0772, 0.0493),
                      "w2" => (0.0772, -0.0493), "w3" => (-0.0772, 0.0493),
                      "w4" => (-0.0772, -0.0493))

"41 uncalibrated specs: (id, family, level, fixed_knobs, knob_name, knob_range)."
function trajectory_specs()
    specs = []
    id = 0
    # Octagon: u x {L,M,H} at each u in {0.20, 0.45} — knob T_period in [6,30] s
    for u in (0.20, 0.45), lvl in ("L", "M", "H")
        id += 1
        push!(specs, (id=id, family=:octagon, level=lvl,
                      knobs=Dict{Symbol,Any}(:u => u),
                      knob=:T_period, range=(6.0, 30.0)))
    end
    # Crab circle: L,M,H — knob phi_dot in [0.2, 15] rad/s
    for lvl in ("L", "M", "H")
        id += 1
        push!(specs, (id=id, family=:circle, level=lvl,
                      knobs=Dict{Symbol,Any}(),
                      knob=:phi_dot, range=(0.2, 15.0)))
    end
    # Crab ellipse: Delta x {M,H} — knob phi_dot
    for D in (0, 45, 90, 135), lvl in ("M", "H")
        id += 1
        push!(specs, (id=id, family=:crab_ellipse, level=lvl,
                      knobs=Dict{Symbol,Any}(:Delta_deg => D),
                      knob=:phi_dot, range=(0.2, 15.0)))
    end
    # Tangent ellipse: traversal +/- x {L,M,H} — knob |phi_dot|
    for sgn in (+1, -1), lvl in ("L", "M", "H")
        id += 1
        push!(specs, (id=id, family=:tangent_ellipse, level=lvl,
                      knobs=Dict{Symbol,Any}(:sgn => sgn),
                      knob=:phi_dot, range=(0.2, 15.0)))
    end
    # coupled_vomega: delta x nu — knob V_peak in [0.02, 1.3] m/s (H only)
    for d in (0, 45, 90, 135, 180, 225, 270, 315), nu in (0.5, 1.5)
        id += 1
        push!(specs, (id=id, family=:coupled_vomega, level="H",
                      knobs=Dict{Symbol,Any}(:delta_deg => d, :nu => nu),
                      knob=:V_peak, range=(0.02, 1.3)))
    end
    # spin_creep: v_creep in {0, 0.05} — knob Y in [0.1, 20] rad/s (H only)
    for vc in (0.0, 0.05)
        id += 1
        push!(specs, (id=id, family=:spin_creep, level="H",
                      knobs=Dict{Symbol,Any}(:v_creep => vc),
                      knob=:Y, range=(0.1, 20.0)))
    end
    @assert length(specs) == 41
    return specs
end

"Knob dict for make_ref from a spec + calibrated knob value."
function ref_knobs(spec, knob_value)
    k = copy(spec.knobs)
    if spec.family == :tangent_ellipse
        k[:phi_dot] = k[:sgn] * knob_value
        delete!(k, :sgn)
    elseif spec.family in (:circle, :crab_ellipse)
        k[:phi_dot] = knob_value
    elseif spec.family == :octagon
        k[:T_period] = knob_value
    elseif spec.family == :coupled_vomega
        k[:V_peak] = knob_value
    elseif spec.family == :spin_creep
        k[:Y] = knob_value
    end
    return k
end
