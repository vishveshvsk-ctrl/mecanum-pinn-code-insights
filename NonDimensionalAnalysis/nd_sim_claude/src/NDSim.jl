"""
Standalone non-dimensional mecanum simulator: LuGre-Adamov plant, PID-CT probe
controller, gamma-hat probe and reference generators. State, time and all
coefficients are non-dimensional; see params.jl for the scales.
"""
module NDSim

using StaticArrays, LinearAlgebra, Statistics, Random
using ForwardDiff, TOML, JSON
using OrdinaryDiffEq, DiffEqCallbacks

include("params.jl")
include("plant.jl")
include("inverse.jl")
include("refs.jl")
include("controller.jl")
include("sim.jl")
include("gamma.jl")

export NDParams, load_base, load_tuning, to_physical_state, to_nd_state, state_scales, vnl_star,
       PlantInput, plant_rhs_nd!, motor_torque_nd, motor_inverse_nd, contact_nd,
       inverse_util_nd, NDRef, make_ref, ref_from_body, ref_from_world, sample,
       PIDCT_ND, step!, mix_step!, simulate_nd, abstol_nd,
       gamma_hat_nd, gamma_lin_nd, gamma_hat_rest_nd, with_rest, ends_at_rest, REST_AMPS

end # module
