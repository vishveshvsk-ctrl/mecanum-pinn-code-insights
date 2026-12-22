# =============================================================================
# nd_sim/src/NDSim.jl — module root for the standalone ND simulation code base
# (M-series brief, instructions/nd-m-series-motion-family-runner.md).
# Production code (this module and campaign/) reads only files inside nd_sim/
# plus Julia packages. The legacy code is touched only by validation/.
# =============================================================================
module NDSim

using StaticArrays, LinearAlgebra, TOML, JSON, ForwardDiff, Random
using OrdinaryDiffEq, DiffEqCallbacks, Serialization, Printf, Statistics

export NDParams, NDPlantInput, load_base_toml, load_pid_tuning,
       nd_to_phys_scales, to_physical_state, to_nd_state, to_physical_du, abstol_nd,
       sawtooth_nd, motor_torque_nd, motor_torque_inverse_nd, roller_levers_nd,
       contact_forces_nd, plant_rhs_nd!,
       demand_b_nd, wheel_torque_demand_nd, current_voltage_nd,
       inverse_util_nd, vcmd_limits_4w_nd,
       PIDCT_ND, step!,
       simulate_nd,
       ProbeND, make_probes, probe_signal_nd, replay_nd, lin_AB_nd, gamma_lin_nd,
       gamma_hat_nd, contact_util_nd, REST_AMPS, make_rest_probes, gamma_hat_rest_nd,
       NDRef, make_ref, lift_velref_nd, with_rest, ends_at_rest,
       FS_CB, FS_REP, W_WIN

include("params.jl")
include("plant.jl")
include("inverse.jl")
include("controller.jl")
include("sim.jl")
include("gamma.jl")
include("refs.jl")

end # module
