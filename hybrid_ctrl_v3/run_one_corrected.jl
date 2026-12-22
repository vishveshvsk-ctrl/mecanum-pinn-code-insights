# run_one.jl with the contact spin-rate sign corrected, for Data_Generation_Julia.jl:
#
#   julia --project=. Data_Generation_Julia.jl --script hybrid_ctrl_v3/run_one_corrected.jl ...
#
# Loads run_one.jl unchanged (same ASMC controller), then redefines the ODE right-hand side and
# the label extraction in memory with omega_z = psi_dot - gamma_dot*sin(theta)*cos(delta).
# No file is modified: the running tuning campaign also loads run_one.jl.
include(joinpath(@__DIR__, "..", "run_one.jl"))

let root = joinpath(@__DIR__, ".."),
    old_line = "wzi   = @. psi_dot - gi * (-sti_t * cdi)",
    new_line = "wzi   = @. psi_dot + gi * (-sti_t * cdi)"

    for (file, name, mod) in (("run_one.jl", "dynamics_full_mf_asmc!", Main),
                              ("datastore.jl", "compute_labels", DataStore))
        src = read(joinpath(root, file), String)
        i = first(findfirst("function $name(", src))
        fn = src[i:last(findnext("\nend\n", src, i))]
        occursin(old_line, fn) || error("spin line not found in $name ($file)")
        Base.include_string(mod, replace(fn, old_line => new_line))
    end
    @info "contact spin-rate sign corrected in dynamics_full_mf_asmc! and DataStore.compute_labels"
end
