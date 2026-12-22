# Same tuning entry point on the OLD code: the hybrid_ctrl_v2 stack (old roller-drag sign)
# with the old contact spin-rate sign patched into the plant in memory. No file is modified.
# Takes the same arguments as controller_tuning/run_stage.jl.
include(joinpath(@__DIR__, "..", "hybrid_ctrl_v2", "controller_tuning", "run_stage.jl"))

let src = read(joinpath(ROOT, "hybrid_ctrl", "plant.jl"), String)
    i = first(findfirst("function plant_rhs!(", src))
    fn = src[i:last(findnext("\nend\n", src, i))]
    new_line = "wzi   = @. psi_dot - gi * sti_t * cdi"
    occursin(new_line, fn) || error("spin line not found in plant.jl")
    Base.include_string(PlantMod, replace(fn, new_line => "wzi   = @. psi_dot + gi * sti_t * cdi"))
end

main()
