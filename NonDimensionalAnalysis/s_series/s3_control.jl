#!/usr/bin/env julia
# S3 control experiment: identical ND points evaluated on any plant set with the
# full S3 pipeline (no early exit), to separate plant effects from pipeline effects.
# Usage: julia --project=. -t 1 s_series/s3_control.jl --mu M --case C --shard k --nshards n
include(joinpath(@__DIR__, "s3_closed_loop.jl"))
pts = [(u, nu, b, p) for u in (0.1, 0.2, 0.3), nu in (0.0, 0.5), b in (0, 90, 225), p in (0.02, 0.1)] |> vec
mine = [pts[k] for k in eachindex(pts) if (k - 1) % NSHARDS == SHARD]
out = joinpath(S3DIR, "control_shard$(SHARD).csv")
open(out, "w") do io
    println(io, HEADER)
    for (u, nu, b, p) in mine
        r, _ = evaluate("transient", u, nu, b, p; early = false)
        println(io, r); flush(io)
    end
end
println("control shard done")
