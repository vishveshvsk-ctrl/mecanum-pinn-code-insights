#!/usr/bin/env julia
# Summarise the fixed-rate Tier F gamma probe (tierF_gamma_probe_fixed.jl) against
# the archived headline numbers of nonlinearity_analysis/results/gamma_report.md.
# Usage (from NonDimensionalAnalysis/): julia --project=. tierF_fixed/summarize_fixed.jl
using JLD2, Statistics, Printf

const D = joinpath(@__DIR__, "..", "results", "gamma_probe_fixed")
files = sort(filter(f -> endswith(f, "_gamma.jld2"), readdir(D)))
allrows = NamedTuple[]
per = []
for f in files
    rows = load(joinpath(D, f), "rows")
    append!(allrows, rows)
    E = [r for r in rows if !r.excluded]
    g = [r.gamma_hat for r in E]
    fid = filter(!isnan, [r.fidelity for r in E])
    push!(per, (traj = replace(f, "_gamma.jld2" => ""), n = length(rows), nE = length(E),
                med = isempty(g) ? NaN : median(g), mx = isempty(g) ? NaN : maximum(g),
                gt1 = count(>(1.0), g), fid = isempty(fid) ? NaN : median(fid),
                badfid = count(>=(0.05), fid)))
end
E = [r for r in allrows if !r.excluded]
g = sort([r.gamma_hat for r in E])
q(p) = g[clamp(round(Int, p * length(g)), 1, length(g))]
fidall = filter(!isnan, [r.fidelity for r in E])

io = IOBuffer()
println(io, "# Tier F gamma — fixed baseline-rate replay vs archived report\n")
println(io, "Fix: windows are 2 s of recorded data at the true 1 kHz log rate and the recorded")
println(io, "feedforward is replayed in recorded time (the archived run assumed 500 Hz: 1 s of data")
println(io, "per window, feedforward stretched 2x). Probes, units, screens and controller unchanged.\n")
println(io, "| quantity | archived (gamma_report.md) | fixed |")
println(io, "|---|---|---|")
@printf(io, "| windows | 794 | %d |\n", length(allrows))
@printf(io, "| excluded (saturation) | 109 (13.7%%) | %d (%.1f%%) |\n", length(allrows) - length(E),
        100 * (length(allrows) - length(E)) / length(allrows))
@printf(io, "| median gamma_hat (in E) | 0.685 | %.3f |\n", median(g))
@printf(io, "| p90 | 1.97 | %.3f |\n", q(0.9))
@printf(io, "| max | 6.86 | %.3f |\n", maximum(g))
@printf(io, "| in-E windows with gamma_hat > 1 | 30.5%% | %.1f%% |\n", 100 * count(>(1.0), g) / length(g))
@printf(io, "| windows with replay fidelity >= 5%% | 299 | %d |\n", count(>=(0.05), fidall))
@printf(io, "| median replay fidelity | n/a | %.4f |\n\n", median(fidall))
println(io, "## Per trajectory (in-E windows)\n")
println(io, "| trajectory | windows | in E | median | max | > 1 | median fidelity | fidelity >= 5% |")
println(io, "|---|---|---|---|---|---|---|---|")
for p in per
    @printf(io, "| %s | %d | %d | %.3f | %.3f | %d | %.4f | %d |\n", p.traj, p.n, p.nE, p.med, p.mx, p.gt1,
            p.fid, p.badfid)
end
s = String(take!(io))
write(joinpath(D, "gamma_fixed_summary.md"), s)
print(s)
