# Reference-kinematics checks for every calibrated plan entry (standalone, no legacy code):
#  psidot* = dpsi/dt* / K;  d(pos)/dt* = K R(psi) V*;  ellipse body velocity = R(-psi) world derivative;
#  tangent ellipse Vy ~ 0;  crab psidot ~ 0;  window coverage inside [0, T].
include(joinpath(@__DIR__, "..", "campaign", "common.jl"))
include(joinpath(@__DIR__, "..", "campaign", "specs.jl"))
include(joinpath(@__DIR__, "..", "campaign", "windows.jl"))
const VOUT = joinpath(RESDIR, "validation"); mkpath(VOUT)

function run_refs()
    p = plant_for("c0"); plan = JSON.parsefile(PLAN_PATH)["entries"]
    lines = String["## Reference kinematics (all $(length(plan)) plan entries)\n",
                   "| id | psidot err | position-rate err | max |Vy| (tangent) | max |psidot| (crab) | windows in [0,T] |", "|---|---|---|---|---|---|"]
    ok = true; h = 1e-6
    for e in plan
        fam = Symbol(e["family"]); k = Dict{String,Any}(e["knobs_nd"]); ref = ND.make_ref(fam, k, p)
        e1 = e2 = vy = wz = 0.0
        for t in range(0.02ref.T, 0.98ref.T; length = 41)
            v = ref.vel(t); s, c = sincos(ref.psi(t))
            e1 = max(e1, abs((ref.psi(t + h) - ref.psi(t - h)) / 2h - p.K * v[3]) / max(1.0, abs(p.K * v[3])))
            pd = (ref.pos(t + h) - ref.pos(t - h)) / 2h
            e2 = max(e2, maximum(abs.(pd .- p.K .* [v[1] * c - v[2] * s, v[1] * s + v[2] * c])) / max(1.0, p.K * hypot(v[1], v[2])))
            vy = max(vy, abs(v[2])); wz = max(wz, abs(v[3]))
        end
        wins = windows_for(fam, k, ref, p)
        inT = all(w -> 0 <= w[1] && w[1] + w[2] <= ref.T * (1 + 1e-9) && w[2] > 0, wins)
        good = e1 < 1e-6 && e2 < 1e-5 && inT && (fam !== :tangent_ellipse || vy < 1e-8) && (!(fam in (:crab_circle, :crab_ellipse)) || wz < 1e-9)
        ok &= good
        push!(lines, @sprintf("| %s | %.1e | %.1e | %s | %s | %s |", e["id"], e1, e2,
                              fam === :tangent_ellipse ? @sprintf("%.1e", vy) : "-",
                              fam in (:crab_circle, :crab_ellipse) ? @sprintf("%.1e", wz) : "-", inT ? "yes" : "NO"))
    end
    push!(lines, "\nreference kinematics -> **$(ok ? "PASS" : "FAIL")**")
    foreach(println, lines); write(joinpath(VOUT, "v_refs.md"), join(lines, "\n") * "\n")
end
run_refs()
