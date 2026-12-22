# nd_sim_claude

Standalone ND simulator, PID-CT probe, gamma-hat probe and M-series campaign (brief:
`instructions/nd-m-series-motion-family-runner.md`). Julia 1.12, folder env `NonDimensionalAnalysis/Project.toml`.
Oracle (true-state) feedback with zero noise. Production code reads only `nd_sim_claude/`.

```
julia --project=. -t 1 nd_sim_claude/campaign/calibrate.jl          # -> results/m_series_claude/m_plan.json
SMOKE=1 nd_sim_claude/campaign/run_m.sh                             # 5 runs on c0
nd_sim_claude/campaign/run_m.sh                                     # 205 runs (NPROC=14 by default) + aggregate
python3 nd_sim_claude/campaign/m_aggregate.py [--smoke]             # stdlib only
for v in v_a_rhs v_b_openloop v_c_closedloop v_d_similarity v_refs; do julia --project=. -t 1 nd_sim_claude/validation/$v.jl; done
```

Outputs: `results/m_series_claude/` (`.gitignore` there excludes `raw/`). Validation results: `validation/VALIDATION.md`.
