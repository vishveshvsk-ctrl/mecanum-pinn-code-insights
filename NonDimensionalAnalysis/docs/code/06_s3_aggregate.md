# 06 — S3 aggregation — `s_series/s3_aggregate.py`

`python3 s_series/s3_aggregate.py results/s_series/s3/<tag>` reads all `*_shard*.csv` files
except the smoke runs, and writes three outputs:

* `s3_points.csv`: every evaluation, concatenated;
* `s3_tipping.csv`: one row per line;
* `s3_report.md`: the tables.

It uses only the standard library.

## Tipping point along a line

The rows are sorted by `Π_a`. Let `lo` be the largest `Π_a` evaluated **linear**, and `hi` the
smallest non-linear `Π_a` above it. Then:

| status | meaning |
|---|---|
| `tips` | `Π_a* = √(lo·hi)` (geometric mean, consistent with the log-bisection) |
| `linear_to_edge` | no non-linear point up to `0.95·Π_a(η=1)`; linear control is enough up to the envelope |
| `nonlinear_from_start` | already non-linear at the gentlest demand that was evaluated |

The creep class has no Π_a axis, so each of its points simply gets the status linear or nonlinear.

## Mechanism at the first non-linear point (`mechanism`, line 39)

The rules are applied in order of precedence:

1. `motor`: the point is in the `governed` bin and the actuator rides a limit on more than 5% of moving samples.
2. `governor`: the point is in the `governed` bin because the friction-circle governor acted.
3. `friction`: measured `η_f,peak ≥ 0.9`.
4. `stick`: reversal class, below that threshold. The non-linearity comes from velocity
   zero crossings, that is pre-sliding and Stribeck.
5. `model`: anything else. The point tracks without saturation and without friction
   saturation, but `γ̂ > 1` or tracking is poor. The mismatch comes from slip and coupling
   dynamics that `L` does not contain.

## Caveats when reading the report

* For a `governed` point, `γ̂ = 0.000` means *not computed*. In the creep table the many
  zeros are governed points.
* In the creep rows the column `gamma_hat_cruise` holds the **hold**-window `γ̂`. The column
  name is shared with the transient class.
* `Π_a*` medians are taken only over the lines that tip. The `nL` and `nN` counts next to each
  cell carry the rest. A cell such as `(8N)` means all 8 directions were non-linear from the start.
