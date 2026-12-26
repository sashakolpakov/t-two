# Paper benchmarks and separate package checks

## Primary two-method results for §18

The [latest full comparisons with HS2](latest-hs2.csv) use the most recent complete seed set for each of the 12 cells in §18 of the [paper](../../../../manuscript/harmonic.pdf). Each cell retains its own timings. Positive percentages favor D2 for the dense product or the packed signed circuit for the three masked products.

| Product | M5 at 10,240 | A6000 at 10,240 | A6000 at 20,480 |
|---|---:|---:|---:|
| General × general | 8.62% | −5.93% | 9.94% |
| Tridiagonal × general | 57.75% | 57.75% | 59.65% |
| Tridiagonal × upper triangular | 76.37% | 75.96% | 77.21% |
| Tridiagonal × tridiagonal | 87.20% | 86.85% | 87.90% |

* The [three dense comparisons](package.csv) have 24 rounds on M5 and 16 per order on A6000.
* The [three M5 mask comparisons](m5-masks/summary.csv) use the pooled rows, each covering both seeds and 16 rounds.
* The [six A6000 mask comparisons](../../repeat-hs2/summary.csv) use the two-seed repeats at both orders, 16 rounds per cell. The one-seed checks below remain separate.

The [original study](../../paired-products.csv) and [repeat study](../../repeat-hs2/README.md) keep the full history of each session. The latest table selects one complete session per cell without pooling timings across sessions.

### Dense trials in the primary table

Both methods compute whole resident FP32 products on identical input bytes, with the same execution orders as earlier runs on that platform.

| Device and route | Order | D2 GPU ms | HS2 GPU ms | GPU time saved | Wins |
|---|---:|---:|---:|---:|---:|
| [Local M5](m5/summary.csv) | 10,240 | 768.42 | 823.74 | 8.62% | 24/24 |
| [A6000 over SSH](a6000/summary.csv) | 10,240 | 93.66 | 87.66 | −5.93% | 0/16 |
| [A6000 over SSH](a6000/summary.csv) | 20,480 | 565.02 | 626.30 | 9.94% | 16/16 |

The [package](../../t-two-repro.pyz) includes the raw JSON for these 56 rounds. Its verifier checks the per-input errors and order, matches the workload against the earlier repeat, and regenerates `package.csv`. The dense trials used the first build of the runner. Subsequent builds added masked Metal support, CUDA summary generation and these verification records. The CUDA dense summary here was generated afterwards from the original JSON with the added summary code. The benchmark kernels and schedules stayed fixed.

### Later single-seed Metal checks

Two subsequent M5 runs at 10,240 reused seed 20261222. D2 saved [6.74%](metal-check/summary.csv) and then [8.11%](metal-final/summary.csv) against HS2, winning 8/8 GPU rounds each time. These checks exercise one input from the three-seed dense trial. The primary table retains that complete 24-round session.

## Sparse confirmation over SSH

The [§§20.20–20.21 benchmark](../../bridge/grid/leaf10/confirmation.md) contains 72 rounds on seeds 64001, 64002 and 64003. Its order-32,768 row saved 32.88% against fused depth eight. The following **24 additional rounds** reran the sparse part over SSH on the same three inputs, separately from the paper measurements.

| Control at 32,768 | Control ms | Tiled grid ms | Paired GPU result | Grid wins |
|---|---:|---:|---|---:|
| Fused shared Strassen, depth 8 | 529.75 | 355.50 | Grid saved 32.90% | 12/12 |
| Direct paths | 49.75 | 356.29 | Grid took 7.17× as long | 0/12 |

The grid saved 32.92% of wall time against the tree. Each control has separate grid calls. The times are individual medians and the percentages and ratios use matched rounds. This package check adds no new input draws to the benchmark.

[Replay summary](confirm-ssh/confirm.csv) · [Raw record](confirm-ssh/confirm-32768.json) · [By seed](confirm-ssh/confirm-seeds.csv) · [All 24 replay rounds](confirm-ssh/confirm-rounds.csv)

## Tiled cycle over SSH

The earlier [combined package](../../t-two-repro.pyz) ran `cuda --suite tiled` on RTX A6000 card 1 over SSH. The GPU, two inputs, operation counts and execution orders match the [two-seed schedule study](../../bridge/grid/traffic/tiled-events.json). This replay used 20261222 and 20261223 and included a third control, the previous shared projection. Its results stay separate from both the 72 paper rounds and the later three-seed SSH check.

| Control | Control ms | Tiled ms | GPU time saved | Wall time saved | GPU wins |
|---|---:|---:|---:|---:|---:|
| Fused shared Strassen, depth 8 | 529.73 | 356.29 | 32.75% | 32.50% | 8/8 |
| Previous projection | 483.80 | 356.91 | 26.23% | 25.98% | 8/8 |
| Direct paths | 51.35 | 357.08 | −598.16% | −558.40% | 0/8 |

[Raw timings](tiled/tiled-events.json) ·
[Paired savings](tiled/tables/tiled-pairs.csv) ·
[Stage diagnostics](tiled/tables/tiled-stages.csv)

Each saving is the median of eight paired percentages. Timings cover
the full resident product after setup. This timing session is separate
from the [original rounds](../../bridge/grid/traffic/tiled-pairs.csv),
the traffic calibration and the 767 comparisons in the offline report.
It used the earlier package build with SHA-256
`fd2af12be3a64ae09d0058ceb8e1500ceae0a69416a2c9b8c26dd053385ba9df`.

From `matrix-multiplication/networks/` run the following offline.
The second command also matches all input and output digests, plans,
orders and source hashes to the original session and compares the
regenerated CSV files byte for byte.

~~~sh
python3 -B -S bridge/selected-grids.pyz --check tiled --events repro/runs/tiled/tiled-events.json
python3 -B -S bridge/test_package.py
~~~

## Additional hardware checks

These records cover the other commands at 10,240. The complete M5 mask session used 20261222 and 20261223 and supplies the three primary mask rows above. The CUDA checks used only 20261222, with masks on card 1 and dense trials on card 0. They remain separate from the full sessions.

| Trial | Observation |
|---|---|
| [M5 masks](m5-masks/summary.csv) | For general, upper triangular and tridiagonal right factors, the signed circuit saved 57.75%, 76.37% and 87.20% against dense HS2. It won all 48 rounds. |
| [A6000 masks](a6000-masks/summary.csv) | The corresponding savings were 57.90%, 75.93% and 86.88%, with 24 wins in 24 rounds. |
| [A6000 warm-up](a6000-warmup/summary.csv) | Six untimed products per method still yielded a 5.74% loss across eight pairs. |
| [A6000 stages](a6000-stages/stages.csv) | The extra maps cost 23.35 ms. Batched products saved 17.86 ms. |
| [A6000 three-way sweep](a6000-sweep/summary.csv) | D2 lost all six rounds at this order against HS2 and direct cuBLAS. |

See the [run instructions](../README.md) for the full suite choices, remote options and memory requirements.
