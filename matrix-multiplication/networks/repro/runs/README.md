# Hardware checks of the standalone runner

The [dense summary](package.csv) gives the additional sessions marked “Package check” on pages 64 and 67 of the [paper](../../../../manuscript/harmonic.pdf). All timings compare whole resident FP32 products against HS2. Positive savings favor D2. The same input bytes and execution orders were used in each session on a given platform.

| Device and route | Order | D2 GPU ms | HS2 GPU ms | GPU time saved | Wins |
|---|---:|---:|---:|---:|---:|
| [Local M5](m5/summary.csv) | 10,240 | 768.42 | 823.74 | 8.62% | 24/24 |
| [A6000 over SSH](a6000/summary.csv) | 10,240 | 93.66 | 87.66 | −5.93% | 0/16 |
| [A6000 over SSH](a6000/summary.csv) | 20,480 | 565.02 | 626.30 | 9.94% | 16/16 |

The [package](../../t-two-repro.pyz) includes the raw JSON for these 56 rounds. Its verifier checks the per-input errors and order, matches the workload against the earlier repeat, and regenerates `package.csv`. The dense trials used the first build of the runner. Subsequent builds added masked Metal support, CUDA summary generation and these verification records. The CUDA dense summary here was generated afterwards from the original JSON with the added summary code. The benchmark kernels and schedules stayed fixed.

## Tiled cycle over SSH

The [combined package](../../t-two-repro.pyz) ran `cuda --suite tiled`
on RTX A6000 card 1 over SSH. The GPU, two inputs, operation counts
and execution orders match the [page 83 experiment](../../../../manuscript/harmonic.pdf#page=83).
The repeat reused seeds 20261222 and 20261223. It tests the exported
program on the same data. It adds no new support or input sample.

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
the traffic calibration and the 759 comparisons in the offline report.
It used the [published build](../../t-two-repro.pyz.sha256) with SHA-256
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

The records below exercise each remaining command at 10,240. They are separate from the paper's estimates. On CUDA we tested one seed, 20261222. On M5 we also used 20261223. We kept both A6000 devices available for separate suites, with masks on card 1 and dense trials on card 0.

| Trial | Observation |
|---|---|
| [M5 masks](m5-masks/summary.csv) | For general, upper triangular and tridiagonal right factors, the signed circuit saved 57.75%, 76.37% and 87.20% against dense HS2. It won all 48 rounds. |
| [A6000 masks](a6000-masks/summary.csv) | The corresponding savings were 57.90%, 75.93% and 86.88%, with 24 wins in 24 rounds. |
| [A6000 warm-up](a6000-warmup/summary.csv) | Six untimed products per method still yielded a 5.74% loss across eight pairs. |
| [A6000 stages](a6000-stages/stages.csv) | The extra maps cost 23.35 ms. Batched products saved 17.86 ms. |
| [A6000 three-way sweep](a6000-sweep/summary.csv) | D2 lost all six rounds at this order against HS2 and direct cuBLAS. |

See the [run instructions](../README.md) for the full suite choices, remote options and memory requirements.
