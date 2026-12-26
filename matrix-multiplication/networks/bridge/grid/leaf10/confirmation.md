# Fresh-input comparisons on two RTX A6000s

[Summary](confirm.csv) · [By input](confirm-seeds.csv) · [All 72 paired rounds](confirm-rounds.csv) · [Interactive report](../../../orders/all-orders.html) · [Run locally or over SSH](../../../../../REPRODUCING.md#check-the-fresh-input-experiments)

These are the **primary paper measurements for §§20.20–20.21**. Over 72 balanced rounds, the weighted grids won all 36 rounds against the fused Strassen trees and direct multiplication won all 36 of its rounds. The tree depth minimizes arithmetic in the paper's reference family. A time-optimized tree could use a different depth. The direct control uses one dense cuBLAS call or batched calls over admissible block paths.

The [earlier dense stage study](README.md#earlier-two-seed-experiments) and [cycle counter study](../traffic/README.md#cache-tiling-on-the-same-cycle) used two other seeds. A [later 24-round SSH check](../../../repro/runs/README.md#sparse-confirmation-over-ssh) reran the sparse case on the same three inputs. All three sessions remain outside the table.

## Resident FP32 products

| Order | Control | Control ms | Grid ms | GPU saved | Wall saved | GPU wins | Grid / control |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16,384 | Fused depth 11 | 4,716.26 | 1,844.58 | 60.88% | 60.84% | 12/12 | 0.39× |
| 16,384 | cuBLAS | 360.12 | 1,843.19 | -412.19% | -408.51% | 0/12 | 5.12× |
| 20,480 | Fused depth 11 | 7,659.33 | 3,272.81 | 57.27% | 57.26% | 12/12 | 0.43× |
| 20,480 | cuBLAS | 759.46 | 3,268.38 | -330.28% | -329.97% | 0/12 | 4.30× |
| 32,768 | Fused depth 8 | 529.72 | 355.58 | 32.88% | 32.75% | 12/12 | 0.67× |
| 32,768 | Direct paths | 49.58 | 357.08 | -618.97% | -620.12% | 0/12 | 7.19× |

Times are separate medians. Within each round divide the grid time by
the control time. The final column is the median ratio. Savings use
100 times the median of one minus that ratio across the rounds. A
negative saving means the grid took longer. Each comparison has its
own timed grid calls. The same input bytes, ordinary output coordinates
and FP64 reference apply to both controls at a given order and seed.

## Arithmetic for the timed circuits

| Order | Control | Control operations | Grid operations | Fewer operations | Fewer products |
|---:|---|---:|---:|---:|---:|
| 16,384 | Fused depth 11 | 2,655,916,529,856 | 1,876,925,194,560 | 29.33% | 23.24% |
| 16,384 | cuBLAS | 8,795,824,586,752 | 1,876,925,194,560 | 78.66% | 82.33% |
| 20,480 | Fused depth 11 | 4,940,800,275,100 | 3,539,802,536,900 | 28.36% | 23.24% |
| 20,480 | cuBLAS | 17,179,449,753,600 | 3,539,802,536,900 | 79.40% | 82.33% |
| 32,768 | Fused depth 8 | 445,687,890,944 | 329,936,104,704 | 25.97% | 30.68% |
| 32,768 | Direct paths | 1,099,310,301,184 | 329,936,104,704 | 69.99% | 76.18% |

These are scalar circuit counts, with each addition, subtraction,
scale and multiplication counted once. Products count only the
bilinear multiplications. The [arithmetic check](../audit_grid.py)
recomputes the counts for both controls, including shared maps.
Direct multiplication executes more arithmetic on these inputs and
finishes first. The counts do not measure GPU instructions, data
movement or occupancy.

## What changed after tuning

* **Dense 16,384 and 20,480.** [Grouped prefixes](README.md) keep
  the selected digit length 32, weight parameter 5, leaf sides 8 and
  10 and the fused depth-eleven tree. Each order ran on the other
  A6000 relative to the earlier sweep. [Dense driver](confirm.py) ·
  [16,384 record](confirm-16384.json) · [20,480 record](confirm-20480.json)
* **Sparse 32,768.** The [tiled grid](../traffic/README.md) uses digit
  length 16, weight parameter 3 and leaf side 4. Each operand has 32
  occupied 2,048-wide blocks arranged on a 16-group cycle. New row,
  inner and column permutations preserve the 64 paths and 48 outputs.
  The tree uses shared maps at depth eight. The grid must also match
  the prior on-chip projection bit for bit on each new input.
  [Sparse driver](confirm_cycle.py) · [32,768 record](confirm-32768.json)

The three seeds below were fixed before these runs. No tuning or selection used these inputs. The two dense orders and three cycle permutations test fixed programs on the same two devices and one sparse support family. They do not establish a general timing threshold. The traffic model retains its original samples.

## Input and execution order

| Order | Control | Seed 64001 | Seed 64002 | Seed 64003 |
|---:|---|---:|---:|---:|
| 16,384 | Fused depth 11 | 61.06% | 60.85% | 60.78% |
| 16,384 | cuBLAS | -410.42% | -412.38% | -412.82% |
| 20,480 | Fused depth 11 | 57.43% | 57.25% | 57.23% |
| 20,480 | cuBLAS | -330.82% | -329.87% | -329.43% |
| 32,768 | Fused depth 8 | 32.88% | 32.97% | 32.88% |
| 32,768 | Direct paths | -618.97% | -612.94% | -623.88% |

Each cell gives median GPU time saved across four rounds. For every
input we warm up both methods twice, including a full checked call.
Each adjacent pair of rounds reverses execution order. On the middle
seed we run the direct comparison first. Strassen runs first on the
other two. The 12 rounds in a row below cover three input draws,
with repeated calls on each. Each order restarts the generator at the
same three seeds. The concatenated sparse input stream matches the
first dense operand at 16,384, itself a prefix of that at 20,480.
Treat each order separately. The full range and order splits describe
these runs only.

| Order | Control | GPU saving range | Grid first | Grid second | Control error | Grid error |
|---:|---|---:|---:|---:|---:|---:|
| 16,384 | Fused depth 11 | 60.76% to 61.10% | 60.84% | 60.89% | 0.000145 | 5.55e-06 |
| 16,384 | cuBLAS | -413.33% to -403.98% | -412.82% | -410.09% | 2.29e-06 | 5.55e-06 |
| 20,480 | Fused depth 11 | 57.19% to 57.47% | 57.25% | 57.29% | 0.000154 | 5.62e-06 |
| 20,480 | cuBLAS | -331.98% to -327.92% | -329.85% | -330.81% | 1.81e-06 | 5.62e-06 |
| 32,768 | Fused depth 8 | 32.82% to 33.05% | 32.91% | 32.88% | 1.88e-05 | 4.11e-06 |
| 32,768 | Direct paths | -633.00% to -551.39% | -618.97% | -590.84% | 8.11e-07 | 4.11e-06 |

Errors are maximum relative Frobenius errors over the three inputs.
Every call used for validation starts from a NaN-filled destination.
All entries are compared with a full FP64 reference. The pre- and
post-timing errors and output hashes must repeat. The two grid sessions
for the same input must also agree. TF32 is disabled. The archived
environment used NumPy 2.4.4, CuPy 14.3.0 and CUDA runtime 12.9.
The [offline audit](confirmation.py) checks the selected arithmetic,
implementation hashes, input identities, balanced ordering, complete
error records and all derived CSVs. A new hardware replay must match the
archived input and output bytes. Floating-point library or hardware
changes may break that strict comparison.

## Input portability

On both machines we generated the first 2,097,152 values using
NumPy 2.4.4 and seed 64001. The first differing value was at
zero-based index 1,717,586. The preceding values matched byte for
byte. At that index the Linux x86-64 host produced -3.8019843
and the Apple M5 running macOS produced -3.8019845. Their FP32
representations differ by one step. All three CUDA orders begin
with this stream for that seed. Identical version numbers alone
cannot establish exact replay.

~~~python
import hashlib
import numpy as np
x = np.random.default_rng(64001).standard_normal(2**21, dtype="f4")
print(hashlib.sha256(x).hexdigest(), x[1717586], x.view("u4")[1717586])
~~~

| Host | First 8 MiB SHA-256 | Bits at that index as unsigned integer |
|---|---|---:|
| Linux x86-64 | 1f90a1acc38a49b21f9757f31f2d4dda66530d0135bb7bfcd1d794bc33f528ac | 3228783542 |
| macOS arm64 | 121124e882e07a2e57a7e3f6b091bbe867260b282247495780ca2dd744c9fa39 | 3228783543 |

Run `python3 -B t-two-repro.pyz inputs` to reconstruct all 18 input
hashes on the CPU. Add `--ssh user@host --remote-dir t-two` to use
a remote installation. Both this test and live confirmation check
the first 8 MiB before planning. A matching prefix alone is
insufficient. The checker still requires every full input digest.
Offline verification of the archived data and separate Metal jobs
do not depend on regenerating the Linux stream.

## Setup and memory

| Order | Card | Host plan | Peak host RSS | Grid workspace | Tree workspace |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 0 | 311.13 s | 25.01 GiB | 26.87 GiB | 1.48 GiB |
| 20,480 | 1 | 311.13 s | 31.76 GiB | 37.84 GiB | 2.31 GiB |
| 32,768 | 0 | 30.88 s | 3.19 GiB | 29.51 GiB | 3.12 GiB |

| Order | Grid build (s) | Strassen build (s) | Direct build (s) |
|---:|---:|---:|---:|
| 16,384 | 368.2213 | 2.4685 | 0.000063 |
| 20,480 | 239.0690 | 2.5403 | 0.000089 |
| 32,768 | 7.4159 | 0.0034 | 0.000870 |

Build times cover the program construction and synchronization recorded
by each driver. Each dense program was built once and reused for all
three inputs. The sparse row gives medians over three separately built
geometries. Host planning is separate. The first call can incur extra
costs such as lazy compilation, so the tables do not give total time
from a cold start.

CUDA events measure both input maps, all products and recovery to ordinary
coordinates. Wall time includes submission and synchronization. The clocks
exclude the host plan, upload, program construction, compilation, reference,
validation and warm-ups. The dense jobs shared one bank built in about
327 seconds including serialization. Both records carry the same plan
construction time before serialization. The dense jobs ran concurrently
on separate GPUs. The earlier sparse job finished before the dense timing
runs. Peak host memory is per process. Workspace in the summaries
counts the storage reported by the builders. For the cycle, add
671,802,644 projection table bytes and 192,109,672 tiling table bytes to
the raw 30,825,217,104 base bytes. The tables above and in the CSVs
include the resulting 29.51 GiB. Inputs, outputs, validation buffers
and library allocations require additional memory. Dense grid and
tree programs use the same arena.
These are steady-state comparisons. A one-off request also pays setup.

At order 16,384 the median paired wall-time difference was about 2.87 seconds per product against the tree. The grid build alone took 368 seconds while both dense jobs shared the host. The measured saving concerns repeated use of a prepared circuit. Host contention, plan reuse and input preparation can change end-to-end time.

## Replay

From the directory containing [t-two-repro.pyz](../../../t-two-repro.pyz),
choose new output paths. The first command is offline. The second measures
one dense order. Use 20480 or 32768 for the other orders. The third
checks the new results using the exported standalone reader.

~~~sh
python3 -B -S t-two-repro.pyz verify --output tables
python3 -B t-two-repro.pyz cuda --suite confirm --orders 16384 --gpu 0 --output live
python3 -B -S tables/selected-grids.pyz --check confirm --orders 16384 --results live
~~~
