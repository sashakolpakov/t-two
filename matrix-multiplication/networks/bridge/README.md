# Which measurements execute the selected construction?

[Paper, §§20.12–20.21](../../../manuscript/harmonic.pdf#page=71) · [Selected CUDA runs](grid/README.md) · [Full timing report](../orders/all-orders.html)

A carrier here specifies which blocks, linear forms and products are used, with the coefficients, recursion and leaf sizes fixed by the selection rule. The rule is applied before timing. A schedule may compute a repeated form once, pack it differently, pass it between lanes or use a buffer again after its last read. A change to the grid, the outer formula or the stopping depth needs its own arithmetic and timing comparison. Clearing a percentage threshold alone does not identify the construction.

| Claim in the paper | Required choice | What the measurements establish |
|---|---|---|
| §8, ten blocks per side | Pack 25, 10 and 5 disjoint cubes for TG, TU and TT | The [36 original records](../masked-pairs.csv) use those cubes and 255, 144 and 75 whole-block GEMMs. [Audit](audit_masks.py) |
| §16.3, same masks | Insert the stated weighted circuit into each surviving product, compare to independent trees | The outer cube choices agree. No complete timing of this composition is claimed. |
| §16.2, dense 10,240 | One uncut grid with digit length 32, weight 5, leaf 5, no prefix | [Finite selector and CUDA protocol](grid/README.md). Against depth ten, the [selected grid](grid/selected-10240.csv) saved 28.35% of operations and 24.79% of GPU time in eight wins. HS2 took less time in a separate test. |
| §§20.10, 20.13, dense 2,048 or cycle 32,768 | One grid per active block of side 2,048, digit length 16, weight 3, leaf 4, with shared maps | [Four original A6000 comparisons](grid/summary.csv). The original grid schedule lost all eight rounds in each pair and in the [dense M5 test](grid/m5/summary.csv) against direct MPS. |
| §§20.14–20.15, W16 | Keep the grid and the depth-eight tree fixed, fuse joins and the final signed split | [Both supports](grid/sweep.md) show a win against the original tree and a loss against the fused tree. [M5](grid/m5/shuffle.md) isolates the 39.00% gain over the same grid. |
| §20.16, larger dense orders | One grid of digit length 32 and weight 5 at all six orders, minimizing signed depth on the other side | [Paired order sweep](grid/sweep.csv). At 10,240 the grid saves 21.69% against the original tree and takes 50.84% longer against the fused implementation of that tree. At 16,384 the grid saves 54.25% and 20.20%, respectively. At 20,480 it saves 52.01% and 7.99%. |
| §§20.17–20.18, CUDA traffic | Repeat the identical programs with full-output checks. Collect CUPTI counters and timings on separate invocations | [Hardware measurements and cost fits](grid/traffic/README.md) cover 31 configurations and eight withheld orders. The M5 probe supplies timestamps only. |
| §20.19, cycle 32,768 | Keep the width-2,048 weighted grid, compute the first projection in shared memory and skip input copies | [Shared projection](grid/traffic/cycle-pairs.csv) saved 8.76% against the fused depth-eight tree and 52.07% against register joins. Direct paths were faster. |
| §20.20, cycle 32,768 | Reorder independent rows, batch nearby prefixes and keep private recovery values in registers | [Tiled cycle](grid/leaf10/confirm-32768.json) saved **32.88% against fused depth eight**. Direct paths were 7.19 times as fast. |
| §20.21, dense orders 16,384 and 20,480 | Preserve W32, fuse products with projection and group shared inputs | [Grouped dense grids](grid/leaf10/confirm.csv) saved **60.88% and 57.27%** against fused depth eleven. The grids took 5.12 and 4.30 times as long as cuBLAS. |
| Proposition 25, dense D2 | Order-20 cyclic LITA, compared to three signed levels with two strips | [Separate schedule prices](../repro/counts.csv). D2's CUDA crossover applies to that comparison alone. |
| §20.12, one signed level | Preserve all 448 signed products on the cycle, change map reuse | [M5](metal/README.md) and [A6000](cuda/README.md) isolate reuse in the signed control. |

The [primary 72 rounds](grid/leaf10/confirmation.md) used fixed schedules on three inputs per order, seeds 64001, 64002 and 64003. Separate pairs with fused Strassen and direct multiplication each covered 12 rounds. The grid won all 36 comparisons with Strassen and direct multiplication won its 36 rounds.

The [earlier cache-tiling study](grid/traffic/tiled-events.json) used two inputs, including the tuning seed. The grid preserved all 329,936,104,704 operations, 25.97% fewer than the minimizing shared signed depth. [Measured DRAM traffic](grid/traffic/tiled-transfer.csv) fell from 297.94 to 186.47 GiB relative to shared projection, with identical output bytes. The [counter study](grid/traffic/README.md#cache-tiling-on-the-same-cycle) and [dense stage measurements](grid/leaf10/prefix-stages.csv) retain the earlier inputs.

## Why the carrier check matters

At order 10,240 a signed split above seven grids of digit length 16 uses 527,805,777,500 operations. It beats the arithmetic reference by 25.19%, exceeding the uniform 24.73% bound. The [published selector](../weighted_bound.py) instead spends 505,508,808,975 operations on a single grid of digit length 32. The first timing is [excluded](grid/excluded/README.md). Likewise the unrestricted uncut search over sparse widths can change the selected circuit above block side 2,048. See the [exact 4,096 example](../sparse/depths.md#when-both-methods-share-the-maps).

The [minimum leaf study](policy/README.md) shows how the price changes when a device favors larger leaves. It is a sensitivity calculation. It cannot authorize a different carrier in a timing of the paper's selector.

## What sharing buys in the signed control

For cycle width L the dense order 4L and cycle order 16L have the same number of scalar multiplications. Each uses 64L³ directly or 56L³ with one signed split. The table shows the percentage of GPU time saved by sharing versus the same signed split performed independently per path. The last two columns compare that shared split with direct supported paths.

| L | Arithmetic saved by sharing | M5 vs independent | CUDA vs independent | M5 vs direct | CUDA vs direct |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.1738% | 17.39% | 19.69% | −32.61% | −52.95% |
| 1,024 | 0.0870% | 13.88% | 14.93% | −15.71% | −22.12% |
| 2,048 | 0.0436% | 2.27% | 8.39% | 7.37% | −4.23% |

Sharing saves 41.67% of the signed tile storage. It also changes accumulation and traffic. The timings include those effects. The two platforms used matching seeds, geometry and ordering, with identical input bytes inside each comparison. Only 4 of 32 input arrays had the same SHA-256 across hosts, including none of the 24 in the three matched sizes. Compare percentages within each platform.

## Portable reproduction

The [selected-grid archive](selected-grids.pyz) verifies 42 weighted comparisons across the six original pairs, 22 earlier follow-ups, [three shared projection pairs](grid/traffic/cycle-pairs.csv), [three cache tiling pairs](grid/traffic/tiled-pairs.csv), [two dense prefix pairs](grid/leaf10/prefix.csv) and [six fresh-input confirmations](grid/leaf10/confirmation.md) with `python3 -B -S selected-grids.pyz`. For live measurements, see [local and SSH commands](../../../REPRODUCING.md#verify-and-run-the-selected-carriers). The archive extracts into a temporary directory under the working directory. Use `python3 -B -S bundle.py` here to verify every archived source and record against the checkout. Add `--write` to regenerate the archive.

The [combined package](../t-two-repro.pyz) includes that archive. From its directory, use fresh output names. The offline command writes the six primary rows to `tables/selected/confirm.csv`. The CUDA command runs all three orders. Add `--orders 32768` for the cycle alone.

~~~sh
python3 -B -S t-two-repro.pyz verify --output tables
python3 -B t-two-repro.pyz cuda --suite confirm --output fresh
~~~

The [24-round SSH check](../repro/runs/README.md#sparse-confirmation-over-ssh) reran the three-seed sparse case separately. The [earlier SSH repeat](../repro/runs/README.md#tiled-cycle-over-ssh) uses the two original inputs and three controls. Run `python3 -B -S test_package.py` here to check the archived two-seed replay, CSV exports and profile matching.

For the earlier two-seed experiments, use `cuda --suite tiled` for the cycle and `cuda --suite prefix` for the [dense stage study](grid/leaf10/README.md). The standalone equivalent for one dense order is `python3 -B selected-grids.pyz --run prefix --orders 20480 --output dense`.

## Audit without a GPU

Run from this directory with Python 3.11 or later. Keep assertions enabled.

~~~sh
python3 -B -S audit_masks.py
python3 -B -S verify.py
python3 -B -S verify.py --csv
python3 -B -S policy/check.py
python3 -B -S grid/replay.py
python3 -B -S grid/m5/audit_w16.py
python3 -B -S grid/m5/audit_shuffle.py
python3 -B -S grid/sweep.py | cmp - grid/sweep.csv
python3 -B -S grid/traffic/check_cycle.py
python3 -B -S grid/traffic/tiled_check.py
python3 -B -S grid/leaf10/check.py
python3 -B -S grid/leaf10/confirmation.py
~~~

The mask audit checks the optimum in the paper's restricted library and regenerates both platforms' plans and sources. The signed audit compares schedules, counts, paired timings and input hashes. The [weighted audit](grid/README.md) replays both selection rules and checks the raw records. The earlier D2 and mask measurements remain separate controls in the combined package.
