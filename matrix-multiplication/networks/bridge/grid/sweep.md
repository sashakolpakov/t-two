# What changes when both programs share data?

[Paper, §§20.14–20.21](../../../../manuscript/harmonic.pdf#page=72) · [Offline comparison by order](../../orders/all-orders.html) · [CUDA trials](sweep.csv) · [M5 trials](m5/shuffle.csv) · [Original schedules](README.md) · [Run locally or over SSH](../../../../REPRODUCING.md#verify-and-run-the-selected-carriers)

The [primary benchmark for §§20.20–20.21](leaf10/confirmation.md) uses 72 paired rounds on three seeds held out from tuning. Against fused Strassen, the grouped dense grids saved **60.88%** at 16,384 and **57.27%** at 20,480. The tiled sparse grid saved **32.88%** at 32,768. The direct controls won all 36 of their rounds. Each control has separate measurements of the grid.

The earlier two-seed trials below isolate changes in scheduling. On the 16-group cycle the grid uses 25.97% fewer operations than the arithmetic-minimizing tree. With register joins alone it lost every round against fused depth eight. [Projecting on chip](traffic/README.md#shared-projection-on-the-cycle) and removing intermediate copies saved 8.76% against that control. [Cache tiling](traffic/README.md#cache-tiling-on-the-same-cycle) then saved 26.00% against shared projection in a separate pair.

## Removing the dense product buffer traffic

At 16,384 and 20,480 the [grouped schedule](leaf10/README.md) retains the same weighted grid and fused signed control as the initial sweep. These two-seed sessions include the tuning seed and reproduce both output hashes. The columns compare savings against the same tree in separate sessions.

| Order | Initial band saving | Fused tree ms | Grouped grid ms | Grouped grid saving |
|---|---:|---:|---:|---:|
| 16,384 | 20.20% | 4716.14 | 1856.57 | 60.64% |
| 20,480 | 7.99% | 7657.03 | 3268.07 | 57.32% |

[Full pairs](leaf10/prefix.csv) · [Separate stage measurements](leaf10/prefix-stages.csv)

## Same carrier, two implementations of the signed control

Both programs multiply the same resident FP32 matrices and produce the full ordinary output on an RTX A6000. For each choice of grid we compare two signed schedules separately. Each signed tree has the same depth, leaf side, maps and price in the two tests. The [first implementation](signed.py) materializes final inputs and products. The [second](signed_fused.py) shares the seven operand pairs on chip and recovers the quadrants before writing. It can also regroup the preceding one- and two-level passes. The depth-first prefix length agrees on all seven orders. These timings measure the complete implementation change.

The [selection check](higher_audit.py) recovers the arithmetic minimizer on both sides. In §16 the dense selector chooses a single grid of digit length 32 and weight 5 for every listed order from 8,192. No outer split, remainder or padding enters these products. The 2,048 row uses the §20.10 shared rule with digit length 16, weight 3 and leaf side 4. Its comparison with 10,240 alone cannot isolate an effect of order.

Each time column below is a separate median in milliseconds. The saving uses eight within-round ratios, so dividing the printed time columns may give a different percentage. The signed column identifies the depth and leaf side. A negative percentage means the grid took longer.

| Order | Grid leaf | Signed depth / leaf | Ops saved | Original ms | Grid ms | Saved | Fused ms | Grid ms | Saved |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 4 | 8 / 8 | 23.41% | 23.54 | 30.27 | −28.56% | 13.29 | 30.06 | −126.26% |
| 8,192 | 4 | 10 / 8 | 27.50% | 1,170.67 | 1,186.37 | −1.30% | 669.72 | 1,189.26 | −77.60% |
| 10,240 | 5 | 10 / 10 | 28.35% | 2,092.37 | 1,638.39 | +21.69% | 1,087.86 | 1,640.64 | −50.84% |
| 12,288 | 6 | 10 / 12 | 28.97% | 2,738.05 | 2,379.62 | +13.08% | 1,532.08 | 2,384.96 | −55.64% |
| 14,336 | 7 | 10 / 14 | 29.44% | 4,033.15 | 3,099.40 | +23.15% | 2,126.24 | 3,100.37 | −45.82% |
| 16,384 | 8 | 11 / 8 | 29.33% | 8,226.04 | 3,763.60 | +54.25% | 4,716.74 | 3,764.14 | +20.20% |
| 20,480 | 10 | 11 / 10 | 28.36% | 14,683.76 | 7,046.96 | +52.01% | 7,659.16 | 7,047.59 | +7.99% |

In the original measurement at 10,240 the grid saved 24.79% against ten signed levels. Repeating the comparison with the new memory layout gave 21.69% against the same control. Fusing the last signed split changed the grid's saving to −50.84% at the same depth and 28.35% arithmetic advantage. The direct library and shallow three-level HS2 are different controls. The 88.55 ms for HS2 in the [earlier study](../../../../manuscript/harmonic.pdf#page=63) illustrates why minimizing the arithmetic price alone is a poor way to pick a fast time reference.

Against the original code the first measured win within the 32-grid series came at 10,240. Against the fused code it came at 16,384. There the signed depth increases and the weighted leaf fills all 64 accumulator positions. At 20,480 the fused comparison still favored the grid by 7.99%. Every sign held in all eight rounds on both clocks. The data show a reversal between sampled orders. They do not establish a monotone threshold or superiority against the fastest available multiplication.

### Streaming by the first digit

[The banded implementation](bands.py) retains the left projection omitting the first digit across all bands. Each other projection belongs to one band. At its first segment a row of the transposed test map assigns the first signed value. Later segments reload the partial sum and add the remaining entries in order. The [independent check](test_bands.py) reconstructs these segments, visits, signs and operation counts. Every point product is evaluated once. Warp layouts use 32, 32, 64, 64, 64 and 128 accumulator positions for leaf sides 4, 5, 6, 7, 8 and 10. Only the square of the leaf side contributes useful entries. The mathematical operation price counts the useful arithmetic. Instruction totals also depend on lane occupancy and compilation.

At 10,240 the new layout reduced weighted scratch and tables from 33.30 GiB to 14.97 GiB. At 20,480 it used 37.84 GiB. The two resident inputs and the ordinary output require another 4.69 GiB there. The full FP64 references were computed before allocating the grid and retained in host memory for validation.

The [map cache](plan_bank.py) stores one verified set of tables per digit length. Preparing the archived 32-grid tables took 209.22 seconds before serialization. These tables and the order-specific layout are reused across both comparisons. The repeated build times in each seed record refer to that one build. They should be counted only once for a cold start. The methods use the same scratch arena in turn. The workspace columns count each method's own explicit allocations including its tables. Input, result, library and context memory are additional.

## Keep block width fixed and change the support

[Register joins](sparse_join.py) assign a 4 × 4 product to 16 lanes. Around the 16-group cycle each inner index contributes a two-by-two rectangle of paths. Two left and two right forms give four products, with each input used twice. Two outputs are complete immediately. A diagonal waits for the next rectangle, and the first diagonal waits for the final rectangle. Products on the same output are summed before the common adjoint. Both controls also traverse only supported paths. The [fused cycle control](sparse_control.py) shares the last seven pairs and keeps the corresponding partial sums on chip. All nonzero blocks, including the output, keep the same ordering across a pair.

| Support | Control | Ops saved | Control ms | Grid ms | GPU time saved | Grid wins |
|---|---|---:|---:|---:|---:|---:|
| One block | Depth 8 | 23.41% | 23.52 | 22.66 | +3.66% | 8/8 |
| One block | Fused depth 8 | 23.41% | 13.30 | 22.86 | −71.94% | 0/8 |
| One block | Direct | 65.56% | 0.924 | 22.88 | −2,379.91% | 0/8 |
| Cycle | Shared depth 8 | 25.97% | 1,043.26 | 1,008.48 | +3.34% | 8/8 |
| Cycle | Fused shared depth 8 | 25.97% | 529.60 | 1,007.94 | −90.33% | 0/8 |
| Cycle | Direct paths | 69.99% | 52.49 | 1,010.74 | −1,824.71% | 0/8 |

These 2,048-wide runs use the original 321 slabs. The first-digit bands above are a separate implementation. Against the original signed code the [staged grid](summary.csv) took 38.08 ms for one block and 1,512.53 ms for the cycle. The 3.34% cycle gain after fusion comprises eight GPU wins and seven wall-clock wins. The before and after measurements were in separate sessions. The one-block comparison moved from card 0 to card 1. The cycle stayed on card 1. We do not treat them as paired measurements of the gain from fusion alone.

An initial version of the fused signed control failed the full-output check on the wraparound diagonal. We initialized the two seven-entry accumulators and checked both permutations against the direct product. No failed trial entered the timings. Every input and output hash in the six completed comparisons above matched its corresponding [original run](README.md). On [M5](m5/shuffle.md) we also paired two implementations of the same dense grid directly. SIMD shuffles reduced the median from 156.96 to 97.44 ms, saving 39.00% with identical hashes. In a separate pair the shuffled grid took 19.73 times as long as direct MPS.

## Projecting before the products leave shared memory

In [three two-seed comparisons](traffic/cycle-pairs.csv) the selected grid took 483.34 ms versus 529.63 ms for fused depth eight, 483.19 ms versus 1,007.96 ms for the previous grid and 483.28 ms versus 52.93 ms for direct paths. Each pair used full outputs and four rounds per seed. GPU savings were respectively 8.76%, 52.07% and −814.47%. [The counter study](traffic/README.md#shared-projection-on-the-cycle) applies the original model to this schedule separately.

## Reusing inputs across CUDA blocks

In the [two-seed study](traffic/tiled-pairs.csv) the cache-tiled grid beat fused depth eight in all eight rounds, 356.62 ms versus 529.73 ms. In a separate pair it saved 26.00% against the previous projection with identical output bytes. Direct paths won their own pair at 50.99 ms versus 357.95 ms. The [timed stages](traffic/tiled-stages.csv) improved from 68.89 to 58.11 ms for inputs, 299.32 to 233.48 ms for the middle kernel sequence and 115.73 to 64.93 ms for output recovery. [Counter readings](traffic/tiled-transfer.csv) show 37.41% less DRAM traffic between the grids, despite just 1.73% fewer logical references.

## Arithmetic and logical data accesses

For a cycle with q ≥ 3 groups, width L and 2q occupied blocks on each side there are 4q supported paths and 3q outputs. This gives x = 7/4 for the selector, independent of q. With R grid points and map charges α, β, γ, the [shared formulas](../../sparse/depths.md#when-both-methods-share-the-maps) reduce to

~~~
weighted     q u² [8Ru + 2α + 2β + 3(γ − R)]
signed j     q L² [8L(7/8)^j − 3 + (35/3)((7/4)^j − 1)]
direct       q L² (8L − 3)
~~~

The factor q cancels in every ratio. Growing the matrix by adding groups at fixed width preserves this arithmetic advantage. Increasing the width is a different experiment and can change the selector.

The [access model](access.py) counts four bytes for each read or write of FP32 matrix data in the kernel source. It includes repeated references, skips register and shared-memory accesses, and omits addresses, map coefficients, cache behavior and transaction sizes. Neither the [counts](access.csv) nor timing profiles measure physical DRAM traffic.

| Support | Grid GiB | Fused signed GiB | Grid ops/byte | Signed ops/byte | Break-even λ |
|---|---:|---:|---:|---:|---:|
| One block | 16.83 | 7.91 | 0.327 | 0.909 | 0.189 |
| Cycle | 648.02 | 325.64 | 0.474 | 1.275 | 0.334 |

For a charge C + λV on arithmetic C and logical bytes V, the signed implementation is cheaper above λ = (C₈ − Cᵂ)/(Vᵂ − V₈), in operations per logical byte. This sensitivity test uses the two fixed schedules. The [follow-up calibration](traffic/README.md) fits coefficients against GPU time, physical DRAM reads and writes, and L2 traffic. The fused cycle's measured DRAM ratio is 1.891.

On the cycle, keeping the joined inputs on chip removes at least 243.91 GiB of writes and reloads. For the remaining product array a store and one read per cell cost 182.93 GiB. Counting actual source references gives 284,125,830,144 bytes for the gate stores and reads because most gates reach two projections. In the CSV, stores belong to `last` and reads to `project`. The latter also includes projection output stores.

### Separate CUDA events

[The diagnostic](stages.py) replays the same launch lists and inputs, placing events between successive groups of kernels. It checks the output hashes and FP64 errors against the full calls. Each column is a median over eight rounds in milliseconds. The extra events can affect elapsed time, so these observations are separate from the primary timings. Column medians need not add up to the median total.

| Support | Method | Input maps | Joined products or final split | First projection | Remaining recovery | Total |
|---|---|---:|---:|---:|---:|---:|
| [One block](stages-1.json) | Grid | 3.966 | 11.147 | 6.478 | 2.429 | 24.105 |
| One block | Fused signed | 6.151 | 4.230 | — | 2.938 | 13.321 |
| [Cycle](stages-16.json) | Grid | 121.676 | 563.225 | 208.511 | 115.725 | 1,009.248 |
| Cycle | Fused signed | 211.332 | 159.762 | — | 158.773 | 530.018 |

The grid's middle kernel forms operands, multiplies 4 × 4 leaves, merges paths and stores the resulting gates. The first projection reads them. Together these stages took a median **76.48%** of each cycle call. Even the fastest middle kernel across the eight cycle rounds (563.01 ms) exceeded the slowest complete fused signed call (534.16 ms). No improvement confined to the outer maps can close that gap while the middle kernel costs this much. The signed final split includes its own input assembly, seven products and local recovery. These boundaries differ, so one cannot interpret the middle columns as isolated dot-product rates.

## Protocol and reproduction

The trials use two Gaussian input pairs with seeds 20261222 and 20261223. Both methods see the same bytes within a comparison. Different host builds can give different Gaussian bytes for the same seeds. CUDA used NumPy 2.4.4, CuPy 14.3 and runtime 12.9 with TF32 disabled. The higher-order jobs used card 1 at 14,336 and 16,384 and card 0 otherwise. The join experiments used card 1. Independent jobs could run on the other card. Device identity is fixed within each comparison.

Two warm-ups per method include full-output validation against FP64. Four rounds per seed use a randomized order and its reversal, twice. CUDA events surround all numerical kernels including maps and recovery. Wall timings also cover submission through synchronization. Input construction, host planning, compilation, allocation, transfers and checks are outside the clocks. A post-timing replay must give identical output bytes and errors. The different banded evaluation gave different FP32 grid hashes from the original schedules at 2,048 and 10,240. Input and original signed hashes agree across those repeats. The banded grid reproduced its own hashes across the two signed controls.

Run from this directory. The first four checks use the standard library. The next three require NumPy and the last two require a C++ compiler. Use Python 3.11 or later with assertions enabled.

~~~sh
python3 -B -S sweep.py | cmp - sweep.csv
python3 -B -S access.py | cmp - access.csv
python3 -B -S stages.py
python3 -B -S m5/audit_shuffle.py | cmp - m5/shuffle.csv
python3 -B access.py --rebuild | cmp - access.csv
python3 -B test_bands.py
python3 -B m5/audit_shuffle.py --rebuild
python3 -B -S test_signed_fused.py
python3 -B -S test_sparse_control.py
~~~

For fresh timings, use the [portable archive](../selected-grids.pyz) in a writable directory. Every invocation checks the archived records before starting. Choose unique output paths. The optional stage replay checks the exact A6000 environment's inputs and results against the recorded profiles. For SSH see the [reproduction guide](../../../../REPRODUCING.md#verify-and-run-the-selected-carriers).

~~~sh
python3 -B ../selected-grids.pyz --run sweep --orders 8192 10240 12288 14336 16384 20480 --output new-dense
python3 -B ../selected-grids.pyz --run joins --output new-block
python3 -B ../selected-grids.pyz --run joins-cycle --output new-cycle
python3 -B ../selected-grids.pyz --run projection --output new-projection
python3 -B ../selected-grids.pyz --run tiled --output new-tiled
python3 -B ../selected-grids.pyz --run stages --output new-events
python3 -B ../selected-grids.pyz --run m5-shuffle --output new-m5
~~~

Omit `--orders` to include 2,048. The GPU tests used 48 GiB cards. Allow 8 GiB of temporary disk for the band tables, plus host memory for the plans, two full input pairs and FP64 references. A host without sufficient memory should run a smaller subset. The runner stops if the requested carrier cannot fit.
