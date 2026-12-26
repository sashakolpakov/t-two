# GPU comparisons by order

[Interactive offline report](all-orders.html) · [Timings](timings.csv) · [Operation counts for the cycle](cycle-costs.csv) · [Sparse comparisons, §§20.6–20.11](../../../manuscript/harmonic.pdf#page=66) · [Selected grids, §§20.12–20.21](../../../manuscript/harmonic.pdf#page=71)

The report covers 767 comparisons at 38 matrix orders from 192 through 98,304. Start with **Fresh seeds** for six paired tests of the selected grids on new inputs. Select **All records** to search by device, order, product, session, method or source. The download button exports the selected rows. Some comparisons share rounds or inputs, which limits the number of independent replications. The [separate SSH package check](../repro/runs/README.md#tiled-cycle-over-ssh) repeats the original tiled inputs and is excluded from these totals.

## What was timed?

| View | Rows | Comparison |
|---|---:|---|
| Fresh seeds | 6 | Fixed A6000 grid schedules against fused Strassen and direct multiplication at three orders |
| Carrier sweep | 30 | M5 shuffle trials and A6000 grid schedules with separate timing controls |
| Matched runs | 34 | Six measured comparisons for the selected weighted grids on M5 and A6000 and 28 one-level controls across both devices |
| Block sparse | 66 | The original cycles, one and two signed levels, variant schedules and direct controls with and without layout costs |
| Scalar CSR | 14 | Two fixed irregular supports, with separate single-call and repeated-use protocols |
| Dense | 60 | D2 and schedule variants, HS2, library calls and the two-method tests at 3,072 |
| Masks | 42 | Ten-block tridiagonal left factors, paired with general, triangular or tridiagonal right factors |
| Small blocks | 124 | Smaller grids, including the two-band and thirteen-product studies |
| Small dense | 32 | General products in the smaller four-method sweep |
| M5 archive | 359 | Earlier full-product Metal comparisons in their original naming conventions |

The table covers whole-product comparisons and the fixed-support CSR series. It omits isolated stages, kernel tuning microbenchmarks and error-only trials. The [two-method viewer](../paired-products.html) gives the raw rounds for the main 26 comparisons. The [depth viewer](../sparse/comparison.html) includes both clocks for the 14-width sweep.

In the timing CSV, `n` is the matrix order and `side` the stored block side where applicable. Both `pct` (time saved) and `ops` (scalar operations saved) are percentages against the named control. Negative time savings indicate losses. A blank operation count means no count supplied. Timing percentages use paired ratios, so they can differ from ratios of the displayed medians. Some early Metal comparisons use rounded ratios. The `clock` column distinguishes the GPU and wall timers. Where `calls` is present, the times cover that many products per round. Record paths are relative to [networks/](../).

The ten-block mask counts use the [packed groups](../hexagon_masks.py) with 25, 10 and 5 substitutions for TG, TU and TT. A classical tile product of side $w$ costs $w^2(2w-1)$ operations in this model. Each substitution saves $w^2(2w-15)$ after [accounting for all the signed maps](../sparse/theory.md#arithmetic-for-independent-cubes). At order 10,240 this saves 8.86%, 6.45% and 6.21% against admissible paths. The comparison to dense HS2 uses the [Metal register schedule](../../half-trials/summary.csv) or the [CUDA counts](../repro/counts.csv). These are algorithm counts, independent of library instruction choices.

## Fresh seeds

These [six primary comparisons for §§20.20–20.21](../bridge/grid/leaf10/confirmation.md) use seeds 64001, 64002 and 64003 after fixing the weighted schedules. The [72 paired rounds](../bridge/grid/leaf10/confirm-rounds.csv) include 36 wins against fused Strassen and 36 losses against direct multiplication.

| Order | Grid schedule | Fused Strassen depth | GPU saved against tree | Grid / direct GPU time |
|---:|---|---:|---:|---:|
| 16,384 | Grouped dense prefixes | 11 | **60.88%** | 5.12× |
| 20,480 | Grouped dense prefixes | 11 | **57.27%** | 4.30× |
| 32,768 | Cache-tiled cycle | 8 | **32.88%** | 7.19× |

Direct uses cuBLAS on dense inputs and admissible paths on the cycle. The [subsequent SSH check](../repro/runs/README.md#sparse-confirmation-over-ssh) repeats the sparse case in 24 rounds on the same inputs and is excluded from these comparisons.

Each control has its own grid timings and four order-balanced rounds per input. The reported saving is the median of the 12 paired GPU percentages. The two controls share inputs, so the six rows cover nine distinct order and seed combinations. The [confirmation checker](../bridge/grid/leaf10/confirmation.py) verifies the schedules, distinct input digests, agreement of grid outputs across pairs, errors and both clocks. The report reads the three `confirm-N.json` files through that checker and recomputes the arithmetic costs.

## Carrier sweep

These 30 comparisons combine the [initial 22](../bridge/grid/sweep.md), two dense [prefix tile trials](../bridge/grid/leaf10/prefix.csv) and three pairs each for [shared projection](../bridge/grid/traffic/cycle-events.json) and [cache tiling](../bridge/grid/traffic/tiled-events.json) on the sparse cycle. The original prefix and cache-tiling experiments included one tuning seed. Their eight paired rounds stay separate from **Fresh seeds**.

Choose a **Device**, **Weighted schedule** and **Control** on the overview tab. **View and export carrier sweep** opens the selected comparisons with their source records. Use **Save filtered CSV** to download them. Reset restores all available sweep rows. Each row uses its own paired rounds. The report keeps the original six weighted trials in **Matched runs** separate.

| Record | Weighted schedule | Control |
|---|---|---|
| higher-*n* | First-digit bands | Original signed |
| pairedfusion-*n* | First-digit bands | Fused signed |
| prefix-*n* | Prefix tiles | Fused signed depth eleven |
| fused-*q*-signed | Register joins | Original signed |
| fused-*q*-direct | Register joins | Direct multiplication on the same support |
| both-*q* | Register joins | Fused signed |
| cycle-events | Shared projection | Register joins, fused signed depth eight and direct paths in separate pairs |
| tiled-events | Cache-tiled | Shared projection, fused signed depth eight and direct paths in separate pairs |
| shuffle | SIMD shuffles | Direct MPS |
| pair-shuffle | SIMD shuffles | Original W16 |

On M5, [SIMD shuffles](../bridge/grid/m5/shuffle.md) combine input assembly with the 4 × 4 leaf products at dense order 2,048. Both W16 implementations perform 5,915,133,392 operations and returned identical output hashes on both seeds. The shuffle kernel won all eight rounds against the original implementation, saving **39.00% of GPU time** and 38.91% of wall time. Against direct MPS it lost all eight rounds. Median GPU times for that comparison were 95.061 ms and 4.825 ms, respectively.

On A6000, **first-digit bands** stream one value of the first grid digit at a time. These comparisons use dense inputs at orders 2,048, 8,192, 10,240, 12,288, 14,336, 16,384 and 20,480. **Register joins** combine input forms with the leaf products in registers. They use a single dense block ($q=1$) or the 16-group cycle ($q=16$), both with block side 2,048. The cycle has matrix order 32,768.

### Prefix tiles on dense inputs

Select **Prefix tiles** and **Fused signed 11** to see the [16,384](../bridge/grid/leaf10/prefix-16384.json) and [20,480](../bridge/grid/leaf10/prefix-20480.json) comparisons. These runs retain the same §16 grid as first-digit bands at each order, with $t=32$, $m=5$ and leaf sides 8 and 10, respectively. Both use a signed control of depth eleven with the final split fused. Each run times that control in its own paired rounds. The two grid schedules were timed separately, so the report gives no paired speedup of one grid schedule over the other.

### Shared projection on the 16-group cycle

**Shared projection** performs the first output projection in shared memory and skips redundant input copies. It preserved the register-join grid’s 329,936,104,704 operations and output hashes on both seeds. The two changes together reduced logical FP32 references from 648.02 to 361.62 GiB. The three comparisons use separate sets of eight rounds on the same two inputs.

| Control | Shared projection GPU ms | Control GPU ms | GPU time saved | Wins |
|---|---:|---:|---:|---:|
| Register joins | 483.193 | 1,007.955 | 52.07% | 8/8 |
| Fused signed depth eight | 483.344 | 529.632 | **8.76%** | 8/8 |
| Direct paths | 483.279 | 52.928 | −814.47% | 0/8 |

The grid saved 25.97% of operations against the minimizing signed depth. GPU savings against that control ranged from 8.30% to 9.31% across rounds. Direct paths were faster by a factor of 9.14 in the median paired comparison.

### Cache tiling on the same cycle

The [cache-tiled schedule](../bridge/grid/traffic/locality.py) groups rows that read common values, processes neighboring grid points in batches and reduces intermediate writes during output recovery. The earlier two-seed study below preserved the order of arithmetic and reproduced both output hashes. Logical FP32 references fell from 361.62 to 355.35 GiB. These stage and schedule comparisons use one tuning input.

| Control | Cache-tiled GPU ms | Control GPU ms | GPU time saved | Wins |
|---|---:|---:|---:|---:|
| Shared projection | 357.433 | 482.773 | 26.00% | 8/8 |
| Fused signed depth eight | 356.616 | 529.726 | 32.69% | 8/8 |
| Direct paths | 357.949 | 50.994 | −604.74% | 0/8 |

Each comparison uses eight fresh paired rounds, including a new measurement of shared projection. Against fused depth eight the grid saved 32.55% to 32.85% of GPU time across rounds and 32.79% of wall time at the median. Direct paths were 7.05 times as fast at the median paired ratio.

### Selection and verification

The [selector](../bridge/grid/selected.py) gives $t=16$, $m=3$ and leaf side 4 at block side 2,048 under §20.10. The larger dense orders use the §16 choice $t=32$, $m=5$ and leaf side $n/2048$. Both signed controls retain the minimizing depth for their support. The fused control executes its final split, seven leaf products and recovery together. It has the same arithmetic price as the original signed control. A saving against either signed tree does not establish a saving against direct evaluation or shallow HS2.

The generator reads the available [A6000 rows](../bridge/grid/sweep.csv), the [prefix tile trials](../bridge/grid/leaf10/prefix.csv) and both [M5 comparisons](../bridge/grid/m5/shuffle.csv), checks each against its JSON record and recomputes the selected grid and control costs. It runs the [shared projection](../bridge/grid/traffic/check_cycle.py) and [cache tiling](../bridge/grid/traffic/tiled_check.py) checks and recomputes each saving from the eight paired GPU ratios. These follow-up trials are separate from the calibration.

## A6000 traffic and timing calibration

**Pre-run ms** uses the product's arithmetic and logical reference counts.
The conversion from logical to DRAM bytes is fitted on other orders
in the same schedule family. **Held-out ms** uses the measured DRAM
count of the omitted order. [Predictions from source counts](../bridge/grid/traffic/projected.csv)
include the number of samples available for each conversion.

In **How much data moved on the RTX A6000?**, select the order and support. The initial selection is the 16-group cycle at order 32,768. Order 2,048 has two entries. **Single block** covers the original grid and register joins. **Dense bands** uses the first-digit schedule. Both entries retain the signed controls measured in their own sessions. The traffic panel adds no rows to the 767 paired comparisons. The [M5 probe](../bridge/grid/m5/traffic/README.md) exposed timestamps only. See [calibration and reproducibility](../bridge/grid/traffic/README.md) for the two A6000 cards.

| Column | Interpretation |
|---|---|
| Ops × 10⁹ | Useful scalar operations in billions, counting a product and addition separately |
| Logical GiB | Four bytes per global FP32 data read or write in the source, including repeated references |
| DRAM GiB | Measured reads plus writes, with the two components shown below the total |
| L2 GiB | Measured traffic at L2, reported separately from DRAM |
| GPU ms | Median GPU time from the eight original rounds |
| Replay ms | Two fresh GPU timings, collected separately from the counter measurements |
| Fit ms | Estimate from all eligible observations |
| Held-out ms | Estimate using measured traffic after excluding this order from training |
| Pre-run ms | Estimate using logical traffic with conversion learned at other orders |

The [logical counts for stored blocks](../bridge/grid/traffic/block_counts.py) and [dense bands](../bridge/grid/traffic/dense_counts.py) exclude indices, scale tables, registers and shared memory. The [hardware measurements](../bridge/grid/traffic/capture.py) use CUPTI counters over a complete product. The DRAM bars use a common scale within the selected case. L2 and DRAM measure different points in the memory system. Adding them would count some transfers twice.

The calibration estimates time as $aC+bD$, where $C$ counts operations and $D$ counts measured DRAM bytes. For $a>0$ this is a scaled $C+\lambda D$ with $\lambda=b/a$. The fit uses nonnegative coefficients and gives each eligible observation equal weight in relative error. The percentage beneath a held-out estimate is $100(\widehat T/T-1)$, where $T$ is the original GPU median. A positive value means the prediction was too high. A held-out estimate still uses the measured traffic of that execution.

Direct controls have no logical count or fitted time here. The two repeated signed controls under **Dense bands** at 2,048 also have no fitted times, so the calibration counts each schedule only once at that order. The report embeds the available rows of `../bridge/grid/traffic/observations.csv` and hides this panel if the file is absent.

## Matched runs

**Five original timing comparisons evaluate the weighted choice in §20.10.** Select **Matched runs** and search for “§20.10”. The stored block side is 2,048. With $a,b$ input blocks, $D$ output blocks and $T$ paths, $x=(a+b+D)/T$ equals 3 for the dense product and $112/64=7/4$ for the cycle. Both lie in the $x>1$ range that selects $t=16$ and leaf side 4.

The grid lost all eight rounds in each of the [four A6000 comparisons](../bridge/grid/summary.csv). Eight signed levels minimized the signed operation count for both products. Against that control, the grid saved 23.41% of operations at dense order 2,048 and 25.97% on the cycle at order 32,768. It took 61.70% and 44.96% more GPU time, respectively. Direct evaluation was faster still. At order 32,768 the paired comparison gave median times of 1,515.36 ms for the grid and 52.08 ms for direct paths.

On the [M5](../bridge/grid/m5/summary.csv) at dense order 2,048, the same grid took 162.94 ms against 6.15 ms for direct MPS.

A sixth [comparison](../bridge/grid/selected-10240.csv) tests §16 at dense order 10,240. That selector chooses one grid of digit length 32, weight 5 and leaf side 5. The report checks 505,508,808,975 operations against 705,558,976,900 for the minimizing signed depth of ten. The grid won all eight of those rounds, saving 24.79% of GPU time and 24.81% of wall time. The separate shallow HS2 control ran much faster.

### Controls

D2 and the separate signed trials are controls for this question. A win by another circuit cannot substantiate a GPU advantage for the selected weighted grid.

The [M5](../bridge/metal/summary.csv), [wide M5](../bridge/metal/summary-wide.csv) and [A6000](../bridge/cuda/matched/summary.csv) trials compare one signed level with direct multiplication. A dense product has $q=1$. The sparse cycle has $q=16$. **Shared** transforms each input block once and recovers each output block once. **Independent** repeats the maps for each path. The report uses GPU time for all matched runs. The linked CSVs include wall times and errors.

A dense product at order 4,096 and a cycle with 64 paths of width 1,024 require the same number of direct scalar multiplications. Against direct evaluation, one shared level saved 4.43% of GPU time on the M5 dense product and cost 15.71% extra on the cycle. The A6000 took 11.51% and 22.12% longer, respectively. At cycle width 2,048 the shared level saved 7.37% on M5 and cost 4.23% extra on A6000. Against independent transforms at that width, sharing saved 2.27% and 8.39%, respectively.

## Why block sparsity and scalar sparsity give different answers

With $q$ groups and two consecutive blocks per row in both inputs, only $4q$ of the $q^3$ classical block products survive. At $q=16$ this already removes 98.4375% of the products. Both timed programs receive this benefit. The [rank argument](../sparse/theory.md#a-sharper-obstruction-for-the-two-measured-scalar-supports) proves that a formula using scalar combinations of intact blocks cannot reduce the 64 remaining block products. The signed formulas split each block. One level saves 12.5% of the multiplications and two save 23.4375%, before charging linear maps.

At order 32,768, one level originally lost 4.62% against direct paths. The depth trial lost 4.21%. The [cyclic schedule](../sparse/compact/README.md) saved 10.61% against the original direct method and 4.74% against direct with both layout changes timed. Giving direct its preferred layout for free resulted in an 8.88% loss. Each figure comes from a separate set of paired measurements.

For the two irregular scalar masks the rank is exactly 294,912. Direct evaluation already uses the minimum number of products. Reusing the fixed support over changing values can still help. Including plan construction, [32 calls](../sparse/diagnostics.md#reusing-irregular-scalar-csr-supports) saved 23.40% and 24.69% of wall time against fresh CuPy calls. These tests do not establish an advantage over other reusable sparse plans.

## D2 with incomplete strips

The D2 column is an **arithmetic calculation**. No sparse D2 GPU timing was recorded. Let $L$ be the stored block side, $n=qL$, and $F=20\lfloor L/20\rfloor$. Evaluate the leading $F$ by $F$ product in each supported path with D2, sharing maps according to the [block formula](../sparse/depths.md). For the remaining inner coordinates, update existing entries of that leading square. Form output entries outside the square by full direct products. No padding or exact divisibility by 20 is required for $L\ge20$.

For $4q$ paths and $3q$ output blocks the direct count is $C_0(L)=q(8L-3)L^2$. The extra cost beyond the D2 squares is

$$
8qF^2(L-F)+q(8L-3)(L^2-F^2)=C_0(L)-C_0(F).
$$

The first term pays for a product and an addition for each remaining inner coordinate. The second accounts for the first term of each new output sum requiring no addition. The saving is therefore the full saving on the leading square,

$$
C_0(L)-C_{\rm mixed}(L)=q(1604F-69398)(F/20)^2.
$$

At $L=2048$, the count falls from 1,099,310,301,184 to 566,165,727,616 operations for $q=16$. The saving is **48.50% against direct sparse paths** and **23.47% against three signed levels**. The latter have the same arithmetic count as HS2 at these widths. This D2 schedule needs 255,360 dense products of side 102 plus strips, compared with 448 products of side 1,024 for one signed level. Equal costs per operation cannot be assumed. The table does not charge memory traffic or predict device time.

## Change the arithmetic control

In the arithmetic table on the overview tab, select the signed depth with the fewest operations, direct sparse paths, D2 with strips, three signed levels, or the same weighted grid executed independently on every path. The last choice isolates the saving from shared transforms. The [counts](../sparse/weighted-cycle.csv) also include a theoretical extension to width 8,192 beyond the measured grid. The [proof](../sparse/depths.md#when-both-methods-share-the-maps) permits a signed prefix. The table uses uncut grids without a prefix and shows both losses at widths 1,792 and 2,816 against the cheapest compatible signed depth.

## Verification

From this directory with Python 3.11 or later, run the first command to check the three generated files against source records and recompute the arithmetic for each matched pair. The second reconstructs both CSR masks and requires NumPy. Neither command needs a GPU.

~~~sh
python3 -B -S report.py
python3 -B ../sparse/rank_certificate.py
~~~

To regenerate the two CSVs and self-contained HTML after a record or template change, use `python3 -B -S report.py --write`. See the [reproduction guide](../../../REPRODUCING.md) for the original hardware experiments.
