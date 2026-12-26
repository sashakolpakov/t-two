# Charging measured traffic on the RTX A6000

[Paper, §§20.17–20.20](../../../../../manuscript/harmonic.pdf#page=75) · [Interactive comparison](../../../orders/all-orders.html) · [Measurements](observations.csv) · [Calibration](scores.csv) · [Predictions](predictions.csv) · [M5 counter probe](../m5/traffic/README.md)

The [§20.20 paper benchmark](../leaf10/confirmation.md) uses the tiled kernel on three fresh inputs and permutations of the order-32,768 cycle. It saved **32.88% against fused depth eight** in 12 wins. Direct paths won their 12 rounds, taking 49.58 ms against 357.08 ms for the grid. These 24 rounds form the sparse part of the [72-round benchmark](../leaf10/confirm-rounds.csv).

The stage and counter measurements below use the earlier two-seed workloads. The calibration was fixed before testing [shared projection](#shared-projection-on-the-cycle) and [cache tiling](#cache-tiling-on-the-same-cycle). No fresh-input timing or package replay enters the fit.

## Is the cycle limited by arithmetic or data movement?

At width 2,048 the grid saves 25.97% of arithmetic on the 16-group cycle. With register joins on the grid and the last split fused on the signed tree, the grid's measured DRAM volume is **1.891 times** as large and the time is **1.903 times** as long. The extra reads account for 296.90 of the 298.04 additional GiB. Measured rates are 674 and 678 GB/s respectively. The signed code achieves the lower time with a much smaller volume at a similar rate.

| Cycle program | Logical GiB | DRAM reads GiB | DRAM writes GiB | DRAM total GiB | L2 GiB | GPU ms |
|---|---:|---:|---:|---:|---:|---:|
| Staged grid | 1,745.62 | 652.61 | 300.15 | 952.75 | 995.77 | 1,512.53 |
| Staged signed | 1,863.15 | 390.04 | 280.64 | 670.68 | 561.85 | 1,043.45 |
| Fused grid | 648.02 | 465.55 | 167.12 | 632.67 | 621.53 | 1,007.94 |
| Fused signed | 325.64 | 168.65 | 165.98 | 334.62 | 286.14 | 529.60 |
| Direct paths | — | 11.88 | 1.22 | 13.09 | 33.25 | 52.49 |

The staged programs show why counting source references can give the wrong answer. The grid has fewer such references, yet sends more bytes through DRAM. Fusing its joins reduces DRAM traffic by about one third. The fused grid wins against staged signed and loses against fused signed. The [stage timings](../sweep.md#separate-cuda-events) locate most of the grid's time in the joins, products, path sums and first projection.

For a score C + λD with arithmetic C and measured DRAM bytes D, the two fused programs tie at λ = (445,687,890,944 − 329,936,104,704) / (D_grid − D_signed) = **0.3617 operations per byte**. The analogous [logical threshold](../access.csv) is 0.3344. These are pair-specific indifference prices. An empirical time fit estimates coefficients from many programs.

## Estimation and prediction

Use milliseconds, billions of operations and decimal GB in the regression. The numerical coefficients therefore have units of picoseconds per operation or per byte. Displayed memory tables use GiB. Each row uses one complete resident call. The primary model is T = aC + bD, with nonnegative coefficients and zero intercept. When a is positive the implied λ is b/a. The [fitter](calibrate.py) minimizes the sum of squared fractional residuals (prediction / observation − 1)². Each implementation at an order contributes one observation, so the largest products do not dominate by their absolute duration.

The 31 configurations comprise ten block trials and three dense schedules at each of seven orders. Two direct controls use library implementations outside this model. Two repeated signed controls at 2,048 run the same algorithms as in the one-block test. Those four rows remain visible with blank fitted times. This leaves **27 calibration rows**. A fold withholds an entire order, including all its supports and schedules. All 2,048 trials leave together. The 32,768 fold withholds the only sparse cycle. The [fold coefficients](folds.csv) predict each held time without refitting to it.

The seven models use combinations of C, logical FP32 bytes V, measured DRAM bytes D and measured L2 bytes L. Coefficients on D and L in a joint fit are separate regression terms. Summing the two byte counters would double-count activity across different levels of memory. The C and V models can be computed before execution. A prediction using D or L requires counters for the omitted workload. This is a test of timing prediction given traffic, with no claim to predict traffic from the selector.

### Predict before profiling

We also estimate the missing DRAM count from source references. For each held order use only the remaining rows to fit D ≈ kV by minimizing squared relative byte errors. This gives

    k = sum(V / D) / sum((V / D)²).

Compare one common k with one k per implementation family. The families distinguish staged grids, register joins, bands, staged signed and fused signed. In each fold we separately estimate a and b on the same training rows using measured D, then predict aC + bkV without using the target's D or time. The predicted traffic, training sample counts and estimated times appear in [projected.csv](projected.csv), with [pairwise tests](projected_pairs.csv) and [summary errors](deployment.csv). A family conversion for either W16 grid has only one remaining calibration row when the cycle or the single block is omitted. This is a particularly limited test of transfer.

### What the A6000 measurements support

| Time model | Relative RMS error on held orders | Correct winners |
|---|---:|---:|
| Arithmetic C | 40.14% | 9/20 |
| Arithmetic + logical V | 26.08% | 14/20 |
| Arithmetic + DRAM D | 7.40% | 18/20 |
| Arithmetic + L2 L | 12.14% | 13/20 |
| Arithmetic + both counters | 7.16% | 18/20 |
| Estimate D from V with one conversion factor, then predict time | 42.65% | 15/20 |
| Estimate D from V by schedule family, then predict time | 11.90% | 18/20 |

**Measured DRAM.** The primary fit gives **a = 0 and b = 1.5062 ps per byte**, equivalent to 663.91 GB/s. The arithmetic coefficient reaches the nonnegative boundary in all eight folds. Consequently b/a has no finite estimate for this model. This result describes the workloads sampled here. It cannot establish a zero arithmetic cost on the hardware. On replacing the paired medians with the fresh times, b is 1.5069 and held-order RMS error is 7.67%. No fresh median on a calibration row differs from its original median by more than 1.67%.

With the sparse order withheld, the DRAM model predicts 1,027.63 and 543.52 ms for the two fused schedules, an **89.07% slowdown** against 90.33% observed. It gets the two larger dense wins against fused signed right, predicting savings of 18.12% at 16,384 and 13.91% at 20,480 versus 20.20% and 7.99% measured. Its two sign errors are the banded grid against staged signed at 2,048 and 8,192. The grid uses fewer operations and DRAM bytes in both comparisons but takes longer. Increasing either positive price cannot fix these rankings. Adding an L2 coefficient lowers aggregate error slightly, without increasing the number of correct winners.

**Before execution.** Fitting arithmetic and logical volume directly gives 1.1292 ps per operation and 0.4377 ps per logical byte, or λ = **0.3876 operations per logical byte**. Its held-order error is 26.08%. The alternative two-step estimate uses the following conversion factors. They include other physical traffic absent from the source convention and can exceed one.

| Implementation | Calibration rows | Measured DRAM bytes per logical byte, fitted |
|---|---:|---:|
| Staged signed | 8 | 0.4015 |
| Fused signed | 8 | 1.0698 |
| Staged W16 | 2 | 0.5717 |
| Fused W16 | 2 | 0.8526 |
| First-digit bands | 7 | 0.8672 |

Estimating DRAM separately for these families reduces held-order traffic error from 40.51% to 11.23% and time error from 42.65% to 11.90% compared with one common conversion. The largest held time error is 24.78%. The two wrong winners are fused W16 against staged signed on a single block and bands against staged signed at 8,192. Without cycle counters the predicted fused cycle slowdown is **43.21%**, underestimating its magnitude. Transfer from one block to the sparse support needs further measurements at different widths and patterns.

[The estimator](estimate.py) reads the all-data [conversion factors](conversion.csv) and primary [time coefficients](scores.csv). Supply useful operations and logical bytes per complete product under the counting conventions below. These examples use the two cycle schedules that entered the fit. The outputs are in-sample estimates. Use the withheld predictions to assess accuracy.

~~~sh
python3 -B -S estimate.py weighted_fused 329936104704 695804521472
python3 -B -S estimate.py signed_fused 445687890944 349658431488
~~~

The [20 winner tests](predictions.csv) compare each withheld grid prediction with the corresponding signed prediction. The target sign comes from the original eight paired savings, including the separate trials against each signed implementation. Multiple comparisons reuse controls or a grid and are correlated. The [fresh-clock sensitivity](fresh_scores.csv) replaces the eight-round time targets with the two nearby unprofiled times, keeping the original winner tests.

## Shared projection on the cycle

On the same RTX A6000, the grid with shared projection **wins all eight rounds against fused depth-eight Strassen**, saving **8.76%**. Direct paths still win all eight rounds against the grid. Each row retimes the candidate against its own control. The savings use within-round ratios.

| Control | Control ms | Grid ms | GPU time saved | Grid wins |
|---|---:|---:|---:|---:|
| Fused shared Strassen, depth 8 | 529.63 | 483.34 | 8.76% | 8/8 |
| W16 with register joins | 1,007.96 | 483.19 | 52.07% | 8/8 |
| Direct paths | 52.93 | 483.28 | −814.47% | 0/8 |

[Paired times and ranges](cycle-pairs.csv) · [Event log and full-output checks](cycle-events.json) · [Separate profile](cycle-counters.json) · [Model predictions](cycle-transfer.csv)

### The same circuit

The [selector](../selected.py) still gives t = 16, m = 3 and leaf side 4 with no prefix. The cycle has 16 groups, 32 input blocks per side, 64 paths and 48 reachable outputs. Each block has side 2,048, giving order 32,768. The grid costs 329,936,104,704 scalar operations, **25.97% fewer** than 445,687,890,944 for shared Strassen at its arithmetic minimum. The kernel uses the exact signed weights, every live point and the same [cyclic path order](../sparse_join.py).

* In the [new kernel](projection.py) the first four digits fix an 18 × 18 square of possible last digits. Both first output sums stay inside it. One CUDA block handles each of 101,885 nonempty squares. Each of 36 half-warps processes nine positions, skipping pruned sites. All 576 threads reach both barriers. Three padded shared planes occupy 65,664 bytes. The kernel writes the first projected tiles directly, retaining the original order of each signed sum. Neighborhoods of 3 × 2 × 2 × 2 prefixes run together to encourage reuse. Address tuples are reloaded each step. The compiled kernel reported 88 registers per thread and zero local bytes.
* [Input maps](wires.py) follow the signed source through rows that only copy or negate a tile. All sums, nonunit scales and projected input arrays remain. The terminal gather processes four FP32 entries per lane. The eight remaining recovery launches are unchanged.
* Eliminating a global store for each of R = 31,969,861 point values and a read for each of E = 60,519,016 incidences saves 4 × 16 × 48 × (R + E) = 284,125,830,144 logical bytes. Removing 2,955,488 and 2,756,584 signed copies per left and right block saves 23,396,646,912 more. The new logical volume is **388,282,044,416 bytes** (361.62 GiB), down 44.20%. This still exceeds the signed tree's 325.64 GiB. The logical break-even price rises from 0.3344 to 2.9969 operations per byte.

The [paired runner](project_cycle.py) retains the earlier grid's buffers so the two schedules can alternate. The new tables add 671,802,644 bytes to the shared allocation. The volume saving describes traffic. The plan took 36.17 s to build and binding the candidate took another 3.63–6.17 s per seed on this host, in addition to the original grid setup. These are warmed resident measurements. A one-off multiplication would also pay setup.

We tuned the kernel on seed 20261222. Each comparison uses four reversed-order rounds on that seed and four on 20261223, after validation and another warm-up per method. All numerical maps, merges, projections and output layout are timed. Both seeds match the earlier grid bit for bit on all 201,326,592 output entries. The maximum relative Frobenius error against FP64 was below 4.11 × 10⁻⁶. Signed-control savings ranged from 8.30% to 9.31% across the eight pairs. The 8.88% median wall-clock saving includes submission and synchronization. Two inputs at one block width give no general crossover threshold.

### Testing the frozen model

We withheld all observations at 32,768 and used the same 23 original training rows and the same fitting rule as the 32,768 fold. No new measurement enters the fit. The [checker](check_cycle.py) rebuilds these coefficients and applies them to fresh timings and counters from card 1. It uses the grid time paired with the signed tree for prediction errors. Each counter is the median of four separate passes, two per seed. The primary model gives zero arithmetic weight and **1.51273679 ps per DRAM byte**.

| Program | Logical GiB | DRAM read GiB | DRAM write GiB | DRAM total GiB | L2 GiB | Predicted ms | Measured ms | Prediction error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier register joins | 648.02 | 465.39 | 167.07 | 632.46 | 621.53 | 1,027.29 | 1,007.96 | +1.92% |
| Shared projection | 361.62 | 258.21 | 40.88 | 299.10 | 364.33 | 485.82 | 483.34 | +0.51% |
| Fused signed | 325.64 | 168.65 | 165.96 | 334.61 | 286.14 | 543.50 | 529.63 | +2.62% |

Between the two grids, DRAM reads fall by 44.52% and writes by 75.53%. Total DRAM falls **52.71%**, close to the paired 52.07% drop in time. Comparing the new grid with the signed tree, its reads are still 89.57 GiB higher. Its writes are 125.08 GiB lower. Both arithmetic and measured DRAM now favor the grid, so every nonnegative price on DRAM gives the same ranking. The model predicts **10.61%** saved versus **8.76%** measured. L2 traffic is still 27.32% higher on the grid. The fit using both counters predicts only 2.68% saved.

Before profiling, the fit using arithmetic and logical references predicts 555.38 and 674.53 ms, or 17.66% saved. It identifies the winner but overestimates both times. We do not assign the new schedule the earlier register-join family's conversion factor. The original 31 observations, 27 calibration rows and 20 pairwise tests above are unchanged.

### Reproduce the shared projection

From this directory run the first command with Python 3.11 or later. The two CPU checks require NumPy. They reconstruct the full input tables, both test projections and the input maps with signed copies removed.

~~~sh
python3 -B -S check_cycle.py
python3 -B test_w16_projection.py
python3 -B test_wires.py
~~~

On a CUDA host with the environment below, run the two live commands in order using fresh output directories. Only the second needs CUPTI and hardware counter access. Both runs must select the same GPU. The first produces the ordinary event times and FP64 checks. Use the same versions and input streams for exact reproduction.

~~~sh
python3 -B ../../selected-grids.pyz --run projection --card 1 --output new-events
python3 -B ../../selected-grids.pyz --run projection-traffic --card 1 --events new-events/cycle-events.json --output new-counters
python3 -B -S ../../selected-grids.pyz --check projection --events new-events/cycle-events.json --counters new-counters/cycle-counters.json --output checked-projection
~~~

Use card 0 for a single GPU. The final command is an independent offline replay of the fresh files. The event runner writes the input digests, build times, workspace, raw clocks, FP64 errors and replay hashes. The separate counter runner checks those outputs against the original grid and controls. Its adjacent event readings never enter the paired table. A different input generator or device can fail the full-output replay check.

## Cache tiling on the same cycle

The [earlier two-seed run](tiled-events.json) compares the weighted circuit with three controls at order 32,768 on card 1. One seed was used for tuning. The grid uses **329,936,104,704 operations**, **25.97% fewer** than fused shared Strassen at depth eight. It uses all 64 admissible paths and returns all 48 ordinary output blocks. All 201,326,592 entries matched the previous grid bitwise on both seeds. Maximum relative Frobenius error against FP64 was below 4.11 × 10⁻⁶.

| Control | Control ms | Tiled ms | Paired GPU time saved | Tiled wins |
|---|---:|---:|---:|---:|
| Fused shared Strassen, depth 8 | 529.73 | 356.62 | 32.69% | 8/8 |
| Previous shared projection | 482.77 | 357.43 | **26.00%** | 8/8 |
| Direct paths | 50.99 | 357.95 | −604.74% | 0/8 |

Savings against Strassen ranged from 32.55% to 32.85%. The median wall-time saving was 32.79%. This is one cycle with block side 2,048. Direct evaluation still wins by a wide margin. Each pair uses its own rounds. Each saving is the median of the eight within-round percentages.

[Raw timing and error checks](tiled-events.json) · [GPU and wall comparisons](tiled-pairs.csv) · [Stage times](tiled-stages.csv) · [Hardware counters](tiled-counters.json) · [Model test](tiled-transfer.csv)

### Three changes in data reuse

1. [Inputs](input_tiling.py) keep eight consecutive rows together. Sort these runs by orientation and the surviving input digit, then by tiles of side six in the other four dimensions. Each warp writes to the original addresses. Only independent rows exchange places.
2. [Products and first projection](locality.py) group prefixes into neighborhoods of side three in each of four dimensions. Each of the four input addresses omits a prefix digit. At any suffix each address therefore takes at most 27 distinct values across 81 neighboring prefixes. Launch each such neighborhood separately to bring the consumers closer in time. A device block corresponding to an empty prefix returns before the first barrier. Every other block stages its 324 address tuples in 5,184 additional shared bytes, 70,848 bytes total. It executes the same cyclic products, path additions and first signed projections. This changes opportunities for reuse. Actual cache hits depend on the device.
3. [Recovery](output_tiling.py) groups rows of the next map by a shared pair of prefix digits. For each incident address form the two unordered pairs from the first two and next two digits. Intersect the choices across each row and sort by a surviving pair, then length, suffix and first address. The intersection was nonempty in every row. Pack the signed indices for adjacent rows in panels, using 16 lanes per output tile. In the four final digit passes, store each of 51,128 shared values once and compute each of 833,536 private values at its only use. Write the last tile directly in final layout. No reassociation or extra product is needed.

The only change in logical FP32 accesses is the removal of a write and read for each private value and each final layout copy. This saves 2 × (833,536 + 512²) × 48 × 16 × 4 = **6,731,857,920 bytes**. The total falls just 1.73%, from 361.62 to 355.35 GiB. The prior grid and the new one share all numerical buffers during the comparison. The new tables occupy an additional 192,109,672 bytes.

### What the separate measurements explain

| Grid implementation | Input maps ms | Products and first projection ms | Recovery ms | Full call ms |
|---|---:|---:|---:|---:|
| Previous projection | 68.89 | 299.32 | 115.73 | 483.95 |
| Cache tiling | 58.11 | 233.48 | 64.93 | 356.51 |

Stage times come from four diagnostic calls per implementation, two per seed, after the paired tests. The median of a sum can differ from the sum of medians. The main timings include both input transformations, all product and projection launches and full output recovery. The pilot used the first seed. As above, the trials use two warm-ups and four timed rounds per seed with reversed order in each successive pair. The plans, allocations, compilation, host transfers and validation are outside the timers. Host plan generation took 40.43 s. Binding the new tables and kernels to the existing grid took an additional 4.35–5.62 s per seed.

| Program | Logical GiB | DRAM read GiB | DRAM write GiB | DRAM total GiB | L2 GiB | DRAM model ms | Both counters ms | Measured ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous projection | 361.62 | 257.06 | 40.88 | 297.94 | 364.33 | 483.94 | 512.34 | 482.77 |
| Cache tiling | 355.35 | 148.50 | 37.97 | 186.47 | 349.07 | 302.88 | 367.38 | 356.62 |
| Fused signed | 325.64 | 168.65 | 165.96 | 334.62 | 286.15 | 543.52 | 527.93 | 529.73 |

All three programs were reprofiled on the same GPU, separate from the balanced timings. Total DRAM traffic fell **37.41%** from the preceding projection and was **44.27%** below the signed tree. The grid now both reads and writes less through DRAM than the tree. L2 traffic is still 21.99% higher. The tiled grid achieved 561.45 GB/s of DRAM traffic against 678.26 GB/s for the tree. Applying one rate to both overstates the saving.

The fixed 32,768 fold uses the 23 eligible observations at other orders. None of the new observations enters the training set. Using only arithmetic and logical references predicts 552.46 ms for the tiled grid, 555.38 ms for the previous projection and 674.53 ms for the signed tree. That fit predicts just **0.52%** saved between the grid implementations. The DRAM-only prediction for the tiled grid was 15.07% low. The two-counter model was 3.02% high and predicted 30.41% savings against the signed tree, close to the 32.69% observed. This single comparison cannot establish which fit transfers best to further schedules.

### Run the cache tiling checks

For the paper's three-seed timings, use [the confirmation suite](../../../repro/README.md#confirm-both-baselines-on-fresh-inputs) with `--orders 32768`. The commands below reproduce the earlier two-seed stage and traffic study.

From this directory, run the first command with the Python standard library. The second uses NumPy to rebuild the four tables and verify their digests, including every active prefix, 857,206 recovery rows, 11,453,836 signed terms and 262,144 final tile positions.

~~~sh
python3 -B -S tiled_check.py
python3 -B test_locality.py
~~~

Use the same card for independent timing and profiling, substituting card 0 on a single-GPU host. The counter run requires permission to collect CUDA hardware counters as described below. The timing run requires only the CUDA runtime, CuPy and NumPy in the matching environment. Both need enough memory for the resident arrays and a GPU allowing at least 70,848 bytes of dynamic shared memory per block.

~~~sh
python3 -B ../../selected-grids.pyz --run tiled --card 1 --output tiled-time
python3 -B ../../selected-grids.pyz --run tiled-traffic --card 1 --events tiled-time/tiled-events.json --output tiled-profile
python3 -B -S ../../selected-grids.pyz --check tiled --events tiled-time/tiled-events.json --counters tiled-profile/tiled-counters.json --output checked-tiled
~~~

The final command compares all three profiled output hashes with the
timing run and writes the paired, stage and transfer CSVs to
`checked-tiled/`. Omit `--counters` for the timing and stage tables
alone. From the checkout, `tiled_check.py` and `check_cycle.py` accept
the same file arguments as the two offline checks.

## Measurement protocol

* The [counter reader](ranges.cpp) uses the CUDA 12.9 CUPTI range profiler. Each single-pass user range encloses an entire unchanged product, including transforms and ordinary output recovery. We require one reported range, all passes complete, and zero dropped ranges. There is no per-kernel extrapolation.
* The three metrics are `dram__bytes_read.sum`, `dram__bytes_write.sum` and `lts__t_bytes.sum`. We report the sum of the separate read and write medians. Minima and maxima in the table use individual per-pass totals. The L2 column is the median of its counter.
* [The runner](capture.py) preserves the selector, device FP32 arithmetic, disabled TF32, input streams, graph, ordering of map coefficients, leaf sides and kernel generators. It checks both full input hashes and the entire output byte stream against the previous FP64-validated runs. At each seed the candidate runs once to warm up, once with only events, and in a separate counter replay. Method order reverses at the second seed. There are two counter replays per seed in the block study and one in the dense order sweep. The original, balanced eight timings supply the primary time on each row. A range's instrumented duration never enters the regression.
* [Block trials](block.jsonl) ran on card 1, [dense 2,048](small.jsonl) on card 0, [8,192, 10,240 and 20,480](large0.jsonl) on card 0 and [12,288, 14,336 and 16,384](large1.jsonl) on card 1. Both are RTX A6000s. The earlier ordinary timings used card 0 for the single staged test and 12,288. The two clocks thus need not be on the same physical card. All fresh times and their counter replays use the same card. Each run uses one card. The other can be active.
* The [transfer check](stream.csv) on each card doubled 32, 256 and 512 MiB of input into a disjoint output three times per size. Across the six medians the L2 counters returned 1.0002–1.0034 times the nominal read plus write volume and DRAM returned 1.108–1.111 times. No normalization of counter values was applied. They describe bytes reported by these GPU metrics, with no attribution to an individual data array.
* The [block reference count](block_counts.py) and [band count](dense_counts.py) charge four bytes for each occurrence of a read or write of FP32 data in the kernel source, including repeated expressions. They omit indices, coefficients, shared memory and registers. The band schedule additionally reloads and stores each continued partial tile, 3,022,598 continuations at digit length 16 and 81,885,702 at digit length 32. Both [map snapshots](dense_counts_snapshot.py) are bound to the hash of the original arrays.
* The [Metal probe](../m5/traffic/README.md) found only timestamps on this Apple M5. The available byte field failed an independent compute test. No CUDA coefficient is transferred to M5.

## Repeat the checks

From this directory, the first three commands need only Python 3.11 or later. The fourth checks the fit against SciPy's nonnegative least-squares solver if installed. The final command checks the Metal inventory and measurements offline.

~~~sh
python3 -B -S calibrate.py
python3 -B -S dense_counts_test.py
python3 -B -S test_fit.py
python3 -B test_fit.py
python3 -B -S ../m5/traffic/probe.py
~~~

To profile on a CUDA host, use the [portable package](../../selected-grids.pyz) with the same CUDA and input environment as the archived A6000 trials. It requires NumPy 2.4.4, CuPy 14.3, CUDA runtime and CUPTI 12.9, g++ with C++17 support and permission for GPU performance counters. Use a counter-enabled session. The package leaves driver permissions unchanged. Set `CUDA_PATH` to the toolkit root containing `include/cuda.h` and `CUPTI_ROOT` to the CUPTI root containing `include/cupti_range_profiler.h` and `lib/libcupti.so.12`. The original host used the CUDA runtime and CUPTI Python wheels for these two roots. The headers and libraries are external dependencies. The recorded runs used an administrator-authorized profiling process because the ordinary SSH account could time kernels but could not read counters.

~~~sh
python3 -B ../../selected-grids.pyz --run traffic --orders 32768 --output cycle-counters
python3 -B ../../selected-grids.pyz --run traffic --card 0 --output full-counters
python3 -B ../../selected-grids.pyz --run m5-probe --output local-probe
~~~

The first two commands are alternatives on the CUDA host. The third runs on macOS with developer tools. Use a fresh output directory each time. The full run requires a 48 GiB card and temporary space for the map tables. With a subset the package verifies and exports observations only. With all orders it also fits fresh counters against the original paired medians and checks sensitivity to the new times. On a different GPU or input build, the exact replay check can reject a different output digest.

To rebuild a snapshot in the source checkout, run `python3 -B ../plan_bank.py 32 bank32` followed by `python3 -B dense_counts_snapshot.py --snapshot bank32 --output new32.json` and compare with [the archived metadata](dense_counts_32.json). Use `--build-16` in place of `--snapshot bank32` for [digit length 16](dense_counts_16.json).
