# From continuous potentials to matrix multiplication

[Full CUDA operation counts](repro/counts.csv) · [Package timing checks](repro/runs/README.md) · [Run locally or via SSH](repro/README.md) · [Download the single file](t-two-repro.pyz) · [Paper](../../manuscript/harmonic.pdf) · [TeX](../../manuscript/harmonic.tex) · [CUDA timings by round](cuda-crossover.html) · [Offline weight explorer](explore.html) · [Accuracy trials](results/)

[Measurements by order](orders/all-orders.html) · [Timing CSV](orders/timings.csv) · [Block-sparse costs](orders/cycle-costs.csv) · [Count derivation and coverage](orders/README.md)

## Confirmation against both controls

The [72 paired rounds for §§20.20–20.21](bridge/grid/leaf10/confirmation.md) measure complete resident FP32 products on the RTX A6000. **The weighted grids won all 36 rounds against fused Strassen at the depth minimizing arithmetic. Direct multiplication won all 36 of its rounds.** These timings apply to a prepared plan.

| Order and support | Control | Control ms | Grid ms | GPU time saved by grid | Grid wins |
|---|---|---:|---:|---:|---:|
| 16,384 dense | Fused depth 11 | 4,716.26 | 1,844.58 | **60.88%** | 12/12 |
| 16,384 dense | cuBLAS | 360.12 | 1,843.19 | −412.19% | 0/12 |
| 20,480 dense | Fused depth 11 | 7,659.33 | 3,272.81 | **57.27%** | 12/12 |
| 20,480 dense | cuBLAS | 759.46 | 3,268.38 | −330.28% | 0/12 |
| 32,768 cycle | Fused shared depth 8 | 529.72 | 355.58 | **32.88%** | 12/12 |
| 32,768 cycle | Direct paths | 49.58 | 357.08 | −618.97% | 0/12 |

Each row has its own grid timings, four rounds per seed on 64001, 64002 and 64003. The schedules were fixed before these inputs were drawn. Times are separate medians. Savings use within-round ratios. The [records by seed](bridge/grid/leaf10/confirm-seeds.csv) and [by round](bridge/grid/leaf10/confirm-rounds.csv) keep these six comparisons separate from tuning, profiling and package validation.

A [later SSH check](repro/runs/README.md#sparse-confirmation-over-ssh) repeated the sparse case in 24 additional rounds on the same three inputs. It saved 32.90% against the tree and took 7.17 times as long as direct paths. The table above uses only the initial 72 rounds.

## The two largest dense products

[Grouping prefixes](bridge/grid/leaf10/README.md) keeps products and their first projection on chip. The grid uses 29.33% and 28.36% fewer operations than depth eleven at 16,384 and 20,480. In the separate direct comparisons it took 5.12 and 4.30 times as long as cuBLAS. The [earlier two-seed timings](bridge/grid/leaf10/prefix.csv) and [instrumented stages](bridge/grid/leaf10/prefix-stages.csv) document how fusion and grouping changed execution.

## The weighted grid on the 16-group cycle

At order 32,768 all three programs skip absent paths on a 16-group cycle of 2,048-wide blocks. Each seed changes the row, inner and column permutations. The grid uses 25.97% fewer operations than shared depth eight. Its paired time ratio against direct paths was 7.19. In the [earlier two-seed study](bridge/grid/traffic/README.md#cache-tiling-on-the-same-cycle), tiling reduced measured DRAM traffic from 297.94 to 186.47 GiB relative to the previous projection. The hardware counters belong to that study.

To regenerate the [paper table](bridge/grid/leaf10/confirm.csv) offline, use the first command and read `tables/selected/confirm.csv`. The second runs the six comparisons on CUDA with NumPy and CuPy. See the [local and SSH instructions](repro/README.md#confirm-both-baselines-on-fresh-inputs) for memory requirements and single-order runs.

~~~sh
python3 -B -S t-two-repro.pyz verify --output tables
python3 -B t-two-repro.pyz cuda --suite confirm --output fresh
~~~

## Faster execution at fixed orders

[Dense and sparse CuPy plans](locality/README.md) · [Implementation](locality/execute.py) · [Library kernel study](leaf_tune/README.md) · [Sparse controls](sparse/compact/README.md)

The new D2 program cut GPU time by 14.60% against original D2 at 10,240 and tied HS2 when both used the same library kernel. For 2,048-wide blocks, a separate [one-level signed program](sparse/compact/README.md) won 16/16 rounds against the fastest tested direct program using the original layout. Its GPU saving was 4.74%. Direct won when supplied its preferred layout for free.

## Finer dense CUDA measurements

The [intermediate sizes](crossover/README.md) use the same two dense
schedules as the original comparison. The [scheduling tests](grouped/README.md)
instead keep order 10,240 and change D2's execution. The
[logical traffic check](cuda_map_traffic.py) counts reads for both kinds
of accumulating stores.

## Sparse products with compressed inputs and outputs

The [sparse research note](sparse/README.md) compares a shared seven-product circuit with direct sparse paths. At order 98,304 on an A6000 with 8.33% input density, it saved 5.78% in 16/16 wins. Smaller blocks lost time in that original six-configuration trial. The [support analysis](sparse/theory.md) gives a separate arithmetic bound for sparse D2 versus HS2 and proves that both irregular scalar CSR masks require all 294,912 products in the exact bilinear model.

The [follow-up tests](sparse/diagnostics.md) separate map time, arithmetic depth and repeated pattern use. With 2,560-wide blocks, two fused levels changed a 0.76% loss into a 0.94% saving against the direct sparse control. At width 4,096 the two-level method saved 12.05% in 16/16 wins and used 21.44 GiB of workspace. The [operation counts](sparse/depths.md) include every level of the shared maps.

The [weighted comparison](sparse/depths.md#when-both-methods-share-the-maps) lets the signed control select any common depth. On the 16-group cycle, eight shared levels at width 2,048 cost 445,687,890,944 operations. Sparse D2 with direct strips costs 27.03% more and has no GPU timing here. The weighted grid costs 25.97% less.

In the earlier two-seed cycle trials the [original A6000 schedule](bridge/grid/summary.csv) took 44.96% longer than eight shared signed levels. [Fusing input joins](bridge/grid/sweep.md) gave a 3.34% saving against that control but took 90.33% longer than the fused signed version. [Projecting on chip](bridge/grid/traffic/README.md#shared-projection-on-the-cycle) and removing signed copies saved 8.76% against the fused tree. [Cache tiling](bridge/grid/traffic/tiled-pairs.csv) saved a further 26.00% in a direct comparison with the previous projection. A [separate dense sweep](bridge/grid/sweep.csv) compares the original and fused signed controls through order 20,480.

## Which products saved time?

For §18 the [primary HS2 table](repro/runs/latest-hs2.csv) uses the [latest complete sessions](repro/runs/README.md#primary-two-method-results-for-18) for each product and platform. D2 saved **8.62%** on M5 at 10,240. On the A6000 it took **5.93% longer** at 10,240 and saved **9.94%** at 20,480. The nine masked comparisons saved 57.75% to 87.90% against dense HS2. The path controls below measure a different question, the gain once both methods exploit the mask.

### Original two-method study

[Original 424 rounds, offline](paired-products.html) · [26 two-method comparisons](paired-products.csv) · [Masked trials by seed](masked-pairs.csv) · [Metal procedure](structured-metal.md) · [CUDA procedure](../cuda-trials.md)

These 26 original comparisons use resident FP32 inputs. Each row below gives the median percentage of GPU time saved within paired rounds. Positive numbers favor the candidate. Each input gets eight rounds in four pairs with the order reversed. The dense M5 replay used three inputs. The other comparisons used two each. Both clocks include preparing operands and reconstructing the full answer. The inverse computation is a one-time step outside the timings.

| Input and candidate | Control | M5 at 10,240 | A6000 at 10,240 | A6000 at 20,480 |
|---|---|---:|---:|---:|
| General × general, D2 | HS2 | 9.79% | −5.82% | 9.83% |
| General × general, fused D2 | HS2 | — | — | 6.62% |
| Tridiagonal × general, signed | HS2 | 58.24% | 57.80% | 59.58% |
| Tridiagonal × upper triangular, signed | HS2 | 76.11% | 76.06% | 77.19% |
| Tridiagonal × tridiagonal, signed | HS2 | 87.16% | 86.84% | 87.93% |
| Tridiagonal × general, signed | Paths | 5.94% | 3.27% | 5.82% |
| Tridiagonal × upper triangular, signed | Paths | 2.30% | 2.86% | 4.04% |
| Tridiagonal × tridiagonal, signed | Paths | 7.12% | 1.05% | 3.89% |

**Independent repeat.** The [second run of all 12 HS2 comparisons](repeat-hs2/README.md) kept the same programs, input bytes and execution orders. On the A6000, dense D2 at 10,240 took 5.99% longer in the repeat and 5.91% longer after five additional untimed calls per method. The [stage profile](repeat-hs2/stages.csv) shows that preparing the operands and reconstructing the result cost more than D2 saved on the batched multiplications at this size. The original table above remains a separate session.

**General × general.** The [Hexagon v3](https://hexagonmath.org/2612.05811v3) two-method design produced [10.83%](../confirmation-trials/summary.csv) and [9.79% on replay](hexagon-replay/summary.csv), both with 23/24 M5 wins over two-strip Strassen (HS2). A separate [three-method test](live-m5.json) adding MPS gave 0.64% and 9/18 against HS2. The protocols and sessions differ. Both two-way replays preserved the original programs and execution orders. The later one saved 4.15% with 17/24 wins.

At 20,480 on CUDA, [D2](d2-pairs-20480-a6000.json) and [fused D2](fused-pairs-a6000.json) each won 16/16 rounds against HS2. On the same inputs the fused change reduced the maximum relative error from 3.49 × 10⁻⁵ to 2.33 × 10⁻⁵. At [10,240](d2-pairs-10240-a6000.json) D2 lost every round on CUDA. At 3,072, the 25-product tetrahedron and the 23-product dictionary formula each lost on median time against one Strassen level on [M5](dense-pairs-m5.json) and [A6000](dense-pairs-a6000.json).

**Tridiagonal left factor.** These are ten-by-ten **block** patterns with full diagonal blocks. The allowed paths number 280, 154 and 80 for general, upper triangular and tridiagonal right factors. [Replacing disjoint cubes](structured-cubes.md) reduces the respective counts to 255, 144 and 75 products. We schedule five pairs of output rows, with at most 60 leaves per batch. Both methods overwrite all entries, including structural zeros. HS2 works on the entire dense arrays. The path control skips all forbidden products, so only this second pair isolates the gain from the substitutions. Timing variation matters. For example the M5 upper case beat the path control in 10 of 16 GPU rounds.

**Arithmetic of the timed CUDA schedules.** Run `python3 -B -S t-two-repro.pyz verify --output tables` to count each frozen schedule and regenerate the archived timing tables. The [full scalar costs](../cuda-trials.md#counting-the-timed-schedules) give D2 a 25.12% saving at 10,240 and 25.33% at 20,480. In the two-method repeat the GPU savings were −5.99% and 9.85% respectively. At 40,960 the arithmetic saving reaches 25.44% and the original sweep measured 19.47% less GPU time than HS2.

**Uniform arithmetic guarantee.** With all three maps charged, the [weighted grid certificate](weighted-bound.json) improves the Hexagon 24.17% guarantee to **24.73%** against its standard Strassen trees for every integer order from 8,192. The [carrier audit](bridge/README.md) traces the weighted measurements to the exact selection rule and separates the original D2 and whole-block controls. For blocks of side at least 8,192 and ten blocks on a side, the [corresponding guarantees](hexagon-bounds.csv) against separate Strassen trees for the admissible paths are **31.42%, 29.59% and 29.41%**, respectively. They exclude programs sharing work between different paths.

## How the experiments fit together

**Three-method CUDA sweep.** The original D2 schedule beat both two-strip Strassen and direct cuBLAS in all 30 measured rounds at 20,480, 30,720 and 40,960. At 40,960 the three medians were 4.014, 4.993 and 6.181 seconds respectively, on one RTX A6000. D2 lost to Strassen at 10,240. [Original protocol](../cuda-trials.md) · [10,240 inputs](../cuda-trials/) · [Larger inputs](../cuda-scaling/)

**Recovering block sizes and the graph.** The [structural inverse](structure.md) gives the exact test for a rectangular matrix factor in a trilinear operation. For independent matrix-entry masks it recovers the active graph even in unknown bases. [Compare the three order-four graphs](structure.png) · [Optimal disjoint cubes and measurement graphs](structured-cubes.md) · [Continuous concentration for arbitrary masks](structured-concentration.md)

**Can the graph emerge on its own?** [The continuous problem](continuum.md) begins with just a tensor and its Euclidean spaces. It gives an exact selection theorem and recovers three triangles for two-by-two multiplication. [The single-resolution limit](resolution-limit.md) explains when two large cancelling clusters can disguise the product count. [Explore the three regimes offline](resolution.html).

**Three-by-three multiplication.** The [inverse problem](order-three-inverse.md) derives a tetrahedral 25-product formula by minimizing a pair-distance potential over all centered isotropic sampling laws. It also determines the two-packet logarithmic limit set for every square order from three. The [unrestricted single-resolution proof](order-three-resolution.md) identifies the optimal coarse packet profile at order three. The [scan decoder](scan-inverse.md) reconstructs individual products when the spatial field is available.

**Related models.** [Where do the channels come from?](channels.md) starts from the operator $A\mapsto AB$. One family of continuous measurements selects discrete eigenvalues at minimum cost, giving three triangles in the two-by-two case. [Which energy should be concentrated?](concentration.md) explains how scalar diffusion can give the correct answer yet miss all the savings, and derives a symmetry-breaking bound for a different energy.

**Four-method block trials.** The [side-by-side sweep](block-comparison.csv) changes block width and compares signed gates with the paths, one Strassen level and a single library call. At outer order three and block side 1,024, the thirteen-gate circuit also won on fresh inputs against fourteen paths, saving 1.99% on [M5](thirteen-m5.json) and 3.46% on [CUDA](thirteen-a6000.json). The [regular triangle](triangle.py) reduces measured error by about 13.6% at the same product count, with extra work in the maps. The [early CPU-only log](structured-metal-local.json) predates the successful GPU trials.

The same grid can have very different numerical behavior depending on the conductances. There are two useful ways to measure the difference. An absolute bound asks how large the coefficients are if we lose the cancellations. A noise calculation asks how much independent error in the products is amplified after the linear forms have been assembled. They favor different weights.

**The six-coordinate grid.** A digit of length $t$ uses $t+2$ points. Set the three exceptional weights to $(-m,-m,m)$ and give the other $t-1$ points signs summing to $m$. The absolute coefficient envelope is $\Theta(t^5/m^3)$. The normalized RMS factor for independent product noise is $\Theta(t/m^2+m^2/t)$. In that model, the asymptotically optimal $m$ in this family is about $0.800766\sqrt t$. At block order 512 the choice $m=3$ uses 31,969,861 products and gives RMS factor 34.67. Nine levels of rank-seven substitutions use 40,353,607 products and have RMS factor at least 99.22 by the [rank-seven coefficient theorem](https://arxiv.org/abs/2609.26077). This comparison fixes the block size. Letting a practical implementation stop much earlier changes the picture.

**The cyclic LITA schedule.** The two groups of ten blocks in the existing order-20 schedule each have a mean. A star computes that mean. A change of the two means, together with a triangular transformation of corresponding blocks, preserves the exact product and reduces measured error on centered Gaussian inputs. The unmodified schedule is faster. Its speed advantage over the other controls at large orders predates the change of basis.

## What the optional change of means costs

The following comparison uses a separate set of centered Gaussian inputs. Unmodified D2 saved 9.94% against HS2 at 20,480 and 16.05% at 30,720. The fused change targets accuracy. It added 3.66% and 2.92% respectively to the time of unmodified D2.

All times below count input transformations and output recovery. Relative errors use the Frobenius norm against the full FP64 result. GPU time is the median of CUDA events in milliseconds. Percentages in the paper use paired ratios within a round.

| Order | cuBLAS | Two-strip Strassen | D2 | D2 with fused change | Relative error of D2 | Relative error after change |
|---:|---:|---:|---:|---:|---:|---:|
| 10,240 | 90.06 | 90.08 | 93.95 | 97.87 | 2.48e−5 | 1.65e−5 |
| 20,480 | 749.72 | 632.97 | 570.82 | 590.76 | 3.48e−5 | 2.32e−5 |
| 30,720 | 2590.50 | 2111.02 | 1779.62 | 1831.25 | 4.26e−5 | 2.84e−5 |

These are the **large** runs. They use three centered Gaussian input pairs at 20,480 and one pair each at the other orders. Both cuBLAS and two-strip Strassen had smaller errors. The explicit **six** program at 4,096 with 32-wide leaves cut relative error from 1.14e−5 to 5.84e−6 with the square-root weights. It needed 121.37 ms against 5.47 ms for full cuBLAS. A CUDA program materializing three large point arrays is a poor schedule for small matrix products.

| Suite | Seeds | What is varied |
|---|---|---|
| six | 5301–5315 | Full six-label product, four weight choices, one-level Strassen, cuBLAS. Seeds 5301–5302 are ternary integers. Seeds 5303–5308 sweep $t=3$ through 8. Seeds 5309–5311 add 1 to both inputs. Seed 5312 counter-scales the inner dimension. Seeds 5313–5314 repeat $t=8$ and 5315 uses $t=4$ at half the leaf size. |
| mean | 94701–94706 | Two-pass changes with and without a shear, original D2, two-strip Strassen and cuBLAS. |
| large | 95101, 94701–94703, 95102 | Fused and two-pass implementations at three orders with the same controls. |
| protect | 94704–94708, 96441–96443 | Add inside scaling by two block norms and, separately, random signs. Includes the cost of reductions. |
| control | 94705, 96441 | Apply the same balancing to the two existing fast controls. |
| signs | 94706, 96443 | Apply the same random signs to the two existing fast controls and the transformed method, without norm scaling. |

The 38 records contain the final comparison runs. Preliminary weight and kernel trials guided the choices. One overlapping input preparation was stopped before timing and repeated when the device was free. The last four suites reuse some inputs. Repetition of a seed at the same order and distribution is one input pair. Offset inputs add one to independent standard normal entries. Opposed inputs multiply half the columns of A by 16, the rest by 1/16 and the corresponding rows of B by reciprocal factors. The original product stays fixed. The stress tests retain large errors. They should be read alongside the timing results.

## Checking and rerunning the two-method tests

From this directory the following checks use the stored measurements. The arithmetic checks use exact integer or rational operations. The raw trial checks validate schedules and recorded errors. Only running the hardware programs measures time.

~~~sh
python3 -B -S weighted_bound.py | cmp - weighted-bound.json
python3 -B hexagon_bounds.py | cmp - hexagon-bounds.csv
python3 -B hexagon_masks.py
python3 -B check_masked_pairs.py
python3 -B pair_report.py
python3 -B hexagon_replay.py --check
python3 -B d2_pairs_cuda.py --check
python3 -B fused_pairs_cuda.py --check
python3 -B dense_pairs_cuda.py --check
python3 -B dense_pairs_metal.py --check
python3 -B hexagon_masks_metal.py --check
python3 -B hexagon_paths_metal.py --check
~~~

Use NumPy 2.4.4 on the original architecture when regenerating inputs. On the CUDA machine, `python3 -B check_masked_pairs.py --cuda-inputs masked-pairs-cuda` recreates each masked stream and checks both methods' input digests. To rebuild the tables from the stored files, run `check_masked_pairs.py --write` followed by `pair_report.py --write`. The earlier [four-way CUDA records](hexagon-masks-cuda/) check the first input at order 10,240. Their timings are excluded from the two-method table.

See the [M5 procedure](structured-metal.md) for native reruns. For CUDA, use a checkout with its parent matrix multiplication scripts, Python, NumPy and CuPy. From this directory choose fresh destinations and run one trial at a time. The extracted archive contains the four frozen source files per order. The first command can also run on the machine used for export.

~~~sh
python3 -B live_cuda.py --build new-plans.pyz
python3 -B -m zipfile -e new-plans.pyz new-plans
export NVIDIA_TF32_OVERRIDE=0 CUPY_TF32=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B dense_pairs_cuda.py --output new-dense.json
for n in 10240 20480
do
  python3 -B d2_pairs_cuda.py --plan "new-plans/$n" --output "new-d2-$n.json"
  python3 -B masked_pairs_cuda.py "new-plans/$n" new-masked --controls hs2 masked_classical
done
python3 -B fused_pairs_cuda.py --plan new-plans/20480 --output new-fused.json
~~~

## Rebuild and check without a GPU

From the repository root with Python 3.14 and NumPy installed, run the following commands. The verifier checks the stored data without touching the CUDA host.

~~~sh
python3 -B matrix-multiplication/networks/verify.py
cd manuscript
latexmk -pdf -halt-on-error -interaction=nonstopmode harmonic.tex
~~~

Use `--mode math` for just the exact receipts or `--mode gpu` for just the stored GPU audit. From this directory, `python3 -B -S heavy.py --dense` performs a slower cross-check on literal grid points for every $t=3,\dots,8$ and both sign conventions. The normal audit already checks the direct expansion at 3 and 4. The cube checker uses the standard library. The separate structural inverse and scan decoder use SymPy. NumPy is needed for the order-20 search and for regenerating the CUDA schedules.

| Program | Check |
|---|---|
| [continuum.py](continuum.py) | Checks the seven products, dependent triples, tangent determinant, merging clusters and limiting cost transitions. |
| [channels.py](channels.py) | Exact coefficient checks for the continuous family, a collision of eigenvalues, and a rational check of the energy separation on seven edges. |
| [response.py](response.py) | Rational Schur complements, model reduction by stars, a failed diagonal realization on fixed vertices, and first and mixed second derivatives verified through bordered determinants. |
| [passive.py](passive.py) | Arbitrary rectangular products measured using pairs of terminals and positive conductances. |
| [gauge_search.py](gauge_search.py) | One exceptional weight, odd digit lengths, alias reuse, local duality and absolute bounds. |
| [heavy.py](heavy.py) | Three exceptional weights, arithmetic charges, absolute path bounds, term energies and both sign rules. |
| [routed.py](routed.py) | Coefficients, alias reuse, transposed decoding, recomputed arithmetic and all 3,848 outputs of three integer fixtures. |
| [asymptotic.py](asymptotic.py) | Integer Laurent coefficients of the large-$t$ limit and rational bounds on the optimum. |
| [compare.py](compare.py) | Exact comparison with recursive rank-seven substitutions and separate operation counts with independent binary stopping. |
| [independent.py](independent.py), [independent_centers.py](independent_centers.py) | A widened label for eight independent products. The family loses to a hybrid of an existing six-product grid and two recursive Strassen products at powers of two $t\ge16$. |
| [mean_search.py](mean_search.py) | Exact comparison of 1,350 changes of basis for the 3,990-term schedule. |
| [check_structure.py](check_structure.py), [structure_inverse.py](structure_inverse.py) | Run `python3 -B matrix-multiplication/networks/check_structure.py` separately with SymPy from the repository root. Exact recovery of weighted graphs after independent changes of basis. |
| [measurement_inverse.py](measurement_inverse.py) | Reconstruct free-potential graphs from unordered forms or reject by [the path and scale tests](measurement-inverse.md). |
| [structured_cubes.py](structured_cubes.py) | Expansion of every gate, potential-difference realizations and disjoint cube counts for two structured products. |
| [timing.py](timing.py), [verify.py](verify.py) | Common timing, full validation, exact receipt replay, source hashes, balanced orders, grouped medians and paired savings. |

The printed row names use the order (column bit, row bit, inner bit). In the integer enumerators the first of these is the **least** significant bit. The arithmetic schedule uses the sign rule of [cycle_alias.py](../cycle_alias.py). The CUDA grid uses the original [cycle_eight.py](../cycle_eight.py) signs. Both have the same limiting noise polynomial. Finite values differ slightly.

## Replay the grid and accuracy studies on NVIDIA

The experiments used CuPy 14.3.0, NumPy 2.4.4, Python 3.12, driver 580.196.07 and cuBLAS 12.9.2. Rebuild the plans from the checkout on the machine used for exports. Start in the repository root. Choose a fresh output directory.

~~~sh
cd matrix-multiplication
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CUDA_EXPORT="$(mktemp -d "$PWD/cuda-export.XXXXXXXX")"
python3 -B cuda_schedule.py "$CUDA_EXPORT"
cp cuda_trials.py "$CUDA_EXPORT/"
python3 -B -c 'import os, cuda_scale; os.chdir(os.environ["CUDA_EXPORT"]); cuda_scale.scale(20480); cuda_scale.scale(30720)'
printf '%s\n' "$CUDA_EXPORT"
~~~

Place the export directory and this `networks` directory, including `results`, on the GPU machine. Supply the path to the export in `CUDA_EXPORT`. The hardware programs use CuPy and the CUDA BLAS library. No Metal installation is needed on the GPU machine. From the copied `networks` directory, a small first test is

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 CUPY_TF32=0
systemd-run --user --scope --quiet -p MemoryMax=1536M -p MemorySwapMax=0 -p TasksMax=32 \
  nice -n 18 python3 -B replay.py "$CUDA_EXPORT" ./new-records --gpu 0 --suite six --seed 5302
~~~

For a full sequential replay choose another output directory and omit `--suite` and `--seed`. The launcher runs a separate process per input. The original records used card 1 for **six**, card 0 for **mean**, and the device index printed in each filename for the remaining suites. The launcher accepts a single device and will not overwrite a result. The host limit above uses systemd user scopes. The runtime also checks for free device memory and caps the CuPy pool at 18 GiB for **six** or 9, 24 and 41 GiB for orders 10,240, 20,480 and 30,720. It requires at least 3 GiB of additional free space before allocating. Driver and library allocations can live outside the pool.

A NaN-filled destination precedes each checked run. The full FP64 reference is computed in panels. The verifier checks recorded error metrics, input consistency across reused seeds, source digests and round ordering. Only a hardware replay independently recomputes the floating-point errors and timings.
