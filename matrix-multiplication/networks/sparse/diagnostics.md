# What sets the sparse crossover?

There are three separate questions. How many arithmetic operations does a circuit remove? How expensive are its linear maps? How often can we reuse a known pattern of zeros? The measurements below vary these costs independently. They use the same two RTX A6000 cards as the [original sparse comparison](README.md).

The [subsequent implementation](compact/README.md) keeps one signed level at block width 2,048. By combining layout changes with the maps, it saved 4.74% against a direct control that pays for the same layout, including input transpose. The tables below document the earlier implementation.

## Timing the block transformations

The [event profile](profile_bsr.py) inserts CUDA events at the two numerical boundaries inside the original shared circuit. It uses seed 20261222 on card 0 and the same two checked programs, with eight matched rounds per size. Each input digest and round order matches the corresponding [original](bsr-a6000.json) or [larger trial](sparser-q24.json). We checked output differences against direct FP32 before and after timing. The original trials separately checked each method against FP64. The [profile records](bsr-stages.json) give the following median milliseconds.

| Order | Block side | Direct | Prepare | Seven products per path | Recover | Map cost | Time saved in products | Net time saved |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 512 | 0.891 | 0.335 | 0.797 | 0.239 | 0.573 | 0.095 | −0.479 |
| 32,768 | 2,048 | 52.535 | 5.221 | 46.145 | 3.766 | 8.991 | 6.447 | −2.547 |
| 65,536 | 4,096 | 434.476 | 20.751 | 379.016 | 15.094 | 35.843 | 55.549 | +19.718 |
| 98,304 | 4,096 | 650.863 | 31.088 | 559.297 | 22.640 | 53.730 | 89.001 | +35.287 |

The direct method already skips all missing blocks. The last three columns take the sum or difference within each round before taking its median. Independent medians need not add. Additional event boundaries can alter the timings, so use the original whole-call measurements for the primary estimates.

Each input transform reads four tiles and writes seven. Recovery reads seven and writes four. For tile side k and a total of X active input and output blocks, that means 44Xk² bytes of logical FP32 reads and writes outside the products. At order 65,536 with 4,096-wide blocks this is 19.25 GiB per product and 12.25 GiB of intermediate arrays. Caches, compiler choices and register spills can change physical traffic. At fixed graph size, the map work grows quadratically with block side and the leading product work grows cubically.

## Changing the circuit

The [interactive comparison](comparison.html) shows both timing clocks and the results for each input. The [new implementation](variants.py) keeps the original numerical method as a control and introduces two alternatives. Each trial pairs exactly one circuit with a fresh timing of direct block multiplication. The input graph stays fixed at 16 groups, with two nonzero blocks per row and three output blocks per row. The scripts use the given block boundaries. The [general packing rule](packing.py) runs separately from these GPU programs. They do not search arbitrary input matrices for profitable subblocks.

* **Views** feeds two unchanged quadrants of each input directly to cuBLAS. The other five operands occupy separate storage. Grouping by leading dimension increases the batched GEMM calls from two to six. At block side 2,048 this saved 0.50 GiB of workspace but lost 5.03% of GPU time against direct. Copying all seven lost 4.21% in this session.
* **Two levels** computes both levels of each input transform within a single kernel. Each thread loads a position from 16 subblocks and writes 49 final operands for each input. The output kernel reverses the process. Neither kernel stores the intermediate seven results of its first transform in a separate global array. The numerical products are batched by reduction pass. The [depth calculation](depths.md) explains why this saves almost twice as much arithmetic as one level and requires 75% more leaf storage.

| Order | Block side | One level vs direct | Two levels vs direct | Two-level GPU wins | Two-level arithmetic saved |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 512 | −52.08% | −124.16% | 0/16 | 22.87% |
| 16,384 | 1,024 | −22.77% | −28.60% | 0/16 | 23.15% |
| 24,576 | 1,536 | −11.59% | −12.22% | 0/16 | 23.25% |
| 28,672 | 1,792 | −7.69% | −29.90% | 0/16 | 23.27% |
| 32,768 | 2,048 | −4.21% | −3.25% | 0/16 | 23.29% |
| 34,816 | 2,176 | −12.19% | −27.87% | 0/16 | 23.30% |
| 36,864 | 2,304 | −2.31% | −16.37% | 0/16 | 23.31% |
| 38,912 | 2,432 | −10.04% | −7.15% | 0/16 | 23.32% |
| 40,960 | 2,560 | −0.76% | +0.94% | 15/16 | 23.32% |
| 43,008 | 2,688 | −7.76% | −18.31% | 0/16 | 23.33% |
| 45,056 | 2,816 | +0.89% | −8.48% | 0/16 | 23.33% |
| 47,104 | 2,944 | −5.06% | −1.51% | 0/16 | 23.34% |
| 49,152 | 3,072 | +1.54% | +5.25% | 16/16 | 23.34% |
| 65,536 | 4,096 | +5.31%† | +12.05% | 16/16 | 23.37% |

[Per-input results, error and workspace](variants.csv) · [Finer grid](variants-grid.json) · [Width 2,048](variants-2048.json) · [Intermediate widths](variants-mid.json) · [Width 4,096](variants-4096.json)

† At width 4,096 the one-level figure comes from the [original session](bsr-a6000.json). We checked that the two sessions used identical input bytes and obtained identical errors for the direct product. Each percentage compares a single candidate with direct in its own paired trial. The two depths never raced each other directly.

Width 2,560 is the first measured win for two levels. The 0.94% margin is small. At 2,688 they lost every round. At 2,816 one level won 14/16 rounds and saved 0.89%, while two levels lost 8.48%. Both lost at 2,944. The extra widths are exploratory follow-ups to the initial tests at 2,048, 2,304, 2,560, 3,072 and 4,096.

At 3,072 the two-level method won by 5.25% with both seeds individually above 5%. At this width its extra arrays occupy 12.06 GiB, compared with 6.89 GiB for one level. The worst relative Frobenius errors were 2.00 × 10⁻⁶ and 1.41 × 10⁻⁶ respectively. At 2,304 the two-level version was much slower despite saving nearly the same fraction of operations. It uses 576-wide products there. The timings alone cannot identify the cause of the slowdown.

At width 4,096 the GPU medians were 433.81 ms for direct and 382.18 ms for two levels. Median savings across pairs were 12.05% on both clocks. The participating inputs and output occupy 7 GiB. One level adds 12.25 GiB of workspace and two add 21.44 GiB. Maximum relative Frobenius errors against FP64 rose from 1.15 × 10⁻⁶ for direct to 1.62 × 10⁻⁶ for one level and 2.30 × 10⁻⁶ for two.

Each cell uses two Gaussian input pairs and eight balanced rounds per pair against direct FP32 with TF32 off. Where several candidates were tested, their order reverses on the second seed. All numerical work including both transforms is timed. Construction of the support, compilation, input generation, allocation, pointer setup and full FP64 validation are separate. Each width uses a different input shape. A positive result at one width gives no guarantee at intervening widths.

## Reusing irregular scalar CSR supports

The original [CSR control](csr_control.py) asked CuPy to find and construct a sparse output on every call. For the same two supports, [csr_reuse.py](csr_reuse.py) sorts each row's 36 paths by destination once, builds a CSR output, and stores ranges and two value indices per path. The kernel assigns one thread per output entry. Changing the numerical values leaves the path plan valid. Changing where the nonzeros occur can invalidate it.

On card 1 each mask needed about 3.54 MB for path metadata in addition to the CSR output. With alternating values and 12 paired calls, the [single-call trial](csr-reuse.json) gave median synchronized wall times of 0.057 and 0.056 ms using the existing plan, and 0.716 and 0.725 ms with fresh CuPy CSR multiplication. Building a plan took 13.20 and 10.72 ms respectively in a separate set of three builds per mask. We checked every timed output against independent FP64 path sums. These isolated timings exclude the value updates and plan construction.

The [series trial](csr_series.py) measures the complete sequence with **one new plan per sequence**. Both methods start from GPU-resident CSR matrices and two GPU-resident sets of values. Each iteration copies in alternate values, runs the product and synchronizes. The reusable method also downloads the indices, builds the path plan on the CPU, uploads the metadata and allocates a CSR result within the timed sequence. CuPy constructs its own CSR output on every iteration. The experiment needs only the current result. It checks the final output of every series against FP64. The one-time CUDA compilation or load (132.95 ms for the planned kernel), first library use, initial data transfer and validation are outside the clocks.

| Products | 81411 plan, ms | 81411 fresh, ms | Saved | 81413 plan, ms | 81413 fresh, ms | Saved |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15.33 | 0.83 | −1,737.22% | 14.71 | 0.90 | −1,575.25% |
| 12 | 15.30 | 6.40 | −137.00% | 14.80 | 6.30 | −136.63% |
| 32 | 16.68 | 20.25 | 23.40% | 16.21 | 20.40 | 24.69% |
| 64 | 18.13 | 40.82 | 55.88% | 18.02 | 40.20 | 56.24% |
| 256 | 29.26 | 170.44 | 82.98% | 30.22 | 162.33 | 81.40% |

Each entry is a median of six [matched sequences](csr-series.json) with alternating method order. Both masks crossed between 12 and 32 calls in this test. The [rank certificate](theory.md#a-sharper-obstruction-for-the-two-measured-scalar-supports) shows that all 294,912 scalar products are necessary on each support in an exact bilinear algorithm. The gain here comes from reusing metadata and storage. Both methods evaluate the same scalar paths. No comparison with a vendor symbolic-reuse API or another optimized fixed-pattern implementation is implied.

## Reproduction

Run the checks from this directory. The block checks require the shared source in the parent directory. The scalar checks require NumPy.

~~~sh
python3 -B -S profile_bsr.py
python3 -B -S check_variants.py
python3 -B -S comparison.py
python3 -B csr_reuse.py --check
python3 -B csr_series.py
~~~

For new runs on an idle CUDA GPU with NumPy and CuPy, choose unused paths. The profile uses the same input generator and checks its bytes against the two original archives. The largest profile needs over 36 GiB of free device memory. The 4,096-wide two-level trial checks for 39.44 GiB free including the reference and headroom. For smaller cards select a subset of widths in the variant runner.

~~~sh
python3 -B profile_bsr.py --output profile-new.json
python3 -B variants.py --widths 256 512 768 896 1088 1216 1344 1408 1472 --methods original two --output grid-new.json
python3 -B variants.py --widths 1024 --output variants-new.json
python3 -B variants.py --widths 1152 1280 1536 --methods original two --output mid-new.json
python3 -B variants.py --widths 2048 --methods two --output large-new.json
python3 -B csr_reuse.py --output calls-new.json
python3 -B csr_series.py --output series-new.json
~~~

The variant runner accepts half the stored block side in `--widths`. It uses a fixed graph size and compares every reachable entry against FP64 before and after timing.
