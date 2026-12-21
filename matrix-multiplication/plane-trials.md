# Packing a 16 by 16 tensor for GPU multiplication

This experiment uses a [free-origin variant](shear-potential.md) of the [pinned LITA construction](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py). The tensor already existed. The new work is how to divide its products into GPU batches, change its frame and transport a hardware permutation across the shared linear maps. See the [paper](../manuscript/balanced-products.pdf) for the proofs.

**What is a torsor doing here?** The [six-label cycle](cycle-eight.md) uses two digits for each matrix index and cancels mixed products. That choice supports the arithmetic theorem for deep recursion. The constructions here keep much larger leaves. We use translations to generate a partition of the terms of a different tensor. First eight points move under binary vector addition. Then seven points move cyclically, with two fixed. The number of labels follows from the incidence problem. The schedule with the smallest explicit word count breaks some of this symmetry.

All comparisons are **complete products** on one Apple M5. The reference RS is three standard Strassen levels with another split in the registers. RG uses the [balanced rank-48 tensor](register-trials.md) for two of those outer levels. S3 and S4 use three and four standard levels with MPS leaves. Every percentage below is a median of within-round savings against the named reference except for exact arithmetic ratios. A negative saving means a loss. Each time in ms is the method's own median. Compare times inside a single experiment.

## What moving the fragment layout buys

[Fragment records](fragment-trials/) · [All paired comparisons](fragment-trials/summary.csv) · [Metal generation](fragment_cut.py)

Each of three variants uses the same 2,234-product lift, seven translations of two templates, eight-load lookahead and a final register split. **Late** permutes the input and output at each batch. **Early** moves the input changes to the original matrices, retaining the late output. **Both** also defers the output change to the final scatter. All have the same scalar price and map volume.

For a linear map $L$ of shape $b\times a$ applied at every scalar position and a common permutation $P$ of those positions,

$$
(I_b\otimes P)(L\otimes I)=(L\otimes I)(I_a\otimes P).
$$

The prefix reads 256 input entries per position. The batches together read 1,230 entries from the shared cut in each input. The move therefore reduces the number of input reads with fragment permutations by $1-256/1230=79.19\%$. This is a count of **reordered** reads only. The result digests of all three variants match within each input.

Medians of 18 complete GPU products per method and order, in milliseconds

| Order | S3 | RS | RG | Late | Early | Both |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 63.39 | 63.51 | 64.89 | 77.19 | 73.96 | 78.78 |
| 6,144 | 186.84 | 184.11 | 181.71 | 199.46 | 194.05 | 193.48 |
| 8,192 | 429.17 | 412.38 | 393.87 | 425.12 | 407.02 | 409.62 |

Early against RS in the same rounds, and the effect of moving just the input permutation in the last column

| Order | Early ops | RS ops | Ops saved | GPU saved | Wall saved | GPU wins | GPU saved vs Late |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 69,890,015,232 | 84,779,466,752 | 17.56% | −16.13% | −16.12% | 0/18 | 2.33% |
| 6,144 | 234,336,043,008 | 285,434,707,968 | 17.90% | −5.07% | −5.11% | 2/18 | 3.83% |
| 8,192 | 553,634,758,656 | 675,761,094,656 | 18.07% | 2.11% | 2.34% | 10/18 | 5.73% |

At 8,192 the paired GPU savings over RS were 2.80%, 1.21% and 1.24% on the three inputs. Against S3 the same calculation saved 24.98% of operations and **5.23% GPU time**, winning 16 of 18. The register leaf code is common to Early and RS. The final side lengths differ, 256 and 512. S3 has 1,024-side MPS leaves. The largest relative errors were 2.7644e−5 for Early, 6.5304e−6 for RS and 4.6252e−6 for RG.

At identical 512-side register leaves RG saved 1.81% of operations and 5.19% of GPU time over RS, winning 14 of 18 rounds. RG had the smallest separate median. The paired savings of RG over RS in three other 8,192 experiments were 1.23%, 2.12% and 0.92%. The 5.19% result is specific to this session. Paired medians need not equal ratios of separate medians or compose across references.

## Fixed leaf comparisons and the register control

[Plane records](plane-trials/) · [All paired comparisons](plane-trials/summary.csv) · [Metal generation](plane_metal.py)

At 8,192 these six methods shared 18 rounds. I denotes the incident-edge schedule with MPS leaves, IR the same schedule with the extra Strassen split in registers. Each row carries the prices and times of the two algorithms actually compared.

| Candidate / reference | Leaf sides | Candidate ops | Reference ops | GPU ms | Reference ms | Ops saved | GPU saved | Wall saved | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I / S4 | 512 / 512 | 603,413,282,816 | 647,257,915,392 | 423.89 | 477.80 | 6.77% | 9.45% | 10.67% | 17/18 |
| I / S3 | 512 / 1,024 | 603,413,282,816 | 737,982,545,920 | 423.89 | 430.20 | 18.23% | 4.95% | 4.85% | 12/18 |
| I / RS | 512 / 512 | 603,413,282,816 | 675,761,094,656 | 423.89 | 412.72 | 10.71% | −2.17% | −2.38% | 8/18 |
| IR / S3 | 256 / 1,024 | 553,634,758,656 | 737,982,545,920 | 453.87 | 430.20 | 24.98% | −2.76% | −3.96% | 5/18 |
| IR / RS | 256 / 512 | 553,634,758,656 | 675,761,094,656 | 453.87 | 412.72 | 18.07% | −10.49% | −10.49% | 2/18 |
| RG / RS | 512 / 512 | 663,561,961,472 | 675,761,094,656 | 406.20 | 412.72 | 1.81% | 2.12% | 2.15% | 12/18 |

The I / S4 comparison fixes the MPS backend and the 512-side leaf. RG / RS fixes the register microkernel, depth and 512-side leaf. The remaining rows compare different ways to complete the same product, allowing leaf placement and size to vary. The **24.98%** is a count against S3. That comparison lost time. The separate [six-torsor experiment](cycle-trials.md) uses a different algorithm.

For $n=16k$, divide all prices by $k^2$. Conventional MPS dot accounting charges $2k-1$ per length-$k$ dot. The register version charges two per fused multiply-add including accumulation into zero, and counts repeated input transforms. The prices are

| Method | Operations divided by $k^2$ |
|---|---:|
| S4 | $4802k+10469$ |
| RS | $40131k/8+9440$ |
| I and all unframed MPS layouts | $4468k+14223$ |
| IR and all three fragment layouts | $2234\cdot117k/64+20925$ |

The last price includes the 16,457 outer linear gates and $2234$ applications of $(k/2)^2(7k+10k/32+8)$ before division by $k^2$. Against RS the fractional savings increase to 10.93% for I and 18.59% for IR. These limits apply to these arithmetic schedules. They carry no guarantee about speed or feasible device memory at larger sizes.

## Separating placement, accuracy and grouping

A second comparison used four methods, 12 paired rounds at 8,192. With the same MPS leaves, product count, batch lengths and arithmetic, I saved **2.49%** in paired GPU time over grouping consecutive terms, winning 11/12. The [dyadic frame](lift_moments.py) reduced the largest relative Frobenius error from 1.9463e−5 to 1.1393e−5. It cost 5,472 extra gates and 3,072 extra map words per position, taking 6.94% longer than I. The respective GPU medians were 458.31 ms for consecutive order, 444.50 for I, 472.93 for the frame and 436.13 for RS.

[Seven-shift records](seven-trials/) · [All paired comparisons](seven-trials/summary.csv) · [Source](seven_trials.py)

The third comparison used 24 rounds on new inputs at 8,192. All five lifts used MPS leaves and exactly 603,413,282,816 operations. RS took 433.61 ms, S3 took 448.51 ms and RG took 430.50 ms. RG saved 0.92% in paired GPU time against RS with 13 wins.

| Layout | Map words per position | GPU ms | GPU saved vs RS | GPU saved vs S3 | Wins vs RS |
|---|---:|---:|---:|---:|---:|
| Incident | 13,268 | 449.80 | −3.24% | 0.47% | 5/24 |
| Seven shifts | 13,044 | 452.91 | −3.57% | −0.69% | 7/24 |
| Seven shifts, early loads | 13,044 | 439.53 | −2.31% | 2.13% | 9/24 |
| Irregular, early loads | 12,948 | 445.90 | −3.64% | 0.09% | 4/24 |
| Irregular, delayed uses | 12,948 | 442.08 | −2.47% | 2.43% | 7/24 |

Advancing eight input loads in the seven-shift schedule saved 1.40% in paired GPU time relative to the original seven shifts. Delaying the suffix dependencies of each store until first use saved 1.77% over the irregular schedule with early loads alone. Each of these changes preserved the output digest. Different batches can cause differences in the order of floating-point summation.

### A bound on how much more regrouping can save

The first 2,016 products use fourteen batches of 144. Keep the remaining 218 products in two separate batches. At the cut after the margins, an ordinary edge costs eight live wires. Each endpoint of a closing edge costs seven and each endpoint of a path edge costs five, counting a repeated object of the same kind only once per batch. If the first fourteen widths sum to $W$, reads and writes in the linear maps total $3(256+327+2234)+4(W+110)-327$ words per position. A first write has no read. This counts shader accesses and excludes the leaf, cache effects and spills.

* [Affine planes](affine_planes.py) give 14 translated four-point sets over the additive group of the field with eight elements. Two incident edges per plane give $W=1176$, which attains the lower bound for four ordinary triples, two closing edges and two paths in each batch.
* [Seven shifts](plane_incidence.py) give $W=1120$, minimal with two templates and seven shifts. One template has counts $(5,4,0)$ and the other $(3,0,4)$.
* [Irregular grouping](irregular_cut.py) gives $1027\le W_{\min}\le1096$ for arbitrary assignments of whole pieces to the same fourteen batches. This reduces explicit map words from 14,640 in consecutive order to 12,948, an 11.56% reduction. The lower bound is 12,672. Further regrouping under these assumptions can remove at most **2.13%** of the remaining map accesses. It leaves open changes to the cut, the pieces, the hardware layout and the number of batches.

## Review and reproduction

Each run uses the same pair of resident real FP32 matrices for every method, the same serial queue and a shared Metal buffer pool. At 8,192 the pool including inputs and output uses 2,037 MiB. Every method has a full warmup. An experiment with $m$ methods uses $m$ timed rounds per input, balancing all positions and all ordered pairs of immediate neighbors within rounds. Both clocks include every map, leaf and reconstruction. GPU time runs from the first GPU start to the final GPU end. The wall clock adds encoding, submission and waiting. Compilation, data generation, I/O and validation are outside both clocks. Metal fast math and MPS reduced precision were off.

The warmup output is checked on every entry against a panelwise FP64 reference, at relative Frobenius tolerance 0.0002. A 512-side ternary case checked each experiment separately. The binary controls and RG are exact on those fixtures. Non-dyadic constants in the lift round even on ternary inputs. The checks record hashes of full outputs and inputs. Temporary matrices are discarded. The three Gaussian input pairs at each size and repeated rounds on a single machine support descriptive comparisons. We did not fix clocks or system load. Only one GPU trial ran at a time. We used separate development inputs for screening. A development attempt with ten methods stopped at the memory-pressure guard before verification. None of its times contribute to the tables.

The [identity checker](check_lift_identity.py) proves all 16,777,216 coefficients of the trace tensor with integer arithmetic. The [record checker](check_plane_trials.py) regenerates the plans, scalar counts, shader sources, inputs and timing summaries. The CPU check needs Python and NumPy. It does not regenerate the GPU outputs.

~~~sh
python3 -B -S check_lift_identity.py
python3 -B -S plane_incidence.py
python3 -B -S irregular_cut.py
python3 -B -S lift_moments.py
python3 -B check_plane_trials.py | diff -u plane-trials/summary.csv -
python3 -B check_plane_trials.py --seven | diff -u seven-trials/summary.csv -
python3 -B check_plane_trials.py --fragments | diff -u fragment-trials/summary.csv -
~~~

To rerun the GPU comparisons in three fresh directories on compatible Apple hardware, execute the following sequentially. Run the same checkers with the corresponding `--directory` option for new results.

~~~sh
set -e
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for off in 117197 387421 940369; do
 for c in main layout; do
   for n in 512 8192; do
    if [[ "$n" = 512 && "$off" != 117197 ]]; then continue; fi
    python3 -B -u plane_trials.py --size "$n" --seed "$((n+off))" --directory fresh-planes --cohort "$c"
   done
 done
done
for spec in 512:272533 8192:272533 8192:720497 8192:819835; do
 n=${spec%:*}; off=${spec#*:}
 python3 -B -u seven_trials.py --directory fresh-seven --size "$n" --seed "$((n+off))" --cohort cyclic; done
for spec in 512:154261 8192:154261 6144:154261 4096:154261 4096:426091 8192:426091 6144:426091 6144:934357 4096:934357 8192:934357; do
 n=${spec%:*}; off=${spec#*:}
 python3 -B -u fragment_cut.py --directory fresh-fragments --size "$n" --seed "$((n+off))" --cohort fragments
done
~~~
