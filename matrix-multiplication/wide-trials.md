# Cyclic groups of nine and ten labels on the M5

The two new register kernels had the lowest median GPU time of the eight tested methods for complete resident real FP32 matrix multiplication at both orders. The measured gain over register Strassen rose from **3.58% at 9,216** to **7.56% at 10,240**. The runs used the same device and precision and included the entire multiplication, including linear maps. All three 10,240 sessions encountered elevated memory pressure. The results describe these runs and should be repeated with more memory headroom before extrapolating.

[Proof paper, Section 14](../manuscript/balanced-products.pdf) · [Raw records](wide-trials/) · [All paired comparisons](wide-trials/summary.csv) · [Run](wide_trials.py) · [Verify](check_wide_trials.py)

## Complete products

GPU times are separate medians in milliseconds. The leaf column is the side of the last matrix product after all bilinear splits. The table includes every method in both cohorts.

| Method | 9,216 leaf | 9,216 ms | 10,240 leaf | 10,240 ms |
|---|---:|---:|---:|---:|
| Direct MPS | 9,216 | 972.45 | 10,240 | 1,460.84 |
| S3 | 1,152 | 627.80 | 1,280 | 850.11 |
| S4 | 576 | 671.61 | 640 | 888.18 |
| RS | 576 | 597.28 | 640 | 814.08 |
| R4 | 288 | 631.54 | 320 | 844.54 |
| RG | 576 | 593.13 | 640 | 776.25 |
| W | 512 | 594.63 | 512 | 784.39 |
| WR | 256 | **576.56** | 256 | **747.30** |

S3 and S4 stop after three and four ordinary Strassen levels and use MPS. RS and [R4](wide_control.py) add a split inside the registers to S3 and S4. RG is the [balanced order-four alternative](register-trials.md) with the same register kernel as RS. W and WR use the order-18 and order-20 lifts with MPS and register multiplication respectively. WR, RS, R4 and RG use the same 32 by 32 SIMD microtile and FP32 operations. R4 at 9,216 uses a cluster of two to divide the grid evenly. The others use four. Leaf sizes vary with the factorization. Neither order reaches a 512-side leaf by uniform binary splitting.

Each percentage of time saved is the median of $100(1-T_{\rm WR}/T_{\rm ref})$ in the same rounds. It can differ from the percentage obtained by dividing the two separate medians. At 9,216 WR uses 750,374,354,944 scalar operations. At 10,240 it uses 988,736,651,264.

| Order | Reference | Reference ops | WR ops saved | GPU saved | Wall saved | GPU wins |
|---:|---|---:|---:|---:|---:|---:|
| 9,216 | RS | 961,776,156,672 | 21.98% | 3.58% | 3.09% | 14/24 |
| 9,216 | R4 | 844,676,812,800 | 11.16% | 11.62% | 11.48% | 20/24 |
| 9,216 | RG | 944,162,832,384 | 20.52% | 2.64% | 2.39% | 15/24 |
| 9,216 | W | 817,844,977,664 | 8.25% | 3.38% | 3.40% | 16/24 |
| 10,240 | RS | 1,318,879,232,000 | 25.03% | 7.56% | 7.35% | 21/24 |
| 10,240 | R4 | 1,157,874,483,200 | 14.61% | 11.63% | 11.66% | 23/24 |
| 10,240 | RG | 1,294,450,688,000 | 23.62% | 4.85% | 4.67% | 17/24 |
| 10,240 | W | 1,077,642,788,864 | 8.25% | 5.19% | 5.48% | 19/24 |

The leading standard Strassen implementation by separate median at both orders was RS. Against RS, the input-wise paired GPU savings were 7.85%, 0.24%, 5.40% at 9,216 and **8.68%, 7.56%, 6.44%** at 10,240. Against RG they were 5.72%, 1.96%, −0.24% and 4.15%, 6.56%, 1.86%. The sign reversal at 9,216 and variation across inputs are reasons to report all three. The direct MPS wins (40.25% and 48.72%) concern a different reference.

## What the translations do

The six-label construction uses two digits for each of three matrix indices. Here the group acts on ordinary labels of a different tensor. Its job is to gather products that read common intermediate values. We use the [free-origin variant](shear-potential.md) of the [LITA generator](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py), with six extra products. The two larger orders keep the 512-side input blocks and 256-side register leaves from the [8,192 experiment](plane-trials.md).

A batch is built from ordinary triples, edges closed by an extra vertex, and pairs of directed paths. Translate an entire template by one element of the cyclic group. A shorter orbit is used when a nonidentity translation fixes the template. For instance the equilateral triples on nine labels form three batches. On ten labels a half-turn preserves a group containing the diameter 27, giving five shifts. A five-cycle on the even labels gives just two shifts. The [explicit representatives](larger_groups.py) cover each piece exactly once.

| Ordinary labels | Interior batches | Interior products | Final two batches | Live values at cut | Outer gates per position |
|---:|---:|---:|---:|---:|---:|
| 9 | 21 | 2,784 | 130 + 114 | 403 | 22,187 |
| 10 | 27 | 3,720 | 130 + 140 | 487 | 29,111 |

The [Metal generator](wide_metal.py) applies the register permutation at the input prefix and reuses each cut across all batches. It counts the actual suffix gates, including those repeated across batch boundaries. With $k=512$, $h=k/2$, $R$ total products and $L$ outer gates, the two prices are

$$
W=k^2(L+R(2k-1)), \qquad
WR=Lk^2+Rh^2(14h+10\lceil h/16\rceil+8).
$$

The second expression charges every repeated input transform and every initial addition into zero. The MPS count uses the classical scalar dot convention. Neither is an instruction count. The measured benefit of the extra register split is given by the W rows of the comparison.

## A lower bound with a stated stopping rule

We also considered a mathematical comparator that can choose its own depths. It can pad, tile by arbitrary disjoint rectangular boxes, and split into seven children of at least half the parent dimensions in each axis. It pays **zero for intermediate maps and joins** and the classical price $xz(2y-1)$ for an $x$ by $y$ times $y$ by $z$ stop. Its only width restriction is $y\ge m$. Row and column counts can be arbitrary. This describes the contracted length of a classical product, which a physical GPU can accumulate in smaller fragments.

For $m\ge4$ a tree costs at least

$$
xz F_m(y),\qquad F_m(y)=\min_{j\ge0}(7/4)^j\max(2m-1,2y/2^j-1).
$$

The proof shows that $F_m(a+b)\le F_m(a)+F_m(b)$. At each output coordinate a box tiling partitions the contracted index, so the same lower bound survives arbitrary such tilings. Monotonicity handles padding and shifting $j$ handles the seven children.

With $m=256$ the following **arithmetic guarantees** apply at every integer order in each row. The candidate has the same minimum final contracted length. Partial panels compute only their useful entries.

| From order | Repeated panel transforms | Shared, first addition charged | Shared, classical dots |
|---:|---:|---:|---:|
| 9,216 | 5.05% | 9.04% | 9.22% |
| 10,240 | 8.13% | 11.99% | 12.15% |

The first two columns of savings charge every addition into zero. The third omits those first additions, saving another $7Rh^2$ operations per call at order $bk$. All three charge arithmetic on padded entries. Copying and storing data are outside the arithmetic model, including any writes and rereads of shared forms.

Only the repeated-transform variant at the two specific test orders was run as WR. The uniform proof also uses orders 28 and 30, padding, outer binary levels and partial panels. The [rational certificate](retained-wide.json) gives the bounds at every interval endpoint and the [checker](retained_wide.py) repeats the proof. The [trial checker](check_wide_trials.py) verifies the two batched gate counts used by the certificate against the generated programs. The [symmetry check](lift_orbits.py) verifies two generators on every row of all three factor maps before reducing the first matrix units to eight orbits. The [exhaustive control](check_wide_lift.py) separately checks every first matrix unit at 18 and 20.

**Removing the stopping rule changes the conclusion.** Six ordinary levels with terminal widths 144 and 160 cost 714,284,303,616 and 978,210,534,400 operations respectively. Both counts are below WR. This depth was not timed. The earlier uniform theorem for six torsors has different arithmetic and leaves.

## Reusing the cut storage

We implemented a second layout for both W and WR. It preserves the batch order, every arithmetic expression and the number of explicit loads and stores. It reduces the requested shared Metal buffers by 303 and 347 MiB. These counts exclude compiler and operating system memory. The smaller allocation alone implies no time saving.

| Order | Active cut blocks at peak | Old pool, MiB | New pool, MiB | Saved |
|---:|---:|---:|---:|---:|
| 9,216 | 1,094 | 2,453 | 2,150 | 12.35% |
| 10,240 | 1,370 | 2,949 | 2,602 | 11.77% |

Each block holds $512^2$ FP32 scalars. The output has room after the largest leaf batch for 188 or 256 blocks. We fill that space with the last input wires to expire, half from each input. Every batch first reads its two sets of inputs, then forms products and accumulates contributions. After the last read we can use an input slot for a new output wire. We keep accumulated wires outside the final destination to avoid races with reconstruction.

For this fixed order, if $c_j$ output wires have started and $e_j$ input wires have expired through batch $j$, the cut needs $2v+\max(0,\max_j(c_j-e_j))$ blocks for input width $v$. The [allocator](compact_wide.py) attains this simultaneously-live lower bound with the three leaf buffers reserved and no recomputation. The [address checker](check_compact_wide.py) independently replays every block reference and verifies the original statement order. The proof in Section 14 states the precise storage assumptions.

Allowing the batches to move while preserving the summand order at every output wire cannot shrink the peak further. Join each earlier batch to every later one with which it shares an output wire. The unique possible first batch, then the unique possible next batch and so on force the first 18 or 20 positions respectively. Both peaks occur inside these fixed prefixes. The address checker verifies the dependencies on the generated programs.

### Replaying the first saved input

We used the first seed at each tested order and kept the same device, precision, driver, methods and round order. The parent samples macOS memory pressure every half second. At practical orders the replay requires normal pressure and at least 50% reported free memory before input generation and again before launching the native driver. Each warmup is validated against FP64 and its SHA-256 digest is compared with the original. This is a separate reproducibility check on one input per order. The timing ratios below compare WR and RS within the replay, with eight paired rounds. They cannot measure a causal speed change from the earlier layout across sessions.

| Order | WR GPU ms | RS GPU ms | GPU saved | Wall saved | GPU wins | Normal pressure samples during driver |
|---:|---:|---:|---:|---:|---:|---:|
| 9,216 | 570.68 | 609.73 | 7.57% | 7.55% | 6/8 | 121/121 |
| 10,240 | 722.61 | 803.74 | 7.36% | 7.14% | 7/8 | 164/164 |

The first attempt at 10,240 reached 50% free memory, then stopped before timing when the second check read 48%. Both successful full-size runs recorded 51% just before the driver. No timed round was dropped or rerun. The largest interval between pressure samples was below 0.52 s. Both runs matched all eight earlier warmup digests. Against the balanced RG variant the paired GPU savings were 5.69% and 8.08%, respectively.

The two ternary fixtures at 1,152 and 1,280 each matched four earlier warmup digests. Full-size tests compare every warmup entry for all eight methods. For the checks use [saved replays](compact-trials/), [paired timing table](compact-trials/summary.csv), [source](compact_trials.py) and [replay checker](check_compact_trials.py).

~~~sh
python3 -B check_compact_wide.py
python3 -B check_compact_trials.py | diff -u compact-trials/summary.csv -
~~~

To repeat an individual run use a new directory, the original size and the corresponding seed equal to the size plus 193813. For example the first practical order uses this command.

~~~sh
VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python3 -B compact_trials.py --size 9216 --seed 203029 --directory fresh-compact
~~~

## Original protocol and replay

Each order used three pairs of Gaussian inputs with seeds equal to the order plus 193813, 483953 and 748651. Within each run all eight methods read the same resident matrices. A complete warmup per method preceded eight timed rounds. Methods were balanced across positions and each ordered pair of immediate neighbors occurred once within rounds. One serial Metal queue and one GPU benchmark were active. Fast math and MPS reduced precision were disabled. The GPU clock spans the first GPU start through the last GPU completion. The wall clock adds encoding, submission and waiting. Both clocks include all transforms and outputs. Compilation, data preparation, file transfers and validation were outside both clocks.

The largest warmup errors against the panelwise FP64 reference, relative Frobenius norm over all entries, were 3.099e−5 and 3.528e−5 for WR and 6.922e−6 and 7.286e−6 for RS. All passed the established tolerance of 0.0002. The independent ternary inputs used the first seed offset. At 512 the controls agreed exactly. At 1,152 and 1,280 the non-dyadic lifts rounded as expected. Each raw record has both clocks, input and warmup digests, error summaries and plan, driver and shader hashes.

The shared GPU buffers including inputs and output totaled 2,453 MiB and 2,949 MiB. Launch checks require normal macOS pressure and at least 44% reported free memory at these sizes. We observed elevated pressure during all three 10,240 sessions. Validation of the last run waited for pressure to return to normal. No timed round was dropped or rerun. This system load could affect timings despite balancing the order.

From the matrix-multiplication directory, verify the exact bounds and replay the recorded trials on CPU with Python and NumPy.

~~~sh
python3 -B -S retained_wide.py | diff -u retained-wide.json -
python3 -B check_wide_trials.py | diff -u wide-trials/summary.csv -
~~~

To generate fresh outputs on compatible Apple hardware with sufficient free memory, use a new directory and execute serially.

~~~sh
set -e
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for spec in 512:193813 1152:193813 1280:193813 9216:193813 10240:193813 10240:483953 9216:483953 9216:748651 10240:748651; do
 n=${spec%:*}; off=${spec#*:}
 python3 -B -u wide_trials.py --directory fresh-wide --size "$n" --seed "$((n+off))"
done
python3 -B check_wide_trials.py --directory fresh-wide
~~~
