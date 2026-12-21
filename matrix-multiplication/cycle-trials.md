# Optimizing matrix multiplication on the M5

**Three-level Strassen was fastest in the practical test at all three orders.** At 8,192 the new paired version took 10.56% longer than three-level Strassen, saved 25.22% against direct MPS, and was effectively tied with four-level Strassen using the same 512-side leaves. A separate experiment accelerates the original six-torsor kernel and the deep Strassen tree using the same hardware matrix instruction. The two experiments use the same inputs at 8,192 and separate timing rounds.

## Practical comparison with MPS leaves

Median GPU milliseconds for complete real FP32 products in one six-method experiment. S2, S3 and S4 mean two, three and four standard splits. $P_t$ uses one standard split, three aggregated product pairs and one unpaired product. Each paired half has $t$ tiles per axis. $P_4$ and S3 share leaf size $n/8$. $P_8$ and S4 share leaf size $n/16$.

| Order | Direct MPS | S2 | S3 | $P_4$ | S4 | $P_8$ |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 72.94 | 68.66 | **68.57** | 89.79 | 83.72 | 82.51 |
| 6,144 | 313.48 | 240.23 | **217.86** | 271.17 | 282.14 | 268.48 |
| 8,192 | 806.11 | 590.04 | **538.11** | 649.48 | 591.50 | 587.64 |

The next table compares **the same candidates and references within each row** at 8,192. Each saving is a fraction of the corresponding reference. Negative time savings mean a slowdown. The arithmetic count prices the represented scalar circuit. The timers cover the actual MPS calls and all transforms.

| Candidate | Reference | Leaf sides | Operations saved | GPU time saved | Wall time saved | GPU wins |
|---|---|---:|---:|---:|---:|---:|
| $P_4$ | S3 | 1,024 / 1,024 | −12.21% | −20.86% | −20.99% | 2/18 |
| $P_8$ | S4 | 512 / 512 | −2.15% | +0.30% | +0.80% | 11/18 |
| $P_8$ | S3 | 512 / 1,024 | +10.41% | −10.56% | −10.82% | 3/18 |
| $P_8$ | Direct MPS | 512 / 8,192 | +39.86% | +25.22% | +24.73% | 16/18 |

The three input-wise median GPU savings for $P_8$ against S4 were −0.27%, +0.73% and +3.85%. Against S3 they were −9.76%, −10.58% and −9.56%. Compared with direct MPS, $P_8$ took 19.98% longer at 4,096 and saved 12.27% at 6,144. The first table's separate medians can give different ratios from the paired results.

The largest relative Frobenius errors across the three 8,192 inputs were 3.81e−6 for $P_8$, 6.53e−6 for S4, 4.60e−6 for S3 and 1.62e−6 for MPS. The error for $P_8$ was smaller than S4's on each of these inputs. The fastest method at this size was S3.

## How the larger products arise

The [six-label expansion](cycle-eight.md) groups by the three bits of the omitted own labels. The odd groups cancel. Each even group leaves two complementary diagonal codes. Within that pair the three own indices become ordinary block indices. On the remaining three axes put the difference $e_i-e_0$ in the slot common to both orientations, and $e_j$ in its partner. Their pairing is $\delta_{ij}$. A mixed triple has a coordinate active only in its common slot and sums to zero.

This gives the two-product identity in [Pan's discussion of trilinear aggregation, Section 9](https://doi.org/10.1070/SM8833). The new experiment applies it to pairs of Strassen terms. It changes the circuit and the arithmetic count. The [paper](../manuscript/balanced-products.pdf) and [exact checker](check_pair_faces.py) give the grouping and the ordered coefficient expansion.

For two independent products $AB,UV$ of $t$ by $t$ blocks, form

$$
D_{xyz}=(A_{zx}+U_{xy})(B_{xy}+V_{yz}),\qquad R_{xy}=U_{xy}B_{xy}.
$$

With $x,y,z$ from 1 through $t$, direct expansion proves

$$
\begin{aligned}
 (AB)_{zy}&=\sum_xD_{xyz}-\Big(\sum_x(A_{zx}+U_{xy})\Big)V_{yz}-\sum_x R_{xy},\\
 (UV)_{xz}&=\sum_yD_{xyz}-A_{zx}\Big(\sum_y(B_{xy}+V_{yz})\Big)-\sum_y R_{xy}.
\end{aligned}
$$

The three correction faces cost $3t^2$ block products. Each pair uses $t^3+3t^2$ products and $4t^3+10t^2-6t$ block additions. The [Metal implementation](face_metal.py) stores $U,B$ once and reuses the row and column sums. It streams one $z$ slice per batch of $t^2+2t$ MPS products. In standard Strassen order, pair terms $(2,3),(5,4),(6,7)$ and evaluate term 1 with $\log_2 t$ more splits. The $P_8$ and S4 plans share the code for term 1. S4 applies the same three-level routine to the other six terms.

For $n=16k$ the exact model gives these bills.

| Method | Leaf order | Leaf products | Map operations | Total operations |
|---|---:|---:|---:|---:|
| S3 | $2k$ | 343 | $6696k^2$ | $k^2(5488k+5324)$ |
| $P_8$ | $k$ | 2,455 | $10746k^2$ | $k^2(4910k+8291)$ |
| S4 | $k$ | 2,401 | $12870k^2$ | $k^2(4802k+10469)$ |

Thus $P_8$ costs less than S3 for all integer $k\ge6$. S4 costs less than $P_8$ for all $k\ge21$. At 8,192 the corresponding totals are 737,982,545,920, 661,182,480,384 and 647,257,915,392. This comparison covers three fixed formulas. Faster timing does not follow from the operation count.

## Hardware matrix instructions for the original cycle

The [eight-by-eight experiment](cycle-gpu.md) used explicit lane shuffles and two length-four FP32 dot chains. The [new implementation](cycle_native.py) measures the M5's register layout with a tagged matrix. It checks that the observed order agrees with the index permutation used when packing and unpacking. In between, both algorithms use Metal's `simdgroup_multiply` on FP32 matrix fragments. This changes the floating-point reduction. The mathematical leaf bill stays 512 multiplications and 448 additions, with an FMA counted as two. These are represented arithmetic counts, without a claim about the instruction count inside a hardware multiply.

| At 8,192 | Explicit shuffle GPU ms | Hardware multiply GPU ms | GPU time saved by changing the leaf | Wall time saved |
|---|---:|---:|---:|---:|
| Six-torsor cycle | 3,106.14 | 1,718.81 | 42.82% | 42.65% |
| Ten-level Strassen | 4,369.01 | 2,175.73 | 49.34% | 49.34% |

With hardware matrix instructions on both sides, **the cycle saved 19.34% in GPU time and 19.66% in wall time**, winning all 12 paired rounds. The three input-wise GPU savings were 18.20%, 22.82% and 16.16%. The largest relative errors were 2.19e−5 for the cycle and 7.26e−5 for Strassen. The arithmetic advantage remains 24.87%. Both codes became faster, with a larger improvement for Strassen. Explicit shuffles on both sides gave a 27.78% paired GPU saving in these fresh runs. Within each algorithm, the two versions use the same inputs, transforms and dispatch schedule. Only the lane layout and leaf operation change.

An additional [diagnostic run](cycle-trials/profile-8192-206035.json) grouped adjacent dispatches into separately timed command buffers. In that run, the cycle's multiplication and first projection used 1,929 ms with shuffles and 921 ms with the matrix instruction. The deep Strassen leaf stage went from 2,199 to 778 ms. Further batching neighboring grid points in [two-by-two patches](cycle_patch.py) gave the same output digest as the hardware cycle but took 1,715 ms versus 1,361 ms in that single diagnostic. We retained the original point order for balanced trials. The profile has extra command boundaries and a fixed order. Its timings are excluded from every paired comparison.

## What was held fixed

All runs used the same Apple M5 with real FP32 inputs, fast math and MPS reduced precision disabled. Each method begins with the same two resident matrices and finishes with a full row-major output. All maps, launches, MPS batches and output assembly are included. The GPU clock spans first start through last end, including gaps. The wall clock also includes command encoding, submission and waiting. Compilation, generation, file transfers and FP64 checking are outside both clocks.

For each size, seeds were the order plus 236731, 652921 and 891377. There were three Gaussian input pairs. In each experiment, each input used one serial queue, a common allocation pool, one warmup per method and one timed call per method per round. Each method occupied each position once per input and each ordered pair of different neighbors occurred once. The four-method experiment had four rounds per input. The large-leaf experiment had six. Summary percentages use the median of the within-round quantity $100(1-t_{candidate}/t_{reference})$. The 12 or 18 rounds reuse inputs on one device. These are descriptive measurements, with no extrapolation to other machines.

At 8,192 the 512-side paired method and its five controls shared 1,548 MiB of Metal buffers. The [small-leaf arena](cycle_workspace.py) reuses storage between methods and places one projected input in the final destination until output assembly. It uses 2,407.42 MiB including inputs and output. An earlier diagnostic with separate buffers hit the memory-pressure guard before verification and was discarded. The instrumented run was repeated with the arena.

The first warmup output of every method was checked entry by entry against a panelwise FP64 product, using relative Frobenius tolerance 0.0002. Separate ternary integer runs at 512 required exact equality. The verifier regenerates plans, shader text, source hashes, operand hashes, map counts and paired summaries. The records save errors and output digests. A fresh GPU run is necessary to regenerate the output values.

## Reproduce the comparison

Use Python 3.12 or later and NumPy from the matrix-multiplication directory. The [raw records](cycle-trials/) include [both clocks and individual-input statistics](cycle-trials/summary.csv). Recompute them without a GPU with the following commands.

~~~sh
python3 -B -S check_pair_faces.py
python3 -B check_cycle_trials.py | diff -u cycle-trials/summary.csv -
~~~

For new timings use macOS with Metal, MPS, clang++ and the tested fragment layout. The layout check fails on unsupported hardware. The following sequence writes to a fresh directory and runs methods serially.

~~~sh
set -e
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
mkdir fresh-trials
python3 -B cycle_trials.py --cohort large --size 512 --seed 237243 --directory fresh-trials
for off in 236731 652921 891377; do
  for n in 8192 4096 6144; do
    python3 -B cycle_trials.py --cohort large --size "$n" --seed "$((n+off))" --directory fresh-trials
  done
done
python3 -B cycle_workspace.py --cohort small --size 512 --seed 237243 --directory fresh-trials
python3 -B cycle_workspace.py --cohort profile --size 8192 --seed 206035 --directory fresh-trials
for off in 236731 652921 891377; do
  python3 -B cycle_workspace.py --cohort small --size 8192 --seed "$((8192+off))" --directory fresh-trials
done
python3 -B check_cycle_trials.py --directory fresh-trials
~~~
