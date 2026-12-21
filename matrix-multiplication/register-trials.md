# How much does a fourth split in registers save?

**At order 8,192 the matched comparison is 1.81% fewer arithmetic operations and 1.23% less GPU time.** Both methods got the new register kernel. The balanced tensor won 14 of 24 rounds. Its largest measured relative error was about 29% smaller. The much larger savings on the six-torsor grid concern a different algorithm.

## Eight complete products on one Apple M5

Median GPU milliseconds per real FP32 matrix product, with all maps included. S2, S3, S4 use that many standard Strassen splits with MPS at the leaves. G uses one standard split and [a balanced order-four formula](balanced-strassen.md) with 48 products. P8 is the earlier [paired construction](cycle-trials.md). RS and RG apply one more standard split inside the GPU registers of S3 and G respectively.

| Order | Direct MPS | S2 | S3 | S4 | P8 | G | RS | RG |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 82.44 | 77.99 | 73.31 | 94.13 | 95.84 | 73.25 | 74.27 | 74.51 |
| 6,144 | 326.28 | 263.46 | 241.61 | 288.58 | 284.07 | 237.45 | 235.93 | 231.63 |
| 8,192 | 848.52 | 617.65 | 558.82 | 602.06 | 599.63 | 540.83 | 536.76 | 530.94 |

Each time percentage below is the median of the 24 **within-round** values of $100(1-T_{RG}/T_{reference})$. This differs from dividing separate medians. At 4,096 the direction even reverses and there is no clear winner. The first three rows use identical register kernels. The second three give the comparison against the previous three-level control.

| Order | Reference | RG ops | Reference ops | Ops saved | GPU saved | Wall saved | GPU wins |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | RS | 83,447,250,944 | 84,779,466,752 | 1.57% | 1.59% | 1.65% | 15/24 |
| 6,144 | RS | 280,504,958,976 | 285,434,707,968 | 1.73% | 2.07% | 2.16% | 16/24 |
| 8,192 | RS | 663,561,961,472 | 675,761,094,656 | 1.81% | 1.23% | 1.25% | 14/24 |
| 4,096 | S3 | 83,447,250,944 | 92,422,275,072 | 9.71% | 1.66% | 2.40% | 16/24 |
| 6,144 | S3 | 280,504,958,976 | 311,532,650,496 | 9.96% | 4.38% | 4.52% | 22/24 |
| 8,192 | S3 | 663,561,961,472 | 737,982,545,920 | 10.08% | 3.35% | 3.39% | 18/24 |

At 8,192 RG saved 11.23% of GPU time against S4, even though RG performed 2.52% **more** modeled arithmetic. S4 writes out the next split. RS keeps it in registers too and was the fastest Strassen control at this order. The input-wise paired savings of RG against RS were 1.41%, 0.64% and 1.33%. Compared with G using MPS, RG saved 8.41% of arithmetic but took 0.11% longer in paired GPU time, winning 11 of 24. At 6,144 the corresponding GPU saving against G was 3.16% with 20 wins. The measurements support keeping both options.

The largest relative Frobenius errors at 8,192 were 3.26e−6 for G, 4.60e−6 for S3, 4.62e−6 for RG and 6.53e−6 for RS. These observations describe the tested data. The change from G to RG carries an accuracy cost.

## What actually runs

For $n=8m=16h$, the [generator](register_trials.py) reads the three order-four circuits directly from the [paper](../manuscript/balanced-products.tex). The two algorithms stream seven groups with 48 or 49 packed pairs of side $m$. The [Metal leaf](register_leaf.py) handles a 32 by 32 output per SIMD group. It applies a binary split to the middle bit in a row or column address $(i,a,p)$ where $a$ is a bit and $0\le p<8$. Each of the four 16 by 16 output regions has seven persistent 8 by 8 accumulators. The reconstruction happens once after the full inner loop. Both methods pair consecutive horizontal fragments in one vector load. The register codes share this schedule, memory layout and FP32 arithmetic.

Charging two operations per fused multiply-add including the first accumulation into zero, the bill for $b$ packed pairs with $L$ outer map operations per position is

$$
h^2\Big[b\big(14h+10m/32+8\big)+4L\Big].
$$

Each input map is repeated $m/32$ times across the other spatial dimension. RS has $(b,L)=(343,1674)$ and RG has $(336,3158)$. The saving is $h^2(819h/8-5880)$. Its fraction of RS increases towards **$1/49$**, about 2.04%. This limit is specific to replacing two standard digits by one balanced order-four digit. It says nothing about the maximum speedup on hardware. The MPS controls use the conventional scalar count $2k-1$ for a length-$k$ dot, and no hardware instruction count is inferred from either model.

## Why six torsors?

One coordinate each for the row, contracted and column indices gives three labels. In the basic construction each task omits a different one of the three in each slot. On $t+1$ points per label with $t$ data digits, separable maps, nonzero weights and exact diagonal pairings, a mixed choice whose omissions partition the labels always survives. Its three pairing matrices each have rank at least $t-1$. A third independent task forces just such a mixed choice. The [proof](../manuscript/balanced-products.pdf) also excludes any three terms of one standard Strassen split, even allowing linear dependence between their outer forms.

Two tasks fit. An exact lower bound on live points in this model is $(t+1)^3-3(t+1)$. It is attained by shifting one partner of the common difference maps. At $t=8$ this reduces 704 to 702 products per pair. Three pairs and the remainder still need 2,449 versus 2,401 for S4. More generally, at $t=2^d$ the excess over $2\cdot7^d$ for one pair is 4, 12, 16, 60 and 2,224 for $d=1,\ldots,5$. For $d\ge6$ already $8^d>2\cdot7^d$. The timed P8 method used the original 704 terms. The new bound is a statement about a direct evaluation grid. It is not a tensor rank lower bound.

Two digits on each index give six labels. This allows six independent tasks on a different grid, or the eight **dependent** block products whose extra mixed terms cancel in the [cycle](cycle-eight.md). Six is a useful construction choice. Other grids and maps, nonseparable encodings, further factorization of the live terms or explicit corrections are outside the obstruction.

## Protocol and verification

Each input uses the same two resident matrices for all eight methods, one queue, a shared buffer pool, one warmup per method and eight timed rounds. Each method occupies each position once, and each ordered pair of immediate neighbors occurs once. The GPU measurement spans the first GPU start through the final GPU end. The wall interval includes creating the command buffer, encoding, submission and waiting. Both include the input maps and complete row-major reconstruction. Compilation, generating data, file transfers and checking are outside the clocks. No reduced precision or fast math is enabled. The 8,192 runs shared 1,548 MiB of Metal buffers.

The warmup results were compared entry by entry with a panelwise FP64 reference at relative Frobenius tolerance 0.0002. A separate ternary input at order 512 gave exact equality. The hardware permutation of fragment entries is probed on each run. Each size has three Gaussian input pairs with seeds equal to the size plus 184177, 501103 and 764411. These are repeated observations on one device. No concurrent GPU trial was run. A CPU check of earlier records overlapped part of the last 8,192 timing session. Neither clocks nor system load were held constant. [Leaf-only screening](register_bench.py) used other inputs to choose the register shape and layout. None of those partial timings enter this table.

The [records](register-trials/) preserve operand hashes, independent check results, source and plan hashes, both clocks, and all rounds. The [summary](register-trials/summary.csv) gives the input-wise results. To verify from the matrix-multiplication directory with Python and NumPy, run

~~~sh
python3 -B -S check_pair_limit.py
python3 -B check_register_trials.py | diff -u register-trials/summary.csv -
~~~

The checker regenerates the inputs, arithmetic bills, plans and shaders and replays the recorded summaries. Actual GPU outputs are temporary. To regenerate them on compatible Apple hardware, use a new directory and run serially.

~~~sh
set -e
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for spec in 512:184177 8192:184177 8192:501103 8192:764411 \
            6144:184177 4096:184177 6144:501103 4096:501103 \
            6144:764411 4096:764411; do
    n=${spec%:*}
    offset=${spec#*:}
    python3 -B register_trials.py --size "$n" --cohort main \
        --seed "$((n+offset))" --directory fresh-register
done
python3 -B check_register_trials.py --directory fresh-register
~~~
