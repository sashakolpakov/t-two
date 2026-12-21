# Where the GPU gain survives

The [subsequent head-to-head trials](balanced-strassen.md) test a
different, balanced 48-product formula inside the outer split. They
give a small measured lead over standard Strassen at 8,192. The
results below use seven-product factors throughout.

All GPU tables give **median milliseconds for one full matrix product**
on the same Apple M5. Each percentage uses the control in that row.
A positive percentage means less elapsed time. Controls include the
whole native GPU computation, including any packing and output assembly.

**At real order 8,192**, three layers of the transported seven-product
formula took **786.25 ms**. Classical MPS took **1,214.34 ms** in one
call and **951.47 ms** with the best tested blocking. Standard Strassen
at the same depth took **778.07 ms**. Blocking explains a substantial
part of the apparent win over the single call. The tensor split still
saves **17.36%** against the faster classical control. These measurements
give no clear speed advantage over standard Strassen.

**For complex inputs**, the two-layer three-point version reduced time
against the fastest of four direct 3M implementations on both tested
inputs at each order. The gains at 4,096 were **15.87% and 10.59%**.
The three-point coordinates consistently improved accuracy relative to
Gauss at the same depth. Their timing order varied.

[Arithmetic and retained percentages](retained-tiles.md) ·
[Mean-square model](product-errors.md#mean-square-error-at-any-depth) ·
[Measurement checker](check_gemm.py)

## Real FP32 against classical blocking and standard Strassen

[The native comparison](blocked_bench.py) uses the same inputs, output,
scratch allocation, queue, clock and precision policy for all eight
methods. Each row links the raw samples. The first four columns after
the order are classical MPS. A grid with $t$ tiles per axis uses $t^3$
calls on original-stride submatrices. For an output tile the first call
overwrites it and subsequent calls accumulate using beta one.
[The MPS implementation](blocked_mps.inc) requires no packing for this
control. The last four columns change only the real bilinear formula
and depth, retaining the same streamed outer schedule and MPS leaves.

| Order | Single MPS | Grid 2 | Grid 4 | Grid 8 | Transported 2 | Transported 3 | Strassen 2 | Strassen 3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [4,096](blocked-4096.json) | 106.15 | 104.55 | 103.40 | 116.83 | 107.61 | **94.48** | 103.66 | 99.98 |
| [6,144](blocked-6144.json) | 413.52 | 419.42 | 436.60 | 398.57 | 384.78 | **333.29** | 353.02 | 334.43 |
| [8,192](blocked-8192.json) | 1,214.34 | 1,080.43 | 1,055.83 | 951.47 | 835.33 | 786.25 | 812.56 | **778.07** |

For three layers, compare against the lowest classical median in the
same row. A win is a lower GPU time within the paired round. The
paired percentage is the median of the eight individual time reductions.

| Order | Best classical grid | Time saved | Paired saving | Wins | Wins over Strassen 3 |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 4 | 8.63% | 8.96% | 7/8 | 5/8 |
| 6,144 | 8 | 16.38% | 17.68% | 8/8 | 4/8 |
| 8,192 | 8 | 17.36% | 19.53% | 7/8 | 4/8 |

At 8,192 the native submit-to-completion medians were 1,219.72 ms
direct, 1,017.76 ms on grid 8, 799.35 ms transported and 795.14 ms
for Strassen at three layers. Relative Frobenius errors in the same
order were $1.62,0.576,10.64,4.60$ in units of $10^{-6}$. Standard
Strassen is the better measured choice there if error matters.
The first [failed offset test](rejected-block-origin/README.md) is
excluded in full. Its replacement uses the same input seed.

An earlier [four-method comparison](real_tiles.py) on a different
input measured the following. The last column compares against one
direct call. The stronger blocking and Strassen comparisons above
are needed to interpret these numbers.

| Order | Single MPS | One layer | Two layers | Three layers | Three vs single |
|---:|---:|---:|---:|---:|---:|
| [4,096](real-tile-4096.json) | 87.29 | 93.39 | 88.49 | 82.22 | 5.80% |
| [6,144](real-tile-6144.json) | 455.23 | 436.77 | 400.50 | 344.71 | 24.28% |
| [8,192](real-tile-8192.json) | 1,258.26 | 966.15 | 911.76 | 807.85 | 35.80% |

### How the seven-product kernels work

The [binary maps](tile_maps.py) use the order-two basis change
[described and attributed here](transported.md#give-both-sides-the-order-two-changes).
Each index is split into leading binary digits and a dense local index.
The left and right linear forms on corresponding blocks are evaluated
in the packing kernels. The output uses the transpose of the test map.
At depth three and side 8,192 the dense leaves have side 1,024.
Each of seven outer steps packs two batches of 49 matrices, calls MPS
on the batch and scatters the results. Output updates are ordered on
one command buffer. Keeping only one batch live limits the shared
buffer pool to 1,356 MiB, including both inputs and the output.

A three-level classical split uses 512 leaf products. Both fast
formulas use 343. This is the source of the sustained leading-term
reduction. For the [real implementation](real_tiles.py) the streamed
outer step trades some extra additions for lower memory use. The
[standard Strassen control](blocked_bench.py) uses the same seven
groups, the same leaf side and batch size and the same memory policy.
We make no claim of a new rank-seven identity.

## Cartesian complex64 on the same GPU

[The experiment](tile_bench.py) crosses two complex formulas with
four schedules. **P** is the symmetric [three-point formula](eisenstein.md)
and **G** is Cartesian Gauss. Both use three real products. Direct
batch packs all three before one MPS batch call. Direct serial makes
one MPS call per plane. The depth-one and depth-two schedules fuse
projection and binary packing, then call MPS on batches of 7 and 49
respectively, once per plane. Two output lanes retain the first two
real results until the third contribution arrives.

| Order and input | Batch P | Batch G | Serial P | Serial G | One P | One G | Two P | Two G |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [2,048 A](tile-2048.json) | 38.41 | 38.33 | 40.53 | 39.94 | 38.37 | 37.49 | **35.74** | 36.04 |
| [2,048 B](tile-repeat-2048.json) | 35.21 | 35.09 | 38.56 | 37.86 | 34.50 | 35.73 | **34.10** | 36.93 |
| [3,072 A](tile-3072.json) | 168.92 | 174.87 | 172.20 | 184.54 | 162.02 | 152.07 | 151.35 | **148.94** |
| [3,072 B](tile-repeat-3072.json) | 163.81 | 165.46 | 172.35 | 173.92 | 155.56 | 158.68 | **140.92** | 145.49 |
| [4,096 A](tile-4096.json) | 344.04 | 351.35 | 342.28 | 402.33 | 319.92 | 321.62 | 287.96 | **275.30** |
| [4,096 B](tile-repeat-4096.json) | 354.74 | 413.79 | 410.72 | 450.38 | 353.17 | 361.29 | **317.19** | 339.04 |

Here the comparison follows **Two P** across all six rows and
uses the fastest of the four direct medians in each row.

| Order | Input A saving | A wins | Input B saving | B wins |
|---:|---:|---:|---:|---:|
| 2,048 | 6.78% | 5/8 | 2.80% | 5/8 |
| 3,072 | 10.40% | 6/8 | 13.97% | 8/8 |
| 4,096 | 15.87% | 8/8 | 10.59% | 6/8 |

At 4,096, Two P had relative error about $4.64\times10^{-6}$ and
Two G about $5.68\times10^{-6}$. Direct P was more accurate at about
$1.33\times10^{-6}$. Across the 24 matched P/G pairs the error ratio
ranged from 0.81598 to 0.81934, with batch and serial giving the same
direct results. The [mean-square calculation](product-errors.md#mean-square-error-at-any-depth)
gives 0.81650 under a product perturbation model. The measured ratio
supports the accuracy motivation for the coordinates. Their speed
advantage over Gauss is unresolved. This complex test uses direct
3M controls and has no independent classical blocked or standard
Strassen complex control.

## What happened to the previous two-level LITA experiment?

The [previous advantage](stream-gemm.md) was against another sparse
formula on the same backend. A [separate native run](vendor_gemm.py)
compared the full free-outer, pinned-inner two-level implementation
to two direct MPS 3M controls. The compensated version used extra
arithmetic on each wire. The plain FP32 port preserved the same sparse
schedule and failed the accuracy threshold at every order.

| Order | Direct P | Direct G | Compensated | Compensated / fastest direct | Failed FP32 relative error |
|---:|---:|---:|---:|---:|---:|
| [2,048](vendor-2048.json) | 41.71 | 37.70 | 1,999.32 | 53.03× | 0.01254 |
| [3,072](vendor-3072.json) | 175.04 | 195.00 | 5,529.53 | 31.59× | 0.01286 |
| [4,096](vendor-4096.json) | 401.96 | 418.57 | 11,033.84 | 27.45× | 0.01409 |

The compensated errors were below $3.69\times10^{-8}$. At these
orders the real leaves of the sparse scheme have sides 2, 3 and 4.
The measurements favor using large native GEMMs at the leaves. They
do not establish a lower bound on future implementations of LITA.

For a separate CPU reference, [Apple Accelerate](accelerate-results.json)
took 121.99, 468.87 and 1,212.36 ms at 2,048, 3,072 and 4,096 with
the same complex inputs A. These are native CPU wall medians for
[CBLAS cgemm](accelerate_gemm.c) with the default threading policy.
They are excluded from all GPU comparisons.

## Protocol and reproduction

Each GPU record contains one input pair of independent standard normal
FP32 components, one warmup per method and eight balanced rounds.
Seeds are $241220+n$ for the initial runs and $791019+n$ for the
second inputs. Every method occurs equally often in each position and
each distinct ordered neighbor pair occurs equally often within rounds.
The result includes all stages between resident inputs and the final
resident output. It excludes file I/O, compilation, allocation,
verification and host transfers. The [native runner](native_runner.mm)
records GPU timestamps and a second submit-to-completion wall clock.
Metal fast math and the MPS reduced-precision option are off.
Python generates inputs, compiles the runner and checks results outside
the timed intervals.

The output buffer starts filled with NaNs for the first warmup. A
panelwise FP64 or complex128 reference checks every entry of that
output. Nonfinite results fail. The common cutoff for relative
Frobenius error is $2\times10^{-4}$. Timed repetitions reuse the same
operands and do not save additional outputs. The checker regenerates
the plans, shaders, input and source hashes, and recalculates summaries
from the records. Reproducing the numerical errors requires a device
rerun. Tiny timing differences have little weight given eight rounds
and variation in absolute latency. These runs cover one M5 machine
and dense square products with alpha one and beta zero.

From this directory on the measured Mac, use a fresh output directory
for device repetitions. The first two checks need no device run.

~~~sh
python3 -B -S retained_tiles.py
python3 -B check_gemm.py
results=$(mktemp -d)
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for n in 2048 3072 4096
do
  python3 -B vendor_gemm.py --size "$n" --output "$results/vendor-$n.json"
  python3 -B tile_bench.py --size "$n" --output "$results/tile-$n.json"
  python3 -B tile_bench.py --size "$n" --seed 791019 --output "$results/tile-repeat-$n.json"
done
python3 -B accelerate_bench.py --output "$results/accelerate-results.json"
for n in 4096 6144 8192
do
  python3 -B real_tiles.py --size "$n" --output "$results/real-tile-$n.json"
  python3 -B blocked_bench.py --size "$n" --seed 791019 --output "$results/blocked-$n.json"
done
~~~
