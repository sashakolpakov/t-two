# Six native GPU products at eight orders

**At orders 6,656, 7,168 and 8,192 the balanced 336-product kernel G
won 65 of 72 paired GPU comparisons against three standard Strassen
levels.** At 8,192 the median paired saving was 3.25% on the GPU
and 3.27% from command creation through completion. On this hardware
direct MPS was fastest by median GPU time at 3,072 and standard
Strassen at 4,096. G had the lowest median GPU time at the other six
tested orders.

![Paired time savings and their spread](six-way/paired.svg)

## How much time did each method take?

Median GPU milliseconds per full matrix product, pooling the two input
pairs equally. Each column has 24 timed calls per size. Bold marks the
lowest marginal median.

| Order | Direct MPS | S2 | S3 | T3 | G | QG |
|---:|---:|---:|---:|---:|---:|---:|
| 3,072 | **24.51** | 27.15 | 27.15 | 27.53 | 25.76 | 28.05 |
| 4,096 | 72.32 | 69.88 | **66.98** | 67.94 | 67.54 | 69.29 |
| 4,608 | 130.25 | 113.15 | 108.13 | 106.31 | **105.43** | 109.73 |
| 5,120 | 169.25 | 143.38 | 137.96 | 137.94 | **135.81** | 139.80 |
| 6,144 | 317.64 | 258.33 | 234.84 | 238.16 | **233.00** | 243.18 |
| 6,656 | 400.09 | 318.51 | 284.84 | 288.38 | **278.77** | 294.62 |
| 7,168 | 489.33 | 377.45 | 344.72 | 348.21 | **334.08** | 353.54 |
| 8,192 | 800.19 | 579.37 | 538.88 | 538.30 | **512.78** | 543.77 |

* **Direct MPS** uses one full-size native matrix multiplication.
* **S2** and **S3** use two and three standard Strassen levels.
* **T3** uses three seven-product digits with the [transported maps](real_tiles.py).
  Its linear bill is 1,476 operations per leaf position, compared
  with 1,674 for S3.
* **G** uses one standard outer digit and a balanced order-four
  inner digit. Its 3,158 linear gates per position buy a reduction
  from 343 to 336 block products, along with lower error than S3.
* **QG** changes G's outer digit to [three translated points](translated-differences.md).
  The linear bill rises to 4,022. The measured advantage of this
  change was accuracy.

For order $8m$, S3, T3, G and QG all schedule seven groups of dense
$m$-side leaves. S3 and T3 have 49 products per group, G and QG 48.
All four specialize offsets at compile time. S2 uses seven groups of
seven leaves of side $2m$. The [exact proofs](../manuscript/balanced-products.pdf)
give the operation comparison and the assumptions behind the perturbation
model. The [larger arithmetic savings](strassen-bound.md) involve
different circuits and smaller leaves.

### Operation counts for these exact GPU schedules

The [count checker](measured_counts.py) matches the original run
records to the two formulas and recomputes both paired clocks. Each
line uses the same two methods, order and leaf size for all three
percentages. The integer bills are for the represented classical
leaf algorithms, with each fused multiply-add priced at two.

| Order | Leaf | S3 operations | G operations | Arithmetic saved | GPU time saved | Wall time saved |
|---:|---:|---:|---:|---:|---:|---:|
| 3,072 | 384 | 39,039,713,280 | 38,466,846,720 | 1.47% | 1.96% | 1.66% |
| 4,096 | 512 | 92,422,275,072 | 90,934,083,584 | 1.61% | 2.06% | 3.90% |
| 4,608 | 576 | 131,538,235,392 | 129,357,471,744 | 1.66% | 1.92% | 1.63% |
| 5,120 | 640 | 180,375,961,600 | 177,316,659,200 | 1.70% | 1.12% | 1.95% |
| 6,144 | 768 | 311,532,650,496 | 306,070,290,432 | 1.75% | 1.06% | 1.91% |
| 6,656 | 832 | 396,009,582,592 | 388,978,663,424 | 1.78% | 2.78% | 1.26% |
| 7,168 | 896 | 494,524,219,392 | 485,650,694,144 | 1.79% | 3.01% | 2.07% |
| 8,192 | 1,024 | 737,982,545,920 | 724,513,587,200 | 1.83% | 3.25% | 3.27% |

At 8,192 the 336 ordinary leaf products alone cost 721,202,184,192
operations. Even if every pack and scatter were free, the arithmetic
advantage over S3 could reach only 2.274%. Reaching 24% with the
same classical leaf size would allow at most 261 products, before
paying for maps. This limits the arithmetic gain from improving the
maps alone. It places no ceiling on runtime improvements.

The six-torsor construction with side-eight leaves has an arithmetic
advantage of 27.03% over standard Strassen with the same leaves.
The [separate Metal experiment](cycle-gpu.md) now times both methods,
including the cycle's recomputed sums and zero padding. To see why layout
matters, suppose each FP32 leaf has two packed inputs and one packed
output, each written and read once. For $r$ leaves of side $m$ these
buffers account for $24rm^2$ logical bytes. This gives 320.13 GiB for
the side-eight cycle and 404.08 GiB for the side-eight Strassen tree,
versus 7.88 and 8.04 GiB for G and S3. Fusion, registers, cache and
map intermediates can change actual traffic substantially. These
figures describe a hypothetical buffer interface. No bandwidth or
transfer bottleneck was measured.

[Full counts and timing data](six-way/operations.csv)

## Did G consistently win within a round?

Each cell gives the median of $100(1-t_G/t_{reference})$ and the
number of G wins in 24 pairs. A positive percentage means less time
for G. GPU denotes the command-buffer interval. Wall includes encoding,
submission and the wait for completion.

| Order | GPU vs S3 | Wall vs S3 | GPU vs T3 | GPU vs direct MPS |
|---:|---:|---:|---:|---:|
| 3,072 | 1.96% · 17 | 1.66% · 15 | 5.75% · 20 | −5.92% · 4 |
| 4,096 | 2.06% · 17 | 3.90% · 14 | 3.00% · 18 | 7.70% · 22 |
| 4,608 | 1.92% · 15 | 1.63% · 16 | 2.03% · 18 | 18.67% · 24 |
| 5,120 | 1.12% · 17 | 1.95% · 16 | 3.42% · 19 | 21.19% · 24 |
| 6,144 | 1.06% · 16 | 1.91% · 19 | 2.41% · 19 | 26.57% · 24 |
| 6,656 | 2.78% · 21 | 1.26% · 19 | 2.77% · 23 | 29.34% · 24 |
| 7,168 | 3.01% · 22 | 2.07% · 18 | 3.35% · 22 | 30.97% · 24 |
| 8,192 | 3.25% · 22 | 3.27% · 21 | 3.06% · 21 | 35.67% · 24 |

The ratio of two marginal medians answers a different question.
At 8,192, $1-512.78/538.88$ gives 4.84% while the paired median
gives 3.25%. At 4,096 those statistics even give different winners.
The paired result preserves which two measurements were taken in
the same round. All rounds enter the calculation, including outliers.

At 8,192 the two fresh inputs separately gave 11/12 GPU wins each
against S3 and paired savings of 2.79% and 3.25%. When G came before
S3 it won 12/12, and when it came after S3 it won 10/12. The pooled
middle 50% of paired savings spanned 1.31–4.25% by linear interpolation.
The spread of rounds is descriptive. The machine, input pairs and
thermal history are shared.

### Comparison with the earlier four-method experiment

At three sizes the [earlier 32 rounds](balanced-strassen.md) used
identical G and S3 shader hashes and the same timing boundaries.
Their other competitors differed. The last two columns combine
the 32 earlier within-round ratios with the 24 fresh ones, weighting
rounds equally and keeping all pairings within their original runs.

| Order | Earlier GPU | Fresh GPU | Combined GPU | Combined wall |
|---:|---:|---:|---:|---:|
| 4,096 | −0.63% | 2.06% | 1.71% · 32/56 | −1.85% · 25/56 |
| 6,144 | 1.18% | 1.06% | 1.13% · 39/56 | 1.79% · 40/56 |
| 8,192 | 2.25% | 3.25% | 2.32% · 49/56 | 2.23% · 48/56 |

At 4,096 the evidence for a repeatable speed advantage remains
inconclusive. The largest order has the strongest repeat evidence.
Measurements are limited to these schedules, this device, these
orders and dense Gaussian inputs.

## Accuracy and scope

Each of the 96 method/input combinations passed a panelwise FP64
reference check of **all entries** of its first warmup. The output
was initialized with NaNs before that warmup. Timed products reused
buffers, and their individual outputs were not saved. The common
threshold was relative Frobenius error below $2\times10^{-4}$.
At 8,192 the larger error of the two inputs in units of $10^{-6}$
was 1.621 for direct MPS, 3.248 for S2, 4.600 for S3, 10.641 for
T3, 3.264 for G and 2.721 for QG.

Across all 16 input pairs G reduced relative error by 28.6–29.1%
against S3 and QG by 40.5–40.9%, rounded to a tenth of a percentage
point. QG took 0.54% more paired GPU time than S3 at 8,192 and
8.74% more at 3,072. Direct MPS gave the lowest error on every
pair. The theoretical RMS ratios assume isotropic inputs, exact linear
maps and a specified perturbation covariance. They provide no bound
on the observed FP32 errors or times.

## Reproduction and data

The [driver](six_way.py) selects one [native executable](native_runner.mm)
for all six methods. Each run used Apple M5, macOS 26.4.1, real FP32
inputs and outputs, MPS default arithmetic with reduced precision
disabled and Metal fast math disabled. The same input pair, serial
queue and shared memory pool serve all methods. The largest shared
buffer allocation was 1,356 MiB. A timed call includes every input
map, product and output reconstruction for resident data. Compilation,
input generation, file I/O and reference verification occur outside.
Python controls the experiment and checks results. The timed work
runs in native code.

Each size uses two seeds plus the side length. Each seed gets 12
rounds, with every method twice in every position and every ordered
pair twice as adjacent neighbors within rounds. There are 192 rounds
and 1,152 timed products. Runs were serial and the second pass
reversed the order of sizes. The existing memory-pressure guard
checks before allocation, before execution and before verification.

[All raw records](six-way/) · [per-input and pooled CSV](six-way/summary.csv) ·
[verifier](check_six_way.py) · [figure source](timing_figure.py)

Set LILLE to the local path of the [catalogue tensor](https://fmm.univ-lille.fr/4x4x4_tensor.mpl.bz2).
Its required SHA-256 is
`5e6c6488e9982961d8d476dcc09972ce7de7a74a1deb0c913fbd309679ba2c49`.
To verify saved records without further device work, regenerate the
input hashes, plan, coefficients, shaders and paired summaries. This
checks the saved error fields for consistency. Recomputing floating
errors requires a new device run.

~~~sh
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
checks=$(mktemp -d)
python3 -B check_six_way.py --source "$LILLE" > "$checks/summary.csv"
cmp "$checks/summary.csv" six-way/summary.csv
python3 -B -S timing_figure.py > "$checks/paired.svg"
cmp "$checks/paired.svg" six-way/paired.svg
~~~

To repeat on a Mac with Metal, MPS and Clang, keep those thread
settings and use a fresh output directory.

~~~sh
results=$(mktemp -d)
for seed in 381719 573047
do
  if test "$seed" = 381719
  then set -- 3072 7168 4096 6656 8192 5120 6144 4608
  else set -- 4608 6144 5120 8192 6656 4096 7168 3072
  fi
  for n in "$@"
  do
    python3 -B six_way.py --source "$LILLE" --size "$n" \
      --labels mps fixed2 fixed3 transported g3 qg3 --cycles 2 \
      --seed "$seed" --output "$results/$seed-$n.json" || exit 1
  done
done
~~~
