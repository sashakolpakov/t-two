# Full complex GEMM with two order-32 tensor factors

On an Apple M5 the transformed implementation took **6.54% less median
GPU time at order 4,096** than the two-level LITA implementation in the
first run. Both start with resident Cartesian complex64 matrices and
return their complete product. All methods use the same native Metal
runner, compensated arithmetic, shaders, real leaf size and memory pool.
Only the three linear maps per level, their sizes and their coefficients
change. This compares implementations of fixed formulas. It does not
establish competitiveness with a vendor GEMM or the best possible LITA
implementation. The [subsequent MPS measurements](vendor-check.md)
found that the compensated sparse implementation took 27.45 to 53.03 times
as long as the faster direct vendor control at the tested orders.
The [large-leaf analysis](retained-tiles.md) gives separate bounds for
replacing large GEMMs and for lifting better terminals through a common
outer tensor.

## Measurements

GPU and native wall times are medians in seconds. Each row uses one
input pair and six paired rounds. A win is a shorter GPU interval in
the same round. The percentage is one minus the ratio of the two GPU
medians. **Transformed** means free outer origin and pinned inner origin,
with the common shear in both.

| Order and data | LITA GPU | Transformed GPU | GPU time saved | Wins | LITA wall | Transformed wall |
|---:|---:|---:|---:|---:|---:|---:|
| [2,048](stream-2048.json) | 1.632 | 1.560 | 4.38% | 6/6 | 1.633 | 1.569 |
| [3,072](stream-3072.json) | 4.505 | 4.134 | 8.25% | 6/6 | 4.542 | 4.157 |
| [4,096](stream-4096.json) | 8.266 | 7.726 | 6.54% | 6/6 | 8.280 | 7.743 |

Timing varied over the course of the runs. The median of the six
within-round percentage reductions is 4.23%, 7.57% and 8.38% respectively.
The largest first-run relative Frobenius error was $3.71\times10^{-8}$,
rounded up. The test checks every entry of the first warmup for each
method against an independently computed complex128 product.

### Equal product counts at 4,096

The [repeat](stream-equal-4096.json) used a second independent input
pair. The [three-way driver](stream_equal.py) used all six permutations
once. Each method took each position twice. Absolute times shifted
substantially between sessions, so each ratio uses the control from
the same session.

| Maps | Real variable products | GPU seconds | Wall seconds | GPU time saved | GPU wins vs LITA |
|:---|---:|---:|---:|---:|---:|
| LITA at both levels | 38,605,900,800 | 10.834 | 10.856 | — | — |
| Both origins pinned after the shear | 38,605,900,800 | 10.055 | 10.068 | 7.20% | 5/6 |
| Free outer and pinned inner | 38,622,236,160 | 9.845 | 9.876 | 9.13% | 6/6 |

Even at identical product counts, the transformed version saved time
in this comparison. Its median within-round reduction was 8.99%.
For the free outer map that quantity was 8.96%. All three methods
had relative Frobenius error below $3.70\times10^{-8}$ on the new
input. The runs are too small to separate the two transformed versions
reliably or establish a hardware-independent time bound.

## What the tensor and the torsor contribute

The product is specified by all its linear tests. At side 32 write
$$
 \operatorname{tr}(ABC)=\sum_{h=1}^r U_h(A)V_h(B)W_h(C).
$$
Taking $C=E_{ji}$ selects $(AB)_{ij}$. In an implementation one
applies the transpose of the test map to the products and swaps its
two matrix indices. Tensoring two copies of this identity and using
ordinary products on $k$-square leaves gives the order $n=1024k$
identity. This follows by writing each matrix index in digits of sizes
$32,32,k$. A contracted index must agree in all three digits. The leaf
products retain their left-to-right order.

The [control](stream_control.py) uses the two-level tensor square of the
[pinned LITA generator](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py).
Its order-32 formula has 14,180 terms. The transformed maps use three
pieces of freedom.

1. **The origin.** An auxiliary coordinate $g$ can be translated on an
   affine line. The special origin kills six terms. Restore them before
   varying $g$. To see why the full formula is independent of the origin,
   subtract the desired trace tensor. The difference vanishes on each
   of the hyperplanes obtained by permuting the special origin in all
   slots. Choose four such hyperplanes with independent normals. In a
   basis containing the four normals, every surviving tensor coefficient
   would have to include each of the four in at least one of its three
   slots. This is impossible. The [full argument](zero-section.md#why-the-origin-is-free)
   gives the private coordinate establishing independence. The free
   map sets $g=0$ and keeps the six terms, giving 14,186.
2. **The basis.** Apply $X\mapsto HXH^{-1}$ in all three slots, with
   $H=\left(\begin{smallmatrix}I&0\\ J/28&I\end{smallmatrix}\right)$ and
   $J$ the $16\times16$ all-ones matrix. The product inside the trace
   becomes $HABCH^{-1}$, whose trace is unchanged.
3. **The edge differences.** Use the [potential](shear-potential.md)
   $\widehat Y_b(i,j)=Y_b^*(i,j)+\sigma_b(\lambda_i-\lambda_j)$, with
   $\sigma=(1,-1,-1,1)$. Around a triangle the three differences add
   to zero. For example the signs in $Y_2(i,j)+Y_1(j,k)-Y_0(k,i)$
   turn the added terms into the negative of
   $(\lambda_i-\lambda_j)+(\lambda_j-\lambda_k)+(\lambda_k-\lambda_i)$.
   Choosing the potential from the row sums makes the outgoing
   $\widehat Y_2(i,16)$ vanish for all 16 ordinary labels. The linked
   proof also checks the margins, paths, boundary and center. The GPU
   evaluates the resulting sparse factors directly.

The [three-point torsor](eisenstein.md) supplies a common complex
interface to **every** method. Put $\zeta=(-1+i\sqrt3)/2$ and write
$X+iY=a+\zeta b$ with $a=X+Y/\sqrt3$ and $b=2Y/\sqrt3$. Given
$c+\zeta d$ on the right, set $P=ac$, $Q=bd$, $S=(a-b)(c-d)$.
Since $\zeta^2=-1-\zeta$, the product is
$$
 (P-Q)+\zeta(P-S).
$$
This identity works for matrices. Both competitors get exactly the
same three real projections. The experiment measures the change of
maps. It does not isolate an advantage of the three-point identity.

## Exact work in the timed schedules

Write each input map as $FSL$ and apply the three test factors in
reverse transpose order. In the [transformed implementation](stream_maps.py)
a cut keeps only the wires needed later. A repeated scalar can have
several physical copies to shorten a long transpose row. Such copies
and the cost of restoring shifted coordinates are included in the
sparse tables.

| Map at one level | Terms | Intermediate widths | Nonzero entries across all nine tables |
|---|---:|---:|---:|
| LITA factorization used here | 14,180 | 1,190 and 1,175 | 175,713 |
| Transformed, pinned | 14,180 | 1,104 and 1,168 | 163,116 |
| Transformed, free | 14,186 | 1,091 and 1,159 | 157,167 |

An entry count includes unit weights and signed copies. For an outer
map with $e_o$ entries and $r_o$ terms and an inner map with $e_i$
entries, the three projections apply exactly
$$
 3k^2(1024e_o+r_o e_i)
$$
coefficients. Indeed the outer maps act on $1024k^2$ positions and each
of the $r_o$ inner maps acts on $k^2$. A split row of the outer test
map consumes every coefficient exactly once across the chunks. Thus
the control uses $8,014,621,356k^2$ entries, the transformed pair
$7,424,707,752k^2$, and the two pinned transformed maps
$7,440,046,992k^2$. These are reductions of **7.36%** and **7.17%**
at every $n=1024k$. A coefficient application is a logical use in the
sparse formula. Cache behavior, reuse of a coefficient across a tile
and the compiled instruction count can differ.


### Total arithmetic including fixed scales

Let $A$ count the linear work outside ordinary dot products, divided
by $k^2$, and put $B=3r_o r_i$. Count a sign or copy as free, a
nonunit fixed scale as one, and a fused multiply-add as two. A row
with $m>0$ entries uses $m-1$ additions and one scale for each weight
other than $\pm1$. The first projection kernel forms its real coordinate
at each input use. Across all three passes it spends six operations per
first-lift coefficient per position, including three evaluations of
$Y/\sqrt3$. The Cartesian return spends five operations per entry.
This counts the represented real arithmetic, excluding compensation
instructions, redundant additions into zero and address computations.

Each real leaf has $k^2$ dot products, each with $k$ products and $k-1$
additions. Therefore
$$
 R=Bk^3,\qquad L=Ak^2+Bk^2(k-1),\qquad L+R=k^2[A+B(2k-1)].
$$
The [count checker](stream_count.py) derives the following constants
from the packed arrays used in the benchmark.

| Outer and inner | $A$ | $B$ |
|---|---:|---:|
| LITA and LITA | 8,303,856,368 | 603,217,200 |
| Free and pinned | 6,626,481,854 | 603,472,440 |
| Pinned and pinned | 6,647,492,396 | 603,217,200 |

**At equal product count**, using both transformed pinned maps
saves $1,656,363,972k^2$ real linear operations for every positive integer
$k$. The percentage of the total eventually decreases because leaf
products grow cubically. For the free and pinned pair the total saving
relative to the LITA implementation is
$$
 k^2[1,677,374,514-255,240(2k-1)].
$$
For this pair of fixed schedules the saving is positive exactly
when $1\le k\le3286$. The fraction saved decreases with $k$ in
that range, since the bracket decreases while the control price per
$k^2$ increases. It is at least **9.64%** for all multiples of 1,024
from 1,024 through 8,192 and **6.18%** through 16,384.
These statements concern ideal scalar arithmetic on these factorizations.
They give no timing bound for untested sizes.

At order 4,096 the control uses 161,816,127,488 linear operations and
38,605,900,800 variable products. The free and pinned pair uses
134,990,386,784 and 38,622,236,160 respectively. This is **13.38% less
total arithmetic** with **0.0423% more variable products**.
The difference in product count is exactly six extra outer terms
times the inner 14,180 terms, three projections and $4^3$ products.

### Relation to the earlier 18.88% figure

The [earlier table](polynomial-prices.md) minimizes variable products
under a cap on total arithmetic against the recorded 179-step
reference. Its mixed circuit uses 37,300,401,840 products. The
[section experiments](fused-sections.md) favored plain products on
whole tiles. The full run uses those plain leaves and fuses their
last sparse input maps with the products. It streams three real
projections through complete sparse factorizations, including
repeated input projections. It uses neither the mixed scalar gates,
the 14-round collision schedule nor the cross-axis postponement
of the gate-count proof. Consequently the old 18.88% increase in
linear work does not describe the measured program. The end-to-end
speed of that exact minimum-product schedule remains open.

## How to reproduce

The [streaming driver](stream_gemm.py) for the [Metal implementation](stream_gemm.metal) streams at most 128
outer terms at a time. For each projection it applies the outer input
maps, expands a chunk, evaluates the inner tensor and its transpose,
then immediately adds the chunk to the active rows of the outer
transpose. A row's first update initializes it. One thread owns a
destination at each position, and the GPU queue serializes consecutive
updates. This avoids the full array of $r_o\cdot1024k^2$ intermediate
values. The largest combined allocation of the shared Metal buffers
was 1,128 MiB rounded up, including coefficient tables. This measure
excludes host memory, compilation, file mappings and driver overhead.

Both implementations operate on complex64 inputs and outputs. Real
intermediate values use a high and low float with explicit fused
residuals. The final projection stores $P-Q$ and $P$ rounded to FP32
before combining with the last real result. Safe Metal math is
enabled. This is a numerical test, with no uniform stability
guarantee. Seeded real and imaginary entries are independent standard
normal samples. The CPU oracle uses complex128 matrix products in
panels with the full contracted dimension, and never contributes to
the reported GPU or native wall times. The relative Frobenius
acceptance threshold is $2\times10^{-4}$.

Each method gets one warmup with its output initialized to NaNs.
The [native runner](native_runner.mm) records GPU time from the first
command buffer start through the last completion, including gaps.
Native wall time includes command encoding, submission and waiting.
The clocks exclude allocation, compilation, coefficient construction,
host transfers, data generation and the accuracy check. All transforms,
projections, block products and output reconstruction are inside both
clocks. Each adjacent pair of timed rounds runs in reverse order.
All raw measurements, operand hashes, source hashes, map hashes and
plan digests are in the linked receipts.

With macOS, Metal, the command line tools and NumPy, use a fresh output
directory. Obtain the pinned [generator](https://raw.githubusercontent.com/khoruzhii/lita/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py)
and [expanded scheme](https://raw.githubusercontent.com/khoruzhii/lita/1486ce42b393f689f509ecd79717f8bc98a9d57b/schemes/32x32x32_r14180.npz).
The [control builder](stream_control.py) checks both source hashes,
all 8,607,816 rational entries and the seven packed arrays. The
[map checks](stream_maps.py) cover the forward tapes, test transpose
and a complete side-32 product for each transformed map.

~~~sh
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
results=$(mktemp -d)
python3 -B stream_control.py /path/to/scheme.npz --generator /path/to/lita.py --save "$results/maps.npz"
python3 -B stream_maps.py
for n in 2048 3072 4096
do
    python3 -B stream_gemm.py --size "$n" --rounds 6 --packed "$results/maps.npz" --output "$results/$n.json"
done
python3 -B stream_equal.py --packed "$results/maps.npz" --output "$results/repeat.json"
python3 -B stream_count.py --packed "$results/maps.npz" stream-2048.json stream-3072.json stream-4096.json stream-equal-4096.json
~~~

The last command checks the archived measurements without issuing GPU
work. It reconstructs both input hashes, the plan and the sparse data
for each test. To inspect a new run, supply its JSON paths instead.
