# A balanced 336-product kernel against standard Strassen

The [six-method follow-up](six-way.md) adds two fresh inputs at
eight sizes, direct MPS and a lower-addition binary control. The
[proof paper](../manuscript/balanced-products.pdf) supplies the exact
410-gate circuit and proves the equality cases for the orbit minimum.
This page preserves the earlier four-method and screening protocols.

For real FP32 products at order **8,192**, the balanced formula won
**27 of 32** paired GPU rounds on an Apple M5. The median of the
within-round time reductions was **2.25%**. Relative Frobenius error
was **29% lower** on both input pairs. The timing evidence is weaker
at 6,144 and inconclusive at 4,096. The [larger arithmetic savings
against recursive Strassen trees](strassen-bound.md) use different
circuits.

The construction keeps one standard seven-product outer split and
replaces the next two splits by the [Lille order-four
tensor](https://fmm.univ-lille.fr/4x4x4.html) with a change of basis
on all three slots. The available 48-product identity is the source
of the rank saving. The basis change minimizes a mean-square error
coefficient on its real change-of-basis orbit. A second version uses
the manuscript's [three translated points](translated-differences.md)
on the outer digit. It is more accurate and generally slower.

## Whole native GPU products

Each row uses the same matrices, memory pool, resident FP32 interface,
MPS arithmetic options, native queue and timing boundaries for every
method. All columns give median GPU milliseconds including input maps,
products and reconstruction. **S2** and **S3** are two and three
levels of standard Strassen. **G** uses the balanced 48-term inner
formula. **QG** changes the outer digit of G to the equilateral
three-point formula. All three depth-three methods use seven batches
at the same leaf side. Their batch lengths are 49, 48 and 48.

| Order and input | S2 | S3 | G | QG | G vs S3 time saved | G wins |
|---:|---:|---:|---:|---:|---:|---:|
| [4,096 A](balanced-4096.json) | 76.99 | 75.07 | 72.37 | 76.12 | 3.59% | 8/16 |
| [4,096 B](balanced-repeat-4096.json) | 74.68 | 72.84 | 72.70 | 77.02 | 0.19% | 7/16 |
| [6,144 A](balanced-6144.json) | 257.40 | 237.39 | 235.62 | 240.29 | 0.75% | 14/16 |
| [6,144 B](balanced-repeat-6144.json) | 262.64 | 239.50 | 238.85 | 247.24 | 0.27% | 9/16 |
| [8,192 A](balanced-8192.json) | 590.86 | 534.48 | 524.91 | 540.75 | 1.79% | 14/16 |
| [8,192 B](balanced-repeat-8192.json) | 596.25 | 546.09 | 536.07 | 549.86 | 1.84% | 13/16 |

The percentage in each row is one minus the ratio of the two medians.
The next table pools individual paired ratios across the two inputs,
giving each round equal weight. Positive numbers favor G.

| Order | Median paired GPU time saved | G wins vs S3 | G error reduction | QG error reduction |
|---:|---:|---:|---:|---:|
| 4,096 | −0.63% | 15/32 | 28.84–28.88% | 40.67–40.69% |
| 6,144 | 1.18% | 23/32 | 29.04–29.05% | 40.84–40.87% |
| 8,192 | 2.25% | 27/32 | 29.03–29.04% | 40.82–40.86% |

Error ranges enclose the two measured reductions, rounded outwards.
At 8,192 on A the relative errors in units of $10^{-6}$ were 3.246
for S2, 4.598 for S3, 3.263 for G and 2.720 for QG. Native wall medians
from submission through completion for S3 and G were 542.72 and
534.10 ms on A, and 549.66 and 539.91 ms on B. At 4,096 both wall
medians favored S3. Repetitions on one device share thermal and
scheduling conditions. The win counts describe the observed runs.
They do not give 32 independent tests of general performance.

### Initial comparison and choice of controls

The initial screen used another input and eight rounds. The two
standard S3 implementations have identical output hashes at each
order. One specializes offsets in the shader. The other reads them
as uniform parameters, matching the new inner maps in this screen.
The four-level test streams two outer digits, with a larger number
of separate packs and scatters.

| Order | S2 fixed | S3 fixed | S3 parameterized | S4 parameterized | Original 48 inside | Balanced 48 inside | Two equilateral digits inside |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [4,096](duel-4096.json) | 70.54 | 67.02 | 68.69 | 87.57 | 66.23 | 68.91 | 68.04 |
| [6,144](duel-6144.json) | 241.26 | 225.96 | 220.14 | 264.62 | 220.94 | 221.68 | 226.12 |
| [8,192](duel-8192.json) | 543.95 | 491.98 | 499.43 | 549.14 | 491.08 | 488.38 | 493.74 |

The last three columns use one standard outer digit and parameterized
offsets. An eighth method with two standard and two equilateral digits
is in each receipt. The initial G did not consistently win. For the
longer comparison we specialized offsets on both sides, retained S2 and
S3 and measured two fresh input pairs. No time ratio crosses runs.
The scope is the tested schedules on this device. The experiment does
not resolve performance against every Strassen implementation.

## Exact count at the timed leaf size

Put $n=8m$. One real product at a leaf costs $m^2(2m-1)$. Standard
Strassen pays $18(4^2+4\cdot7+7^2)=1674$ linear operations per leaf
position in addition to the products. Two standard levels use
$18(4+7)=198$. The balanced inner maps cost 410, split into 116, 118
and 144 forward gates and 32 additional sums in the test transpose.
The outer split uses $18\cdot16$ more. The [specialized generator](balanced_duel.py)
counts every nonunit scale and sum, treating signs and copies as free.

| Circuit | Leaf products | Linear maps per position | Full real operations |
|---|---:|---:|---:|
| S3 | 343 | 1,674 | $(686m+1331)m^2$ |
| G | 336 | 3,158 | $(672m+2822)m^2$ |
| QG | 336 | 4,022 | $(672m+3686)m^2$ |

G saves $(14m-1491)m^2$ total operations and $7m^3$ variable products.
The saving in linear operations including dot additions is
$(7m-1491)m^2$. Thus G reduces both counts for every $m\ge214$.
The variable-product reduction is exactly $1/49$. At order 8,192
the total drops from 737,982,545,920 to 724,513,587,200, a reduction
of 1.83%. These formulas count the represented arithmetic. The MPS
implementation controls its own instruction selection.

## Why the balanced basis minimizes the error coefficient

Start with the signed factors of the [241-gate circuit](four-reuse.md)
for the pinned Lille identity. Let $F_{si}$ be the $4\times4$ coefficient
matrix for term $i$ in trace slot $s$ modulo three. Its pairing with
$X_s$ is $\operatorname{tr}(F_{si}^{T}X_s)$. Replace the coefficients
simultaneously by
$$
 M_{si}=P_s^{-1} F_{si} P_{s+1}
$$
with
$$
 P_0=\begin{pmatrix}0&0&-1&0\\1&-1&1&1\\-1&1&1&1\\0&2&0&0\end{pmatrix},
 \quad
 P_1=\begin{pmatrix}0&0&1&1\\0&2&0&2\\0&0&-1&1\\1&0&1&0\end{pmatrix},
 \quad
 P_2=\begin{pmatrix}0&0&1&1\\0&1&0&1\\0&0&-1&1\\1&0&-1&0\end{pmatrix}.
$$
The corresponding input substitutions $P_s^{-T}X_s P_{s+1}^T$
cancel around the trace. Reusing proportional sums and [rescaling
each triple with product one](four-maps.md) leave the tensor unchanged.
The three basis choices are linked at the vertices of the trace
triangle. The test slot is transposed back to the physical output.

Define $w_i=\prod_s\|M_{si}\|_F^2$ and $J=\sum_i w_i$ as in the
[product perturbation model](product-errors.md#mean-square-error-at-any-depth).
Here $J$ multiplies under tensor products. The [exact certificate](balance48.py)
checks the 4,096 coefficients and obtains 32 weights of 8 and 16 of 16.
Thus $J=512$. For the original signed maps it was $32405/8$.
For two standard Strassen digits it is $32^2=1024$.

For each of the three slots the certificate also verifies
$$
 \sum_i w_i\frac{M_{si}M_{si}^T}{\|M_{si}\|_F^2}
 =\sum_i w_i\frac{M_{si}^T M_{si}}{\|M_{si}\|_F^2}
 =128 I_4 .
$$
This proves optimality on the real $\mathrm{GL}(4)^3$ orbit as follows.
Write any further basis change in polar form $e^{H_s}O_s$ with $H_s$
symmetric and $O_s$ orthogonal. The outer orthogonal matrices disappear
from every Frobenius norm. Interpolate by
$e^{-tH_s}M_{si}e^{tH_{s+1}}$. In eigenbases of the $H_s$, a squared
norm is a sum of exponentials of linear functions of $t$ with
nonnegative coefficients. The same holds for their products and sum
$J(t)$, hence $J$ is convex in $t$. Differentiating at zero pairs each
$2H_s$ with the preceding right Gram minus the current left Gram.
All differences vanish by the displayed equalities. Thus $J(1)\ge J(0)$.
Termwise rescalings of product one preserve $w_i$. This argument
leaves other rank-48 decompositions outside the orbit open.

## What the three-point torsor changes

For QG choose the three-point translation orbit in the
[translated differences identity](translated-differences.md). On its
zero-sum subspace take $q_i=\sqrt{2/3}(\cos(2\pi i/3),\sin(2\pi i/3))^T$
and $\lambda_i=q_i^T$. The six forms are
$D_{ij}(A)=\lambda_i A(q_j-q_i)$ for $i\ne j$.
Each ordered triple of distinct points contributes
$D_{ij}(A)D_{jk}(B)D_{ki}(C)$ to the trace, and one additional term
uses the three traces. The [encoder and transpose](orbit_maps.py)
evaluate these forms in a common frame. The order-two identity is
also a member of the Strassen change-of-basis family.

The trace term contributes $2^3$ to $J$. Each directed difference
has squared norm $\|q_i\|^2\|q_j-q_i\|^2=4/3$. The outer digit gives
$8+6(4/3)^3=200/9$. Under independent centered product perturbations
with equal variance and isotropic inputs, the RMS error ratios to S3
at the same leaf size are
$$
 \sqrt{\frac{32\cdot512}{32^3}}=\frac1{\sqrt2}\quad\text{for G},
 \qquad
 \sqrt{\frac{(200/9)\cdot512}{32^3}}=\frac5{6\sqrt2}\quad\text{for QG}.
$$
These predict 29.29% and 41.07% reductions. The full device computation
also rounds the linear maps and accumulations. The model gives no
worst-case FP32 bound. The additional outer coordinate change helped
accuracy while costing time.

## Verification and repetition

All device methods use the [same native runner](native_runner.mm)
and default-precision FP32 MPS calls. Timed intervals include every
pack, batched product and scatter for one resident input pair.
Generation, compilation, I/O and verification are outside the timer.
The first warmup starts with NaNs in the output. A panelwise FP64
product checks all entries. All nine records passed the common
relative Frobenius tolerance $2\times10^{-4}$. The peak shared
buffer allocation is 1,356 MiB at 8,192. The order design balances
both positions and ordered neighbors within rounds.

The [record checker](check_rank_duel.py) regenerates the inputs,
coefficients, shaders and plans, checks the source and input hashes,
and recomputes timing summaries. The initial 4,096 screen used the
name orbit_bench.py for the new driver before it was renamed to
rank_duel.py. The checker reconstructs those original bytes. The
pre-existing small-matrix driver is unchanged. The saved errors
refer to the first warmup. Reproducing them requires another native run.

Use a local copy of the [pinned Lille Maple file](https://fmm.univ-lille.fr/4x4x4_tensor.mpl.bz2).
The [catalogue reader](catalogue.py) requires its exact SHA-256.
Run one command at a time, with LILLE set to that file's path.

~~~sh
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python3 -B check_rank_duel.py --source "$LILLE"
results=$(mktemp -d)
for n in 4096 6144 8192
do
  python3 -B rank_duel.py --source "$LILLE" --size "$n" \
    --labels fixed2 fixed3 ss3 ss4 qq3 qq4 l3 g3 --output "$results/duel-$n.json"
  for seed in 628147 904711
  do
    python3 -B balanced_duel.py --source "$LILLE" --size "$n" \
      --labels fixed2 fixed3 g3 qg3 --cycles 4 --seed "$seed" \
      --output "$results/balanced-$seed-$n.json"
  done
done
~~~
