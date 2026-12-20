# Fusing the complex order-4,096 circuit in Metal

The fast combination on this Apple M5 was **two passes for the triangle
sums and one work item per ordinary 4×4 output on the signed paths**.
At 32 triangle sections, fusing the sums with the products cut median
GPU time by 29.94% against a version that materializes the sums. Both
versions do the same arithmetic. For the signed paths, using fewer real
products made the best measured implementation slower.

These are tests of two parts of the [order-4,096 circuit](polynomial-prices.md).
They start from resident encoded blocks and finish at their local output
wires. The [complete GEMM comparison with LITA](stream-gemm.md)
uses ordinary leaves with the two transformed tensor maps and streams
the three projections separately. Timing this exact mixed circuit and
comparing either schedule with a library GEMM remain open.

## Matched measurements

Each triangle section contains 4,480 complex 4×4 products. Each row
below uses one set of inputs and identical final output layouts for all
four methods. Times are medians in milliseconds over 24 interleaved rounds.

| Sections | Clock | Staged | Fused inputs | One cycle per thread | 14 rounds in one kernel |
|---:|:---|---:|---:|---:|---:|
| 16 | GPU | 0.847 | **0.623** | 0.643 | 1.279 |
| 16 | Native wall | 1.359 | 1.192 | **1.157** | 1.749 |
| 32 | GPU | 1.671 | **1.171** | 1.331 | 2.982 |
| 32 | Native wall | 2.463 | **1.877** | 2.078 | 3.705 |

The staged kernel forms only the differences that need assembly. Both
it and the fused version read the pure terms directly. The fused version
saves 26.44% and 29.94% of median GPU time respectively. It wins 22/24
and 24/24 GPU comparisons against staged, and 18/24 and 20/24 wall
comparisons. Keeping everything inside one threadgroup gave the smallest
global traffic count but the longest elapsed time.

For the second test each group has one or two signed path indices.
All three rotations per index occur equally often. A 16-lane group can
cooperate on the output positions. Alternatively a single work item can
own all 16 entries of an output. We ran plain and mixed products with
each layout, on the same packed input bytes.

| Path indices | Groups | Clock | 16 lanes plain | 16 lanes mixed | Whole tile plain | Whole tile mixed |
|---:|---:|:---|---:|---:|---:|---:|
| 1 | 36,864 | GPU | 1.239 | 1.436 | **0.872** | 1.245 |
| 1 | 36,864 | Native wall | 2.013 | 2.363 | **1.602** | 1.941 |
| 2 | 18,432 | GPU | 6.702 | 5.702 | **1.043** | 1.169 |
| 2 | 18,432 | Native wall | 7.475 | 6.531 | **1.358** | 1.583 |

With two indices the mixed identity wins within the 16-lane layout.
A stronger plain implementation changes the decision. With whole tiles,
mixed products cost 42.74% more GPU time for one path and 12.07% more
for two, comparing medians. The plain version wins 24/24 and 23/24
rounds. The two-index times drifted considerably. Taking the median of
the 24 within-round mixed/plain ratios gives a 24.39% penalty there.
In the earlier [whole-tile run](path-tiles.json) the two-index penalty
was 42.41%. The direction of the result is more reliable than its size.

[Balanced run, errors and hashes](joint-kernels.json) ·
[Runner](native_runner.mm) · [Protocol](joint_kernels.py) ·
[Arithmetic and receipt checks](kernel_accounting.py)

## Where the extra 18.88% goes

Let $L$ count real additions, subtractions and nonunit fixed scales.
Let $R$ count products of input-dependent reals. Count an FMA as two.
The reference is the [recorded equal-price minimum](selected-pairs.tsv)
of the 179-step control. The two-axis plan uses a pinned first map
and a free second map, each of side 32, with real leaves of side four.

| Whole circuit | $L$ | $R$ | Reduction in $R$ | Reduction in $L+R$ |
|---|---:|---:|---:|---:|
| Equal-price reference | 72,811,893,696 | 52,294,932,480 | — | — |
| Two axes with plain leaves | 82,998,998,848 | 38,622,236,160 | 26.15% | 2.79% |
| Same axes with selected mixed leaves | 86,555,355,736 | 37,300,401,840 | 28.67% | 1.00% |

The reference count can be realized by the order-32 step with four
binary axes and side-eight leaves. A group of $T$ terms with $M$
directions per slot and side $v$ uses $R_g=3Tv^3$ real products. The
two input projections cost $2Mv^2$, the signed dot reductions cost
$3Tv^3-3Mv^2$ and the return to two output coordinates costs $2Mv^2$.
Thus plain local work is $L_g=R_g+Mv^2$. Across the reference the
number of directions is $7^4(14180-717)$. Across the two axes it is
$(14180-717)(14186-720)$.

| Source of the change | Change in $L$ |
|---|---:|
| Outer maps, external conversion and return | +23,027,895,776 |
| Plain local work at the new tile size | −12,840,790,624 |
| Mixed gates on 3,132,939 single paths | +2,230,652,568 |
| Mixed gates on 516,240 double paths | +1,325,704,320 |
| Total | +13,743,462,040 |

The mixed counts use [polarization and vector returns](polynomial-prices.md#polarization-on-a-family-of-signed-paths).
For $k=1,2$ take $T=4^k$ and $M=3^k$. The respective local bills
$(L_g,R_g)$ go from $(816,768)$ to $(1528,528)$ and from $(3216,3072)$
to $(5784,1968)$. These are algebraic counts for the shared circuit.
A GPU may evaluate a repeated expression on multiple lanes. In particular
the 16-lane shader repeats some vector sums, and the whole-tile shader
recomputes projections and accumulates the corrections for each test.
No elapsed-time estimate follows by assigning a time to a gate.

## Fusing delayed triangle sums

Fix one isolated term of the second axis. The ordinary vertices of
the first axis have 16 labels. A section takes one family of
[delayed triangles](polynomial-prices.md#reconstruct-mixed-triangles-after-the-second-map)
over these labels. Write $P$ for its pure cycle and $D,F$ for the two
edge tables in each slot. In the first family these are the pure
$a$ cycle and the pair $(A,B)$. In the second they are the pure $f$
cycle and $(E,C)$, with an overall negative test sign.

For a directed cycle with edges $e_0,e_1,e_2$ in order, write
$D_j=D(e_j)$ and $F_j=F(e_j)$, taking subscripts modulo three. The
test direction $D_j+F_{j+1}-P$ receives
$$
 M_j=(D^x_{j-1}+F^x_j-P^x)(D^y_{j+1}+F^y_{j-1}-P^y).
$$
Indeed, if the test starts at $ki$, the left input starts at $jk$
and the right at $ij$. These are ordered matrix products. The pure
direction receives $H=P^xP^y$. Expanding the linear test gives the
transpose without atomics. Return $H-M_0-M_1-M_2$ on $P$. Add $M_j$
to $D_j$ and $M_{j-1}$ to $F_j$ for each incident triangle. Apply the
family sign to all outputs. Other users of these wires merge later.

For each product the [three-point coordinates](eisenstein.md) give
$(ac-bd,ac-(a-b)(c-d))$. Compute $ac$ once, then initialize both
accumulators with it. The [shader](triangle_sections.metal) issues the
two subtractions as signed FMA chains. No third matrix of channel
results needs to be written. All four schedules share this tile code.

### A translation schedule and a traffic bound

Identify the vertices with a torsor for the additive group
$(\mathbb Z/2)^4$. Choosing an origin labels its points by four bits.
Each edge $a\to b$ has the nonzero difference $p=a\oplus b$.
A directed triangle has successive differences $p,q,r=p\oplus q$.
Translation preserves all three. Each unordered set of differences
occurs in two cyclic orders and each such order has 16 translates.
There are $15\cdot14/6=35$ unordered sets, giving $P_0=1120$ cycles
and $E_0=240$ directed edges.

The [schedule generator](triangle_sections.py) partitions the 35 sets
into seven classes. Each class partitions the 15 nonzero differences
into five triples. Its finite search and verification need no geometric
existence assumption. Use each class in both cyclic orders. In a round,
a directed edge selects its unique difference triple, its position
there and the unique translation taking its starting vertex to the
requested label. Thus it receives one contribution to each of its two
edge sums. All 14 possible third vertices occur once. Fourteen rounds
are minimal under the restriction of one contribution per edge per
round. This argument optimizes collisions only.

The fused kernel uses those routes in a second gather pass. The
single-dispatch schedule uses 240 active edge threads and 30,720 bytes
of threadgroup scratch, with two barriers per round. Count one logical
access for a 128-byte encoded tile. Exclude route metadata, threadgroup
scratch, hardware caching and register spills.

| Implementation | Global tile reads per section | Global tile writes per section |
|---|---:|---:|
| [Staged differences](triangle_staged.metal) | 40,320 | 12,800 |
| Fused inputs | 33,600 | 6,080 |
| One cycle per thread | 22,400 | 4,960 |
| Single dispatch, 14 rounds | 22,400 | 1,600 |

Both leading schedules use six input tiles for each of $3P_0$ mixed
products and two for each pure product. The gather reads $4P_0$ for
the pure outputs and $6P_0$ for the two edge sums. The first pass
writes $4P_0$ and the gather writes $P_0+2E_0$. Staging additionally
writes and reads two inputs per mixed product. Fusion therefore removes
$12P_0$ accesses per section, **25.30%** of the staged count or
**52.5 MiB per batch of 32**. This is a source-level count. It is
independent of the device timing.

### How much of the 4,096 circuit has this form?

Each section has $4P_0$ tile products, $3P_0$ reconstructed pairs of
inputs and $P_0+2E_0$ output tiles. Its local linear count is
$$
 4P_0\cdot208 + 3P_0\cdot128 + 32(3P_0+2E_0\cdot13)
 =1,669,120.
$$
Its product count is $4P_0\cdot192=860,160$. There are two families
per isolate of the second map, hence $2(14186-4\cdot720)=22,612$
sections. They account for 46.18% of the proposed mixed circuit's
$L+R$. They are disjoint from the selected signed paths, because
each of their two factors is isolated. Together the two kernel families
address 54.61% of that circuit's ideal arithmetic. **These fractions
measure the algebra represented by the kernels.** The timing trials
use batches of independent local inputs. They do not run all 22,612
sections, time the other maps, or determine a fraction of GEMM time.

## Verification and reproduction

The [16-lane](path_sections.py) and [whole-tile](path_tiles.metal)
implementations use the same packed operands and output order.
For each path digit, two adjacent terms share a wire in each slot.
The mixed gates keep both operand signs in their cross term and use
the test sign for the row and column corrections. The [independent
reference](path_oracle.py) reads the signs from the ordinary path
tape and uses four FP64 matrix products per term. The triangle
reference loops over all ordered triples of distinct labels directly.
No XOR routing table is used to select the edges in that loop.

The native runner uses one serial Metal queue with safe FP32 math.
The command buffer spans all dispatches for a method. The wall clock
also includes encoding, submission and waiting. Data generation,
compilation, workspace allocation, initial packing and validation are
outside both clocks. The first warmup starts with NaNs in the output
and every returned entry from it is checked. There are six warmups per
method for the normal inputs. All 24 permutations of the four methods
occur once, with adjacent rounds in reverse order. The largest combined
allocation of Metal buffers was 62.51 MiB rounded up. No 4,096-square
workspace is needed for these tests.

All integer fixtures agree exactly in value. One single-path entry
had opposite signs of zero across variants. Triangle outputs were
bitwise identical for each data set. The largest relative Frobenius
errors on the normal inputs were $1.01\times10^{-7}$ for triangles
and $1.30\times10^{-7}$ for paths, below the $2\times10^{-6}$ local
threshold. The behavior of the full sequence of transforms at FP32
is unknown.

Run the first command for the accounting and archived measurements.
The last command reproduces the interleaved tests on a Mac with Metal,
the command line tools and the NumPy version in the receipt. Choose a
fresh output path.

~~~sh
python3 -B -S kernel_accounting.py
python3 -B path_oracle.py
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B joint_kernels.py --output rerun.json
~~~

The first [triangle](triangle-sections.json) and [16-lane](path-sections.json)
experiments supplied the fixtures. The balanced run above includes the
stronger staged control and all four path alternatives.
