# Six cyclic torsors on Metal

This experiment used explicit shuffles in the 8×8 dot products. The [follow-up](cycle-trials.md) gives both methods hardware matrix instructions and tests a separate paired construction with large MPS leaves.

At **8,192** the cycle used **24.87% fewer scalar operations** and took **27.95% less GPU time** than a full-depth Strassen implementation using the same 8×8 multiplication routine. It won all 12 paired rounds. **Three-level Strassen with 1,024×1,024 MPS leaves was fastest** at that order. In paired comparisons the cycle took 6.03 times as long as three-level Strassen and 3.76 times as long as direct MPS.

## Same 8×8 leaf, complete real FP32 products on one Apple M5

Each row compares the two executed schedules. A positive percentage means the cycle saved work or time. The timing percentages are medians of $1-t_{\rm cycle}/t_{\rm standard}$ within rounds. The millisecond columns are separate medians, so dividing them can give a different percentage.

| Order | Standard operations | Cycle operations | Operations saved | Standard GPU ms | Cycle GPU ms | GPU time saved | Wall time saved | GPU wins |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 7,722,726,720 | 7,526,792,256 | 2.54% | 59.14 | 55.25 | 6.20% | 8.72% | 11/12 |
| 4,096 | 54,134,584,512 | 41,327,617,856 | 23.66% | 613.92 | 493.72 | 17.56% | 18.15% | 12/12 |
| 8,192 | 379,244,081,472 | 284,939,564,096 | 24.87% | 4,163.12 | 2,992.20 | **27.95%** | 27.88% | 12/12 |

For the three input pairs at 8,192 the four-round median GPU savings were **28.63%, 27.75% and 28.76%**. Individual rounds ranged from **20.71% to 32.12%**. The 24% threshold holds for the median at this size. It does not hold in every round or at every size. The [24.17% theorem](strassen-bound.md) concerns arithmetic for the pruned family at every order from 8,192. It supplies no timing bound.

## Practical alternatives in those same rounds

| Order | Cycle GPU ms | S3 GPU ms | Direct MPS GPU ms | Cycle / S3 time | Cycle / direct time |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 55.25 | 8.24 | 5.45 | 6.99× | 9.59× |
| 4,096 | 493.72 | 69.53 | 73.55 | 7.09× | 6.53× |
| 8,192 | 2,992.20 | 497.28 | 816.12 | 6.03× | 3.76× |

The ratios are medians of paired times. The cycle lost every round to both larger-leaf alternatives. A deep Strassen tree minimizes the [specified scalar bill](strassen-bound.md) at 8,192. The shallower tree uses 343 large MPS products instead of 282,475,249 small products. The cycle uses 223,789,027 small products. The observed timings include data movement and kernel scheduling. They do not isolate which cost dominates.

| Order | Cycle max relative error | Standard max | S3 max | Direct MPS max |
|---:|---:|---:|---:|---:|
| 2,048 | 1.025e−5 | 1.722e−5 | 2.327e−6 | 8.112e−7 |
| 4,096 | 1.294e−5 | 3.417e−5 | 3.266e−6 | 1.146e−6 |
| 8,192 | 2.134e−5 | 6.839e−5 | 4.600e−6 | 1.621e−6 |

Maxima are over three full relative Frobenius errors per method and order. The cycle was more accurate than the deep Strassen control in these checks. Both larger-leaf alternatives were more accurate still.

## What ran

The [six-torsor tensor](cycle-eight.md) multiplies two arbitrary dense real matrices. At 8,192 each index has an exterior bit, a block bit, two base-16 digits and a final index of length eight. The exterior bit gives the shared binary sums in [Section 8](../manuscript/balanced-products.pdf). Moving this bit to the outside is a simultaneous choice of row, inner and column indexing. Each point still performs its seven products **after** grid expansion. Every product uses the same Metal `dot8` routine as the deep Strassen control.

The [Metal generator](cycle_metal.py) applies the following steps.

1. Prepare the four components $a,d,u,v$ of each input. The pivot of each digit occupies the last of $t+1$ entries. Its other entries are signed copies. This omits the structural zero of the slot. Each thread handles a complete fibre for an axis pass.
2. The two stars of a slot each combine four signed leaves sharing an omitted label. For a point to survive, every slot $s$ must see at most one label equal to $s$ in its own pair and at most one among the other four. The shader skips all products at dead points.
3. Keep $p_0,\ldots,p_3$ fixed within a threadgroup. At round $r$, row $x=p_4$ visits column $y=p_5=(x+r)\bmod m$ where $m=t+2$. Every column has exactly one writer in a round. Since $m$ is even, the full parity sign equals $(-1)^{p_0+p_1+p_2+p_3+r}$. Each SIMD group uses two four-term FP32 dot products per entry, then adds their results. For the binary step, if $P_i$ are the seven products in the paper, compute $H=P_1-P_2-P_5$ and return $(H+P_7,H+P_6,P_2+P_4,P_3+P_5)$ before applying the parity sign.
4. Accumulate the signed products along the row in registers and along the column in threadgroup memory. A barrier separates rounds. This avoids storing a full array of point products, which alone would occupy 32.44 GiB at 8,192. Sum over the remaining omitted labels, transpose the four digit maps in reverse order and undo the exterior test map. Its row-major output is $(a+u,v,u,d+v)$.

At 4,096 the same digit length uses one product per point with no binary step. At 2,048 the binary step uses $t=8$. The executable accepts powers of two from 128 through 8,192.

## Pricing the implementation

Let $d=t+1$, $k$ be 8 or 16, $R$ be the live point count and $b$ the number of strips along $p_0$. When the second omission is $p_1$, pairs of adjacent $p_1$ values are summed before accumulation. The star omitting $p_0$ is regenerated once per strip. At 8,192 three strips of six rows limit the entire shared Metal buffer pool, including the controls, to 2,945.52 MiB rounded up. The working set also includes runtime allocations outside the pool.

These are scalar operations as written, including additions into zero accumulators. A sign or copy is free, an FMA costs two. Loop, address, branch, shuffle and memory instructions are outside the arithmetic model. The source count is distinct from a hardware instruction counter.

| Map | Additions per tile component |
|---|---:|
| Two forward axis transforms and the adjoint | $4(3t-2)(d^4-t^4)$ |
| Four stars, one formed $b$ times | $3(3+b)m^5$ |
| Combine both input stars at live points | $2R$ |
| Two first projections, including zeros | $2(m-1)m^5$ |
| Eight second projections including accumulation | $8md^4$ |

Multiply the sum by $k^2$. A fibre on the forward pass takes $t-1$ additions and the transpose takes $t$. For the last line, each code visits $d^4$ destinations and charges one addition per term of the remaining $m$-term sum including the write into its accumulator. The same charge holds for a succession of two-term partial sums. Add 960 per classical $8\times8$ product, including the final add combining the two dot chains. With the binary digit there are seven products per live point, plus $12\cdot64R$ internal binary operations and $6(n/2)^2$ exterior ones.

At 8,192 both the pruned construction and the kernel perform 223,789,027 classical products of order eight. The kernel adds 8,209,088,000 scalar operations over the pruned bill. Of these, 2,902,376,448 come from the two extra passes over one star. Padded sums and accumulator updates account for the rest. The [standard control](cycle_control.py) streams its outer levels and fuses its last two levels into one shader, keeping the 49 products there off the device buffer interface. Its bill is $64[15\cdot7^{10}+6(7^{10}-4^{10})]$. Both counts include all maps.

## Protocol and reproduction

The [driver](cycle_gpu.py) uses the existing [native runner](native_runner.mm) for all four methods. Metal fast math and the MPS reduced precision option are off. All operands are real FP32, resident before timing. Each call starts with ordinary row-major inputs and ends with an ordinary row-major result. No transform is amortized across calls. The GPU interval spans the first command buffer's start through the last one's end, including gaps. Wall time includes command encoding, submission and waiting. Compilation, input generation, file I/O and reference checks are outside both clocks.

Each order uses three independent Gaussian input pairs with seeds $n+138927$, $n+381719$ and $n+573047$. After one warmup per method, four rounds per input balance each method across the four positions and each ordered pair of distinct neighbors once. All calls run serially on the same machine, using one queue and a shared allocation pool per input. The deeper Strassen and cycle methods use a common dot routine, with different surrounding kernels and different fusion decisions. S3 uses the existing three-level Strassen implementation with batched MPS leaves. Direct MPS gets the entire matrix. Comparisons across these four methods use identical inputs and precision.

The runner fills the destination with NaNs before each method's warmup. The [panel check](rank_duel.py) compares **every entry of the first warmup** against an FP64 product and enforces relative Frobenius error below $2\times10^{-4}$. Timed repetitions reuse the same plan. Only the warmup output is archived by digest. Separate ternary integer fixtures at 128, 256 and 512 required exact equality for all methods. Three independent inputs and repeated rounds on one laptop provide descriptive timings. They give no universal performance or forward error guarantee.

Use macOS with Metal, MPS, clang++, Python and NumPy. In a fresh output directory, reproduce the records from `matrix-multiplication/` with the following commands. The driver checks memory pressure before every run and refuses to overwrite records.

~~~sh
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
mkdir -p fresh
for n in 128 256 512; do
  seed=$((n+138927))
  python3 -B cycle_gpu.py --integer --size "$n" --seed "$seed" --output "fresh/$n-$seed.json"
done
for n in 2048 4096 8192; do
  for offset in 138927 381719 573047; do
    seed=$((n+offset))
    python3 -B cycle_gpu.py --size "$n" --seed "$seed" --output "fresh/$n-$seed.json"
  done
done
~~~

To check the committed [raw records](cycle-gpu/) and [table](cycle-gpu/summary.csv) without GPU execution, run the following commands. The checker regenerates the plans, Metal sources and input hashes, validates the saved error and timing records, checks the liveness rule against the omission edges, and counts the dispatched map operations. The [control checker](check_cycle_control.py) reads the straight-line Strassen expressions and stream modes. Repeating the output comparison requires the native run.

~~~sh
python3 -B check_cycle_gpu.py | diff -u cycle-gpu/summary.csv -
python3 -B -S check_cycle_control.py
~~~
