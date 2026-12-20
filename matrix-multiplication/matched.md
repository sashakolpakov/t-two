# Matched timing of the counted two-level circuits

**No consistent speedup.** At 2,048 the two methods split the rounds. At 3,072 and 4,096 the shared schedule lost 14 of 16 comparisons. Reducing input-dependent multiplications by about 1.7–1.9% left little room to pay for correction storage, extraction and reconstruction. The [whole-tile derivation](whole-tiles.md) investigates a way to reduce the reconstruction work.

## What was actually timed

One dense complex64 square product on an Apple M5. Both methods use exactly two levels of the pinned [LITA-32 decomposition](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md), identical sparse stages and the same orientation for every paired scalar leaf. With $n=1024k$ and $h=\binom k2$, the independent circuit takes $14180^2(k^2+kh+h)$ complex products. The shared one takes $14180^2(k^2+kh)+174961971h$. These are the actual [circuits counted in the proof](retained-advantage.md). This comparison isolates correction sharing in that implementation. It does not benchmark a production GEMM library.

| Order | Leaf | Independent products | Shared products | Independent GPU ms | Shared GPU ms | Median paired time change | Shared wins |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 2 | 1,407,506,800 | 1,381,396,371 | 1,862.84 | 1,834.03 | +3.08% | 4/8 |
| 3,072 | 3 | 4,222,520,400 | 4,144,189,113 | 4,705.02 | 4,914.53 | +4.83% | 0/8 |
| 4,096 | 4 | 9,249,330,400 | 9,092,667,826 | 9,085.40 | 9,614.17 | +5.19% | 2/8 |

The time columns are separate medians. The paired statistic forms shared time divided by independent time within each round, takes the median of those eight ratios, then subtracts one. Positive values indicate a slowdown. At 2,048 the direction changes between the two summaries. Eight rounds on one input are insufficient to resolve a small difference.

| Order | Independent native wall ms | Shared native wall ms | Independent relative error | Shared relative error | Allocated GPU buffers |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 1,880.39 | 1,851.33 | 2.63e−8 | 6.50e−8 | 1.59 GiB |
| 3,072 | 4,860.76 | 5,040.96 | 2.60e−8 | 3.65e−8 | 3.62 GiB |
| 4,096 | 9,231.11 | 9,902.71 | 2.60e−8 | 3.09e−8 | 6.47 GiB |

Both methods use the same two-float representation per real component internally. They take resident interleaved complex64 inputs and return complex64 outputs. The same source generates both leaf kernels. The independent kernel forms the pure products locally. The shared version also runs the passes needed to extract selected pure forms, write the cache and reconstruct missing trace values. Unique corrections outside the trace supports stay local. All checked line ratios have magnitude one.

The driver groups the first-level terms into 56 chunks, preserving connected components and both trace supports. Each method runs on one serial Metal queue. GPU time spans the first command buffer's start to the last buffer's end, including gaps. Native wall time also covers encoding, submission and waiting. Both include all transforms, both recursion levels and reconstruction. Compilation, workspace allocation, Python, data generation, host transfer and reference checks are outside the measured interval. After two warmups the order reverses within each successive pair of rounds, with the first order randomized. Each first warmup starts with a poisoned output. Every returned entry from that warmup goes into a Frobenius error check against a CPU complex128 product. The same $2\times10^{-4}$ threshold applies to both methods.

The earlier [native 3M tests](native-metal.md) operate on real GEMM tiles with float32 internals. Their absolute times belong to a separate experiment.

[Raw samples and hashes](matched-timings.json) · [Driver](matched.py) · [Native runner](native_runner.mm) · [Shaders](matched.metal) · [Arithmetic](compensated.metal) · [Table generation](matched_tables.py)

## A schedule that reuses the input as well as its correction

[Counting all ordinary arithmetic](grouped-cost.md) proves a uniform saving for this grouped schedule, including the cost of the balancing and interpolation steps. The next calculation explains how the observed traffic motivated that schedule.

The measured implementation saves products, but its extra pass reads the forms again. To quantify the cost, count one access for each complex entry read in a final $U$ or $V$ dot product. This is a count at the shader source level. Caches, register allocation, coalescing and compiler transformations determine how many bytes actually reach memory.

Fix one tuple of graph components. It has a single orientation. Group edges by their **selected endpoint**, keeping the other operand private. The one-level line ratios are all $+1$ or $-1$, as checked against the pinned table. At two levels a group therefore uses the same entire selected $k\times k$ matrix up to sign. Extract it once. Stream the other operand of each member and use the member's sign when forming its mixed factors. Its pure corrections are independent of that sign. No approximation to the underlying linear forms is needed. This change can affect floating-point rounding when two proportional rows previously used different summation orders.

There are 150,503,824 one-member groups, 23,684,900 pairs and 799,694 groups of four. The sum of their sizes is $14180^2$. Their number is 174,988,418. This count groups identical lines **before** interpolation. The trace identities remove another 26,447 sets of pure products. They do not remove a complete operand, since that operand is still needed by the mixed gates.

A serial schedule can assign a group to one work item. The pair and four-member classes need no communication among work items. The trace case has a bounded exception. Group the ten final isolated terms of each factor into one set. With the other endpoint fixed, process the seven sources before the missing value. At the intersection use an array of at most $10^2h$ complex corrections, fill the missing inner coordinate first and then the outer. Thus the mathematical schedule does not require a full correction buffer. Whether such a local implementation spills registers or loses parallelism requires measurement.

| Order | Independent form reads | Measured shared algorithm, form reads | Grouped schedule, form reads | Extra correction-buffer reads and writes in measured algorithm |
|---:|---:|---:|---:|---:|
| 2,048 | 4,909,002,560 | 5,040,258,362 | 4,634,764,400 | 75,728,819 |
| 3,072 | 11,045,255,760 | 11,439,023,166 | 10,428,219,900 | 227,186,457 |
| 4,096 | 19,636,010,240 | 20,423,545,052 | 18,539,057,600 | 454,372,914 |

**Exact saving at finite sizes.** The independent schedule reads $1{,}227{,}250{,}640\, k^2$ entries over the two input slots. The grouped schedule skips $68{,}559{,}540\,k^2$ of these. This gives **5.586% fewer final form reads** for every $k$, including any order padded to $1024k$ under the same two-level schedule. The measured extra pass instead adds $65{,}627{,}901\, k(k-1)$ form reads, plus $75{,}728{,}819\, h$ accesses to the correction buffer. The latter includes seven source reads for every trace reconstruction. At 4,096 those correction accesses alone represent 6.77 GiB of logical load/store volume at 16 bytes per compensated complex entry.

For a general depth $m\ge1$, a final form has at least one nonzero coefficient. Grouping identical input lines removes $R^m-C_m$ final forms, where $R=14180$ and $C_m$ is the [line cover](retained-advantage.md#minimum-number-of-endpoints-at-every-depth). The two sparse final tables have 86,548 entries in total. The fraction saved is therefore at least
$$
\frac{R^m-C_m}{86548\,R^{m-1}}
\ge\frac{R}{86548}\left[1-(13463/R)^m\right].
$$
This lower bound holds at the first level and is independent of the leaf width. It concerns only the final form stage. It gives no lower bound for overall speedup.

[Exact enumeration](traffic.py) groups the one-level metadata by component sizes, degrees, representative flags, trace membership and final row widths, then sums over all pairs of these classes. Run `python3 -B traffic.py` to reproduce the counts. The grouped column is a derived work count. The earlier timing table measures the version with the extra pass.

## What the failed accuracy check teaches us

The [unscaled control](unscaled-check.json) failed at 2,048 with relative errors 0.02593444 for both circuits. With the same data and internal precision, reciprocal binary scaling reduced them to the values above. The ratio between the larger and smaller input coefficient norms within a single LITA term can reach 105,047. The observation motivates the following calculation.

Take a complete outer path with nonzero input coefficient forms $u,v$, output vector $w$, and norms $a,b,c$. The freedom to send $(u,v)\mapsto(su,v/s)$, $s>0$, preserves every ordered block product. The mixed gates combine entries of both inputs. For example, one gate has the form

$$
(sX_j+Y_{\ell j}/s)(sX_\ell+Y_{j\ell}/s).
$$

The two factors each have coefficient norm $\sqrt{s^2a^2+b^2/s^2}$ because the input spaces are disjoint. The product feeds two output positions, giving output norm $\sqrt2 c$. Thus the sum of the products of the three coefficient norms over just the $kh$ mixed gates is
$$
\sqrt2 kh\, c(s^2a^2+b^2/s^2).
$$
This holds for either orientation, provided the reciprocal factors follow the original inputs. Its exact minimum is $2\sqrt2 kh\,abc$ at $s=\sqrt{b/a}$. Choosing the nearest power of two in logarithmic distance gives a ratio to the minimum of
$$
\frac{t^2+t^{-2}}{2}\le\frac54,\qquad t=s/\sqrt{b/a}\in[2^{-1/2},2^{1/2}].
$$

**The bound is independent of matrix order and recursion depth if the exponent is rounded once per complete path.** Indeed Euclidean norms multiply on simple tensors, so the ideal log scales add. This also covers unequal factors. A zero input form permits deleting the term. Rounding each level separately, as the measured kernel does, permits a factor $(2^m+2^{-m})/2$ at depth $m$, or $17/8$ at depth two. Powers of two introduce no scaling roundoff within the normal exponent range. The shared implementation caches unscaled pure products and applies the squared scale on use, preserving the original trace relation.

For the actual table let $a_i,b_i,c_i$ be the one-level norms and $s_i$ the scale of each term. With two independently scaled levels, after dropping the common factor $\sqrt2 kh$, the sum equals
$$
\left(\sum_i c_i a_i^2s_i^2\right)^2+
\left(\sum_i c_i b_i^2/s_i^2\right)^2.
$$
The continuous minimum is $2(\sum_i a_i b_i c_i)^2$. [Evaluating these expressions](balance_check.py) gives the following ratios to that minimum.

| Scale choice | Relative coefficient sum |
|---|---:|
| All one | 248,107.214 |
| Round separately per level, as timed | 1.05126 |
| Round once per complete path, calculated only | 1.04483 |
| Continuous optimum | 1 |

This analyzes the mixed-gate coefficient sum only. It excludes the other gates and rounding of the sparse transforms. It explains a possible source of instability without predicting the measured error or implying a runtime improvement.

## Reproduction

From this directory, with the macOS Metal toolchain, NumPy and PyTorch, run the commands below. Setup fetches the pinned generator and coefficient archive. The last command is an intentional negative control. It exits nonzero if the unscaled computation fails the threshold, after saving the output errors.

```sh
python3 -B balance_check.py
python3 -B matched.py --rounds 8 --output matched-timings.json
python3 -B matched.py --unscaled --sizes 2048 --warmups 1 --rounds 0 --output unscaled-check.json
```
