# How much does batching alone save?

The [extended construction](cycle-savings.md) improves the finite thresholds and covers every power of two from 2,048. It uses the same reference and the infinite-range argument below.

**With the same improved linear maps on both sides, evaluating products together saves at least 1% of total real arithmetic at every real square order from 58,796 and every complex square order from 38,644.** There is no upper cutoff. Smaller orders include wins and ties.

| Guaranteed reduction | Real orders from | Complex orders from |
|---:|---:|---:|
| 0.01% | 50,431 | 32,263 |
| 1% | 58,796 | 38,644 |
| 2% | 98,304 | 38,669 |
| 4% | 98,304 | 50,439 |
| 6% | 131,072 | 98,304 |
| 7% | 131,072 | 131,072 |
| 9% | 262,144 | 131,072 |
| 12% | — | 262,144 |

The table gives sufficient thresholds. A dash means this proof gives no such guarantee. The [other comparison](live-fibres.md) gives **both** sides batching and asks what further advantage remains from the revised maps and eliminating unused sums. Its smaller percentages answer a different question.

## Identical arithmetic and recursion choices

Let $w=1$ for real inputs and $w=2$ for complex inputs. Charge one for a real addition, subtraction, multiplication or nonunit fixed scale, two for a fused multiply-add. Signs and copies are free. Count all operations for one exact dense product, including padding, conversions and assembly. No bound on execution time, accuracy or memory traffic follows.

Both sides have all [179 square steps](transported.md#the-two-optimizations), including the 28 pinned LITA bases, transported order-two changes, revised margins and the [328-operation order-four maps](four-maps.md). They can stop classically, use the rectangular branch and switch complex problems to three real products. Both may use three-point coordinates, including the $9n^2$ conversion cost for two inputs and one output. Define $F(n)$ as the minimum unbatched price before the optional rim. For complex inputs this is the lesser of the Cartesian price and the encoded price plus conversion.

The reference $G(n)$ can also select any core $s\in[\lceil7n/8\rceil,n]$ and a [single tiled rim](section-total.md#the-reference-and-the-construction) of any common tile width $1\le b\le n$. The core uses $F(s)$ and the tiles $F(b)$. The candidate can keep every reference plan. Its sole additional option is to collect independent terms of a product into a [tensor grid with a common choice of origins](live-fibres.md#the-comparison). A core may use square, paired or rectangular batches. A square batch may also sit below ordinary LITA-32 layers, a choice used in the large-order proof. The same outer layers are available in the reference. We include each inner conversion in that inner product's bill.

## Exact sample prices

These are separately minimized prices with batching available at the top of the core, with all five grids and both additional packings where applicable. The table omits the extra placement below outer LITA layers. The three-point option, the unbatched point prices and the tile prices are identical throughout. Each percentage uses the unbatched column as denominator.

| Order | Real unbatched | Real with batching | Saved | Complex unbatched | Complex with batching | Saved |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 6,138,629,376 | 6,138,629,376 | 0.000000% | 18,229,315,328 | 18,229,315,328 | 0.000000% |
| 3,072 | 18,896,738,544 | 18,896,738,544 | 0.000000% | 56,263,348,944 | 56,263,348,944 | 0.000000% |
| 4,096 | 42,310,023,936 | 42,310,023,936 | 0.000000% | 126,171,197,696 | 124,306,281,088 | 1.478084% |
| 6,144 | 131,187,638,016 | 130,076,232,624 | 0.847188% | 385,641,046,016 | 367,662,903,904 | 4.661885% |
| 8,192 | 296,029,941,760 | 279,412,864,512 | 5.613310% | 843,647,426,560 | 818,270,610,368 | 3.007988% |
| 12,288 | 883,540,739,072 | 840,866,518,464 | 4.829910% | 2,531,101,855,680 | 2,423,155,078,224 | 4.264814% |
| 16,384 | 1,933,378,833,408 | 1,852,584,186,496 | 4.178935% | 5,580,701,854,720 | 5,336,826,035,456 | 4.369985% |
| 21,504 | 4,040,253,097,344 | 4,025,226,844,668 | 0.371914% | 11,773,661,922,432 | 11,660,554,238,732 | 0.960684% |
| 24,576 | 5,825,812,252,608 | 5,692,419,906,336 | 2.289678% | 16,977,436,027,200 | 16,420,248,165,216 | 3.281932% |
| 32,768 | 12,879,251,745,792 | 12,531,625,761,280 | 2.699116% | 37,748,865,049,600 | 36,244,702,277,120 | 3.984657% |
| 40,960 | 23,835,726,730,240 | 23,216,202,891,776 | 2.599140% | 69,961,526,082,560 | 63,752,921,749,760 | 8.874312% |
| 49,152 | 39,289,467,235,392 | 37,732,833,928,320 | 3.961961% | 115,843,307,670,720 | 109,291,646,514,560 | 5.655623% |
| 59,319 | 67,117,803,644,299 | 64,042,107,960,400 | 4.582533% | 198,434,775,871,583 | 181,535,705,730,954 | 8.516184% |
| 65,536 | 87,445,201,870,845 | 81,441,176,740,480 | 6.866043% | 258,055,723,322,874 | 221,719,749,048,704 | 14.080670% |

For example, real order 4,096 ties and real order 8,192 saves over 5%. At 21,504 the saving falls below 1% in both fields. A power-of-two table alone would miss those fluctuations.

## All intermediate integers below 65,536

Put $N=65536$. The [verifier](batch_only.py) uses the [integer sweep](live_prices.py) to obtain the candidate core price $C(s)$ including the option $F(s)$. It checks monotonicity of both tables. For rim thickness $h>0$ use a nondecreasing lower bound $p(h)$ on
$$
 \min_{1\le b\le N}\max(1,h/b)\,F(b)/b^2,\qquad p(0)=0 .
$$
For $b\le h$ take $h$ times a prefix minimum of $F(b)/b^3$. For $b\ge h$ take a suffix minimum of $F(b)/b^2$. Round ratios down to millionths before multiplication and take a suffix minimum of the resulting lower bounds. The three rim products alone cost at least $(n^2+ns+s^2)p(n-s)$ by counting the tiles needed in the short direction and the areas in the other directions. All omitted merge charges are nonnegative.

For each integer $n$ and target fraction $\delta$, bisect the interval of potential winning core sides. Each subinterval $[a,b]$ passes if either
$$
 F(a)-C(b)\ge\delta F(n)
\quad\text{or}\quad
 C(n)\le(1-\delta)\left[F(a)+(n^2+na+a^2)p(n-b)\right].
$$
Indeed, suppose the reference optimum has side $s$ there. In the first case keep its rim. The core saving is at least $\delta F(n)\ge\delta G(n)$. In the second case simply use the whole candidate core, because the bracket is a lower bound for that optimum. The computation reaches no failing singleton on any of the claimed intervals below $N$.

## Bound on unbatched recursion at every larger order

Write $\omega=\log_{32}14180$ and $\lambda_1=4.50,\lambda_2=6.57$. The [earlier power argument](section-total.md#lower-bounds-for-the-stated-reference) needs different constants with the revised maps and transported steps. We show
$$
 F(n)\ge w(\lambda_w n^\omega-8n^2)\quad(n\ge1),\qquad
 G(n)\ge w(\lambda_w n^\omega-8n^2)\quad(n\ge N).
$$

**The square induction.** Prove the lower bound separately for each coordinate system, even before charging a possible exterior conversion. Integer powers certify $913/331<\omega<331/120$. For each price $f$ through $N$ check
$$
 [100(f(n)+8wn^2)]^{120}\ge (100w\lambda_w)^{120} n^{331}.
$$
For $n>N$, classical stopping is above the bound since $n^{3-\omega}>n^{1/5}>\lambda_w$. In a square step $(d,r,A)$ with child side $m=\lceil n/d\rceil$, it suffices that
$$
 \lambda_w(r-d^\omega)m^{\omega-2}\ge8(r-d^2)-A.
$$
Substitute the child bound and compare with the increasing target at $dm\ge n$. For the exact $(32,14180)$ step the revised price $109182$ lies between $8(14180-1024)$ and $9(14180-1024)$. For each other step use $m\ge65$ since $d\le1024$, hence $m^{\omega-2}>16$. The verifier checks
$$
 16\lambda_1(r-d^{331/120})\ge\max(0,8(r-d^2)-A)
$$
by integer powers. In particular the left factor $r-d^\omega$ is positive.

**Other branches.** Write $x=\lceil n/3\rceil$, $h=\lceil n/6\rceil$. Since $3^\omega<21$ and $6^\omega<141$, the rectangular branch has $15(x^\omega+4h^\omega)>1.1n^\omega$. Since $x\le0.36n$ and $h\le0.18n$, its negative quadratic term per component has magnitude at most $15\cdot8(x^2+4h^2)<32n^2$. The extra $0.1\lambda_w n^\omega$ covers this since $n^{\omega-2}>4096$. For conversion to three real products apply the real result first. The surplus $(3\lambda_1-2\lambda_2)n^\omega=0.36n^\omega$ covers even the full quadratic deficit. This proves the claim for each coordinate system and hence for $F$.

**The rim.** For $u\ge16$, the lower cost per unit volume and component $\lambda_w u^{\omega-3}-8/u$ decreases because $\lambda_w(3-\omega)u^{\omega-2}>4.5\cdot0.24\cdot8>8$. At smaller sides $F(u)\ge wu^3$ by direct check, while $\lambda_w n^{\omega-3}<1$ from $N$ onward. The core and tile volumes cover at least $n^3$ and every side is at most $n$. This proves the stated floor for $G$.

## From a finite list of grids to all orders

The [interval list](batch-only.tsv) contains 173 real and 174 complex witnesses. Each uses an outer square formula $(d,r,A)$ with no transported factors, a grid of $p$ products with $R$ points and summed linear cost $L$, digit length $6\le t\le24$ and point side $1\le k\le32$. Put $v=t^3k$ and $s=dv$. For a fixed choice of coordinates the total is
$$
 C_s=\lceil r/p\rceil\big[R f(k)+w L k^2\big]+wA v^2+9s^2\,\mathbf 1_{\rm encoded}.
$$
Here $f$ is the corresponding unbatched point table. The last partial group is filled with zeros, paying for an entire grid. The charge includes the two input conversions and the output conversion in every encoded core.

To certify a **closed real** interval $[a,b]$ at target $\delta$, require $s\ge b$ and
$$
 C_s+9ws^2\le(1-\delta)w\lambda_w a^{913/331}.
$$
The verifier raises both sides to the power 331 after clearing denominators. It keeps the least adjusted charge at each padded side, removes options dominated by a larger affordable side and extends each interval as far as possible under this inequality. Each next interval starts at the previous endpoint. The first starts at $N$. The last band covers $[4N,128N]$, a full factor of 32.

For $n>128N$, take the least $j$ with $n/32^j\le128N$. The resulting real number lies in that final band, even when $n$ is one above a multiple of 32. For $N\le n\le128N$, take $j=0$. Choose the covering interval for $n/32^j$ and apply $j$ ordinary LITA-32 layers above the chosen core. Using the upper inequality for $109182$ in the geometric sum of map charges, the padded circuit costs at most
$$
 14180^j(C_s+9ws^2)-9w(32^js)^2
 \le (1-\delta)w\lambda_w n^\omega-9wn^2
 \le (1-\delta)G(n).
$$
Thus all the earlier guarantees continue when the reference changes its preferred recursion or rim.

## Reproduction

Run from this directory with standard-library Python 3.11 or later. The first command checks all finite and infinite claims, prints the sample prices and gives two example schedules. The second prints the interval witnesses used to produce the tab-separated table.

~~~sh
python3 -B -S batch_only.py --report --plan 65536 --plan 8388609
python3 -B -S batch_only.py --intervals
~~~

Plan lookup starts at 65,536. It returns the guaranteed circuit price, outer scale $32^j$, padded core side, the tuple of base, grid, digit length, point side and encoding flag, then the guaranteed reduction in basis points. These witnesses can cost more than the sample minima. For example, at complex order 65,536 the interval witness pads to 65,910 using the 23-row grid. The cheaper sample schedule uses order four and the 24-row grid without padding.
