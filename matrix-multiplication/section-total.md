# Paying for the three tensor maps

**At every integer order from 25,250, one dense square multiplication uses at least 0.5% fewer real arithmetic operations than the optimized unbatched recursion defined below.** This holds separately for real and complex matrices. The unbatched recursion already has the [reweighted LITA maps T](weighted-cover.md), rectangular multiplication and a free choice of a narrow remainder. The construction adds simultaneous evaluation of several of the products in a decomposition of the *same* matrix product.

| Every order from | Guaranteed saving | Real intervals | Complex intervals |
|---:|---:|---:|---:|
| 25,250 | 0.5% | 4 | 3 |
| 26,000 | 1% | 9 | 8 |
| 30,000 | 1.5% | 23 | 15 |
| 40,000 | 2% | 17 | 9 |
| 50,000 | 3% | 18 | 7 |
| 65,536 | 4% | 26 | 19 |
| 131,072 | 10% | 101 | 83 |

The 342 intervals in the two main tables allow 12, 14, 23 or 24 rows. A **separate 142 intervals** require a [weighted 24-row grid](weighted-sections.md) in every construction and exclude every other batch size. They certify at least **1.5%** for all complex orders from **40,000** and all real orders from **51,200**. Ordinary products can handle leftovers in both proofs. These are sufficient thresholds. The proof does not give a uniform gain over earlier batching methods or unrestricted matrix algorithms.

A further [change of complex coordinates](eisenstein.md) gives a separate uniform gain against a reference that already has these square batches. The comparisons here keep Cartesian coordinates.

## How much does changing the grid buy?

Let $G$ be the optimized unbatched price. The earlier menu $A$ includes $G$, projected batches of 12 and 14 and the original centered 24-row grid. The weighted column $B$ requires a 23- or 24-row weighted batch. The combined menu costs $C=\min(A,B)$. Total saving is $1-C/G$ and the increment due to the weighted option is $1-C/A$. A zero increment means that keeping the earlier menu is as good or better. At 8,192 real, for instance, the entire 7.341% comes from the earlier 12-row method.

The tables count arithmetic for one product. All columns charge one operation per real addition, subtraction, multiplication or nonunit constant scaling. Signs and copies are free. A complex multiplication costs six, a complex addition or real scaling costs two and a fused multiply-add counts as two. These prices cover padding and output reconstruction. They exclude memory, data movement, indexing and roundoff. They do not predict GPU throughput.

### Real inputs

| Order | Unbatched G | Earlier A | Weighted B | Total | Increment |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 6,399,269,888 | 6,399,269,888 | 11,319,530,084 | 0.000% | 0.000% |
| 4,096 | 44,273,841,152 | 44,273,841,152 | 63,428,714,976 | 0.000% | 0.000% |
| 4,608 | 61,307,355,136 | 61,307,355,136 | 84,085,227,864 | 0.000% | 0.000% |
| 6,144 | 137,284,592,640 | 130,968,634,160 | 170,073,530,496 | 4.601% | 0.000% |
| 8,192 | 303,279,667,968 | 281,015,462,784 | 345,690,083,200 | 7.341% | 0.000% |
| 16,384 | 1,985,236,687,872 | 1,870,729,934,848 | 2,046,754,790,912 | 5.768% | 0.000% |
| 25,250 | 6,592,188,841,100 | 6,529,084,083,083 | 7,121,701,948,684 | 0.957% | 0.000% |
| 27,648 | 8,408,434,445,568 | 7,695,245,037,952 | 8,202,533,260,656 | 8.482% | 0.000% |
| 32,000 | 12,579,261,019,200 | 11,564,695,479,124 | 11,657,385,677,824 | 8.065% | 0.000% |
| 32,768 | 13,345,772,863,488 | 12,600,575,498,752 | 13,166,977,599,488 | 5.584% | 0.000% |
| 40,000 | 23,322,936,554,408 | 21,342,452,538,658 | 21,160,769,896,000 | 9.271% | 0.851% |
| 65,536 | 91,216,874,237,952 | 82,629,378,992,992 | 81,599,284,563,520 | 10.544% | 1.247% |

### Complex inputs

| Order | Unbatched G | Earlier A | Weighted B | Total | Increment |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 19,024,126,976 | 19,024,126,976 | 31,169,071,198 | 0.000% | 0.000% |
| 4,096 | 132,126,792,704 | 126,801,958,624 | 170,778,605,888 | 4.030% | 0.000% |
| 4,608 | 182,447,527,968 | 182,447,527,968 | 226,076,120,928 | 0.000% | 0.000% |
| 6,144 | 394,876,355,072 | 374,677,763,040 | 458,932,009,104 | 5.115% | 0.000% |
| 8,192 | 863,932,007,936 | 835,232,807,680 | 940,378,088,192 | 3.322% | 0.000% |
| 16,384 | 5,772,082,079,744 | 5,456,451,178,496 | 5,753,495,727,104 | 5.468% | 0.000% |
| 25,250 | 19,279,000,444,120 | 18,928,609,764,340 | 19,993,766,983,352 | 1.817% | 0.000% |
| 27,648 | 24,610,924,495,296 | 23,144,498,102,904 | 22,865,504,098,048 | 7.092% | 1.205% |
| 32,000 | 36,835,538,371,200 | 33,559,321,627,880 | 32,742,306,633,728 | 11.112% | 2.435% |
| 32,768 | 39,302,806,654,976 | 36,920,003,554,304 | 37,953,858,215,936 | 6.063% | 0.000% |
| 40,000 | 68,718,251,945,016 | 62,237,308,945,508 | 59,998,168,438,400 | 12.690% | 3.598% |
| 65,536 | 270,712,574,971,904 | 232,090,296,686,864 | 225,917,226,046,592 | 16.547% | 2.660% |

The sample search uses $4\le t\le24$ and each square base with rank at least $p-1$ for a batch of $p$ rows. It tries the requested side and the nearest smaller multiple of $dt^3$ for a square outer base $d$. The rectangular and paired schedules try the requested side and the corresponding multiples of $2t^3$ and $3t^3$. Every smaller core must cover at least $7/8$ of the side. For each eligible remainder the search minimizes over every tile width, skipping only provably dominated entries. The centered charge uses the [unsliced tree](batch_linear.py). The two menus share the same ordinary prices. The samples compare these specified searches, with no optimality assertion outside them.

## What one weighted grid costs

The [section identity](weighted-sections.md#one-change-of-section) gives a choice of representative modulo constants. This freedom places a different zero in each of the three slots. The zero in a slot stays fixed as its partner changes. On each of nine labels the two active maps are dual, and an omitted coordinate contributes the constant one. A repeated omission kills a term because the remaining factor has weighted mean zero or is itself constant. The [mask check](weighted_sections.py) leaves exactly the diagonal triples for 23 and 24 rows. Each diagonal contracts to one matrix product of side $q=t^3$. The contraction is bilinear and keeps the two inputs in order, so the entries may be blocks. No independence of the outer linear forms is required.

For even $t$ use the alternating weights and unit pairing. For odd $t$ use $(-(t+1),1,\ldots,1)$ and divide each dual map by its pairing factor $t+1$ before use. On a label with active slots $r<h$, the $t$ digit points exclude $r,h$. Each active map has one zero value, $t$ single entries and a signed or weighted sum. If 0 is a digit, the primal sum has just one exceptional coefficient and the dual has just one scaled digit. If $r=0$, the primal sum has unit coefficients in magnitude and the dual sum has one common scale. Since $h>0$, these cases exhaust the odd weights. Thus one fibre costs at most $t-1+(t\bmod 2)$ operations. Six axes per slot give a per-slot bound
$$
 S=p(t-1+(t\bmod 2))\sum_{i=0}^5(t+1)^i t^{5-i}
  =p(t-1+(t\bmod 2))((t+1)^6-t^6).
$$

**Project before adding.** For a grid point let $D_s$ consist of the labels whose value equals $s$, for $s=0,1,2$. Retain the disjoint patterns for which each $D_s$ is contained in at least one omission in slot $s$. Let $U=\bigcup_s D_s$ and $e=9-|U|$. A pattern has $(t-1)^e$ points. Their total is $R$. For odd $t$ the product of the point weights needs at most one fixed scaling per point with $D_0\ne\varnothing$. Denote the number of these points by $W$.

The [tree construction](section_arithmetic.py) groups rows by a common omitted label. At each nonleaf, discard the labels already common to the group and take a minimum set meeting all the remaining omissions. Break ties by decreasing frequency and then decreasing label. Assign each row to its first hit and recurse. Distinct omission triples in each slot guarantee progress.

At a node let $O$ be its common omitted labels. The sum is independent of $O$. A projected address has a live extension exactly when filling $O$ with ordinary values outside $\{0,1,2\}$ gives a live point. Such values exist for $t\ge2$ and removing exceptional labels can only enlarge the eligible sets. Within the node every row omits $O$, so this replacement preserves its eligibility. For each live pattern with $U\cap O=\varnothing$, let $a$ count children with an eligible row. Charge
$$
 (a-1)_+(t-1)^{e-|O|}.
$$
The exponent removes the multiplicity of the unused labels. Summing these charges over nodes and patterns gives $H_s$. This counts additions once for every distinct projected address.

**Transpose the test slot.** Delete unused gates. Each of the $p t^6$ test inputs is required because the output of each diagonal product can vary in every entry. Each retained output has a contributing row. With $a$ binary sums and $b$ unary scalings the forward graph has $2a+b+R$ edges including output wires. In reverse, every original gate and input takes its first contribution free. This leaves $a+R-p t^6$ additions and $b$ scalings. Consequently the three sufficient map charges are
$$
 L=S+H_0,\quad M=S+H_1,\quad Z=S+H_2+R-p t^6+(t\bmod 2)W.
$$
For $p=24,t=8$ these are 1,838,536,889, 1,852,825,674 and 2,480,677,521 alongside 648,432,088 point products. For 12 and 14 rows use the [earlier projected maps](projected-grid.md) with their own cheaper fibre costs. Every charge is polynomial of degree at most nine on each parity.

## The reference and the construction

Write $w=1$ for real and $w=2$ for complex inputs. The [35 square bases](weighted_cover.py) consist of orders 2 through 8 and the 28 even [LITA bases](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py) from 10 through 64. Use the T prices, with rank $r_d$ and combined linear cost $a_d$, including scales and transposition. In particular $(r_{32},a_{32})=(14180,113303)$. We use the same base identities and counts as the [reweighted recursion](weighted-cover.md).

Let $F(n)$ minimize the following charges, with classical multiplication at $n=1$.

* Classical stopping at any order costs $w(2wn-1)n^2$.
* A square base costs $r_d F(m)+w a_d m^2$ with $m=\lceil n/d\rceil$.
* The [Hopcroft–Kerr](https://fmm.univ-lille.fr/2x3x3.html) option costs $E+15D$. Set $x=\lceil n/3\rceil$, $y=\lceil n/2\rceil$, $h=\lceil n/6\rceil$, $E=w(34xy+21x^2)$ and $D=F(x)+4F(h)+wx^2$. Each $(x,y,x)$ product splits at inner dimension $x$, leaving four padded squares of side $h$ and one merge.
* At any complex square node conversion to three real products costs $3F_{\mathbb R}(n)+5n^2$.

For a core $s$ with $7n/8\le s<n$, put $\ell=n-s$. Cover the rest with formats $(n,\ell,n),(\ell,s,n),(s,s,\ell)$ using any one common tile side $1\le b\le n$. Write $A=\lceil n/b\rceil$, $I=\lceil s/b\rceil$, $V=\lceil\ell/b\rceil$, $P=V(A^2+AI+I^2)$ and $Y=A^2+V(A+I)$. The $P$ tile products feed $Y$ outputs. The [rim price](rim-cover.md#the-common-option) with the final merge is
$$
 Q(n,s,b)=PF(b)+w((P-Y)b^2+n^2)\le P(F(b)+wb^2).
$$
The inequality uses $Yb^2\ge n^2$. Minimize $F(n)$ and all $F(s)+Q(n,s,b)$ to obtain $G(n)$. No child has a second rim option.

A full batch of $p$ products with padded side $kq$ costs
$$
 J_p(t,k)=R F(k)+w(L+M+Z)k^2.
$$
For a square base of order $d$ let $v=\lceil n/d\rceil$, $k=\lceil v/q\rceil$ and $r_d=mp+z$, $0\le z<p$. Charge $wa_d v^2+mJ_p+\min(J_p,zF(v))$. The verifier fills a partial group with zeros whenever $v>65536$ or $m=0$ and $z>0$. If $z=0$ it charges no last group. This ensures every weighted-only plan uses a batch. Padding up to a larger core or adding one rim costs the same on both sides.

For $p=12,14$ the construction also admits the [two earlier packing schedules](packing-cover.md#what-changes-in-the-candidate).

* For complex inputs let $u=\lceil n/2\rceil$. Split two of the three real products by Strassen–Winograd and pack $p$ of their 14 terms. Charge $J_{p,\mathbb R}(t,\lceil u/q\rceil)+(14-p)F_{\mathbb R}(u)+30u^2+F_{\mathbb R}(n)+5n^2$.
* Pack $p$ of the 15 rectangular terms. With $i=\lceil x/q\rceil$ and $j=\lceil y/q\rceil$, a point costs $P'=w(2wj-1)i^2$, minimized also against $3(2j-1)i^2+2ij+3i^2$ for complex inputs. Charge $E+(15-p)D+RP'+w((L+M)ij+Zi^2)$.

## Lower bounds for the stated reference

Write $N=65536$, $\omega=\log_{32}14180$ and $\lambda=4.67$ for real or $6.83$ for complex. Integer powers give $913/331<\omega<331/120$. We will use
$$
 F(n)\ge w(\lambda n^\omega-8.5 n^2)
 \quad\text{for every }n,\qquad
 G(n)\ge w(\lambda n^\omega-8.5 n^2)
 \quad\text{for }n\ge N.
$$

**Induction for $F$.** Through $N$ the verifier computes both recurrences with integers and checks
$$
 [50(2F(n)+17wn^2)]^{120}\ge (100w\lambda)^{120}n^{331}.
$$
Above $N$, the classical cost suffices because $n^{3-\omega}>n^{1/5}>\lambda$. For a square branch it suffices to prove
$$
 \lambda(r_d-d^\omega)m^{\omega-2}\ge8.5(r_d-d^2)-a_d .
$$
Indeed this yields the desired bound at $dm\ge n$, where the bounding function is increasing. At $d=32$ use $a_{32}\ge8.5(r_{32}-32^2)$. For every other base the verifier substitutes $m^{\omega-2}>128$ from $m\ge1024$ and $d^\omega<d^{331/120}$, and verifies the sufficient inequality by integer powers, replacing a negative right side by zero.

For Hopcroft–Kerr, $3^\omega<21$ and $6^\omega<141$, so $15(x^\omega+4h^\omega)>1.1n^\omega$. Also $x\le0.36n$ and $h\le0.18n$, giving $15\cdot8.5(x^2+4h^2)<34n^2$. The extra $0.1\lambda n^\omega$ covers this because $n^{\omega-2}>4096$. For complex conversion the surplus $3\lambda_{\mathbb R}-2\lambda_{\mathbb C}=0.35$ times $n^\omega$ covers the quadratic deficit $3.5n^2$.

**Rim at large orders.** The lower bound per unit volume, divided by $w$, is $\lambda u^{\omega-3}-8.5/u$. It is decreasing for $u\ge16$ since $\lambda(3-\omega)u^{\omega-2}>4.67\cdot0.24\cdot8>8.5$. At smaller sides the verifier checks $F(u)\ge wu^3$ and $\lambda n^{\omega-3}<1$ for $n\ge N$. Thus every cube of charged side at most $n$ pays at least $w(\lambda n^{\omega-3}-8.5/n)$ per unit volume. The core and tiled boxes cover at least $n^3$ volume. This proves the bound for $G$.

**Rim at finite orders.** A sharper integer bound is useful below $N$. For thickness $\ell>0$ define
$$
 p(\ell)=\min_{1\le b\le N}\max(1,\ell/b)F(b)/b^2,\qquad p(0)=0.
$$
For $b\le\ell$ take $\ell$ times a prefix minimum of $F(b)/b^3$. For $b\ge\ell$ take a suffix minimum of $F(b)/b^2$. Round ratios down to millionths before multiplying, take the lesser result and apply another suffix minimum to obtain a nondecreasing lower bound $\underline p$. Ignoring all rim additions and counting only the necessary long-side areas yields
$$
 B(n)=\left\lfloor\min_{0\le\ell\le\lfloor n/8\rfloor}
 \left[F(n-\ell)+(n^2+n(n-\ell)+(n-\ell)^2)\underline p(\ell)\right]\right\rfloor\le G(n).
$$
This bound is nondecreasing. Given a thickness at $n+1$, use the smaller of it and $\lfloor n/8\rfloor$ at $n$. Neither thickness nor core side increases. The verifier checks monotonicity of $F$ in its finite range.

## Why the certificates cover every order

A row of [the certificate](section-total.json) gives $[a,e,s,b,[\text{kind},d,p,t,k]]$. Reconstruct the core circuit cost $C_s$ from the parameters. Below $N$, cover every integer in $[a,e]$. Either $b=0$ and $s\ge e$ so that padding suffices, or $s<a$, $8s\ge7e$ and $1\le b\le a$. In the second case add the upper bound $P(F(b)+wb^2)$ at $e$, which dominates the rim price throughout. Check the resulting charge against $(1-\delta)B(a)$ for the required fraction $\delta$. Consecutive rows leave no missing integer.

Above and including $N$, cover closed **real** intervals $[a,e]$ by padding to $s\ge e$. Check by raising to power 331 that
$$
 C_s+9ws^2\le(1-\delta)w\lambda a^{913/331}.
$$
Consecutive intervals touch. The main table covers $[N,131072]$ and $[131072,32\cdot131072]$. The separate 24-row table covers $[N,32N]$. For larger integer $n$, take the least $j$ for which $n/32^j$ is at most the last upper endpoint. It then lies in the last factor-32 window, possibly between integers.

Apply $j$ outer LITA-32 layers to a covering circuit. Since $113303\le9(14180-32^2)$, the resulting price is at most
$$
 14180^j(C_s+9ws^2)-9w(32^js)^2
 \le (1-\delta)w\lambda n^\omega-9wn^2
 \le (1-\delta)G(n).
$$
Keeping the negative area term pays for the quadratic correction in the reference bound. This proves the stated guarantees, including at orders immediately above every multiple of 32.

## When does the 24-row grid beat both smaller grids?

Hold $t,k$ fixed. For a matched workload of 168 products of side $kt^3$, compare seven full 24-row batches, fourteen full 12-row batches and twelve full 14-row batches. The table gives the **least uniform** $K$ so that for all $t$ at least the displayed threshold and $k\ge K$ the 24-row schedule saves the listed fraction against *each* smaller schedule. This concerns the specified full-batch prices. A single square problem can have a different outer base and a partial last group.

| Minimum $t$ | Saving | Real $K$ | Complex $K$ |
|---:|---:|---:|---:|
| 10 | 1% | 16 | 10 |
| 12 | 1% | 7 | 4 |
| 12 | 5% | 12 | 8 |
| 14 | 5% | 7 | 4 |
| 14 | 10% | 14 | 9 |
| 16 | 10% | 9 | 5 |
| 18 | 10% | 7 | 4 |
| 20 | 15% | 9 | 6 |
| 24 | 15% | 7 | 4 |

For $p=12,14$ and a percentage $c$ the required inequality is
$$
 24(100-c)J_p-100pJ_{24}=X(t)F(k)+Y(t)wk^2\ge0.
$$
The verifier checks $F(k)/k^2\ge F(K)/K^2$ from $K$ through $N$, then uses $F(k)/(wk^2)\ge4096\lambda-8.5$ beyond $N$. On each parity of $t$ both $X$ and the difference at $K$ have degree at most nine. Use the first ten values with step two. Every initial forward difference is nonnegative, so the Newton expansion in binomial coefficients proves both signs on the whole progression. For $K-1$ at least one comparison fails at the minimum $t$ or the next length. This proves sharpness for the uniform threshold.

## Reproduce

Run from this directory with Python 3.11 or later. The default verification uses only the standard library. The first command checks the normalized one-axis gates through length 24 and independently counts literal projected addresses at length 2. The second verifies all 484 intervals and both sets of nine crossover bounds, then prints plans and the sample comparisons.

~~~sh
python3 -S section_arithmetic.py
python3 -S section_total.py --plan 131072 --plan 4194305 2048 4096 4608 6144 8192 16384 25250 27648 32000 32768 40000 65536
~~~

A plan reports the charged cost, outer scale $32^j$, core side, tile side and circuit parameters. The optional --regenerate flag to section_total.py repeats the search and replaces the certificate. Search pruning affects the choice of witnesses. Verification recomputes each charge directly and does not require an optimal search.
