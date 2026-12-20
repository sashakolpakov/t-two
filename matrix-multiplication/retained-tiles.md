# Keeping the saving as the side grows

A fixed map change on two order-32 factors saves a constant times $n^2$.
If the rest of the computation uses growing classical leaves, the total
scales as $n^3$. There are two ways to keep a positive percentage. Reduce
the leading number of large products, or repeat a better small circuit
and control the linear work above it.

The [GPU measurements](vendor-check.md) implement the first approach.
The second gives arithmetic bounds against specified LITA-based families.
The two comparisons use different controls.

## Fixed depth on a large GEMM

At $d$ binary levels, put $m=\lceil n/2^d\rceil$. Pad to $2^dm$.
The [order-two factor](transported.md#give-both-sides-the-order-two-changes)
expands an ordered matrix product into seven products of blocks. It
requires no commutations of the input matrices. Tensoring the identity
on the leading $d$ bits requires $7^d$ products of order $m$. For
divisible orders the fraction of variable products removed is exactly
$1-(7/8)^d$. At other orders use $1-7^dm^3/n^3$.

The [complex kernels](tile_maps.py) put all external basis changes
before the internal changes in each forward map and reverse this order
in the output transpose. This costs
$$
 a_d=3d4^d/4+4(7^d-4^d)
$$
additions per leaf position across the three maps. The first term
charges one addition per group of four for each digit in each slot.
The second sums $12\cdot7^i4^{d-1-i}$ over $0\le i<d$.
For $d=2$ this gives 156. Use three real planes, with
[three-point coordinates](eisenstein.md). Generating one plane at
a time costs six operations per input entry across the three passes
and five per output entry. For $m=\lceil n/4\rceil$ the full charge is
$$
 3[49(2m-1)+156]m^2+17(4m)^2=294m^3+593m^2 .
$$
The direct Cartesian Gauss formula costs $3n^2(2n-1)+5n^2=6n^3+2n^2$.
The same seven-product split can also use Gauss, replacing 17 by 5.

The [real kernels](real_tiles.py) stream seven separate outer terms.
Expanding their left and right forms independently uses 14 additions
per outer block position. The first term initializes all four output
blocks and the remaining terms add ten contributions. The inner digits
still use $a_{d-1}$. The combined charge per leaf position at $d=3$ is
$24\cdot16+7\cdot156=1476$. With $m=\lceil n/8\rceil$ this gives
$$
 [343(2m-1)+1476]m^2=686m^3+1133m^2
$$
against the classical real charge $2n^3-n^2$.

**Every integer order $n\ge2048$ saves at least 31.8% real and 22.8%
complex in total arithmetic against these direct controls.** Substitute
$m\le(n+7)/8$ or $(n+3)/4$ respectively, and divide by the corresponding
control. Both upper bounds on the ratios decrease with $n$. For real
data this follows by dividing through by $n^3$. For complex data the
cubic part has the decreasing factors $(1+3/n)^2$ and
$(1+3/n)/(1+1/(3n))$, and the quadratic part is proportional to
$(1+3/n)^2/(6n+2)$. At 2,048 the resulting savings exceed 31.86%
and 22.81%. The limiting savings are $169/512$ and $15/64$.
All counts charge a multiply-add as two. These classical leaf bills
specify mathematical algorithms. MPS can choose its own instructions.

## An equal-rank comparison with the streamed LITA factors

Use the exact [streamed bills](stream-gemm.md#total-arithmetic-including-fixed-scales)
for complex terminals of side $s=1024k$. The control's full cost and
the saving at equal rank are
$$
 C(k)=k^2[8303856368+603217200(2k-1)],\qquad D(k)=1656363972k^2.
$$
Allow both sides the same independent outer square steps of side $d$,
rank $r$, linear cost $a$ with $a\le53(r-d^2)$, including the
[179 choices](path_prices.py) without shared paths. At parent side $s$
take child side $u=\lceil s/d\rceil$ and charge both sides $2au^2$.
Pad terminal sides to multiples of 1,024 if necessary. Children may use
different plans. At least the ordinary $(2,7,15)$ step is available.
Use finite trees, with the same padding and crops for a matched pair.

* When terminals are capped at 4,096, every such control tree admits
  an equal-product replacement saving **at least 13.10%** of its total.
* Allowing all terminal sizes, every minimum-cost control tree admits
  an equal-product replacement saving **at least 2.034%** of its total.

For the first claim, put $\delta=0.131$. At each terminal
$D(k)\ge\delta(C(k)+106s^2)$ since $k\le4$. At a parent use the
inductive inequality on each of the $r$ children. The surplus is at
least $\delta\cdot106ru^2$. It covers both the fraction $\delta$ of
the common outer cost and the required surplus $\delta\cdot106s^2$
since $2a+106d^2\le106r$. Equal product counts propagate by summation.

For the second claim, an optimum cannot stop at $k\ge62$. With
$h=\lceil k/2\rceil$, one binary step and two-level terminals cost at
most $7C(h)+30(1024h)^2$. The difference from $C(k)$ in favor of
splitting is a cubic on each parity. At $k=62+2j$ and $63+2j$ the
four successive forward differences starting with the value at $j=0$
are all positive, as the [integer checker](retained_tiles.py) verifies.
Their expansion in $\binom ji$ proves strict positivity for all $j\ge0$.
The first induction now works through $k=61$ with $\delta=0.02034$.
The construction can follow an optimizing control tree in either case.
The 13.10% bound depends on the terminal cap. Neither bound compares
with a control that can reorder the binary digits inside a terminal.

## Carrying an improvement through shared paths

A separate comparison starts from the [recorded equal-price control
and a six-label torsor cycle](joint-savings.tsv) at side 4,096.
The candidate uses the [uncut cycle](lane-grid.md) with $t=16,k=8$.
Both use separate linear encoders and a linear decoder. Write $L,R$
for real linear gates and input-dependent products, respectively.

| Field | Control $L$ | Control $R$ | Cycle $L'$ | Cycle $R'$ |
|---|---:|---:|---:|---:|
| Real | 24,511,459,648 | 17,431,644,160 | 23,603,450,176 | 16,368,568,832 |
| Cartesian complex | 72,811,893,696 | 52,294,932,480 | 69,864,677,440 | 49,105,706,496 |

Require both sides to stop at these 4,096 terminals, padding smaller
sides. Above them allow the 179 square steps, disjoint four-term paths,
the rectangular split and Cartesian-to-three-real conversion. **Every
control plan in this family admits a replacement saving at least 3.574%
in each count. Products alone fall by at least 6.0985%.** Thus the
same guarantee holds for nonnegative linear prices even if the outer
control plan is selected separately at each price.

To prove it put $w=1,2$ respectively and $\delta=0.03574$. Maintain
$$
 (1-\delta)L-L'\ge\delta\,53ws^2,\qquad
 (1-\delta)R-R'\ge\delta\,53ws^2 .
$$
The table verifies both at the boundary. In an independent square step
the same surplus calculation as above applies with map cost $wau^2$.
In a [shared quartet](path-sharing.md#the-cost-of-one-path) use the
same child on all four terms. The contributions before the common
parent rebate are $3L+R$ and $4R$. Three encoder and decoder charges
and one merge of the raw product vectors give the first expression.
Thus both surpluses still cover four child areas. The rebate lowers
the required parent charge.

For the rectangular split put $x=\lceil s/3\rceil,y=\lceil s/2\rceil$.
Even ignoring the sixty smaller calls, the fifteen calls of side $x$
cover the common cost since
$53(15x^2-s^2)\ge22xy+36x^2$, using $s\le3x,y\le2x$.
For conversion, $3\cdot53-5\ge2\cdot53$. The stronger product-only
ratio follows separately since every rule just sums product counts.

With plain binary outer steps the total savings at sides 4,096,
8,192 and 16,384 are respectively 4.70%, 4.70%, 4.69% real and
4.90%, 4.90%, 4.90% complex. Fixing the terminal size matters. At
16,384 the resulting complex candidate needs 2,406,179,618,304
products, above the 2,107,272,330,240 in the [independently optimized
reference](retained-orders.tsv). The [unrestricted terminal-size
analysis for that reference](retained-orders.md) gives different
bounds. None of these lift arguments determines which GPU kernel wins.

Run the integer checks with `python3 -B -S retained_tiles.py` from this directory.
