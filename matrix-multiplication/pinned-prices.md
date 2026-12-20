# A larger saving without increasing the number of products

Let $w=1$ for real matrices or $w=2$ for complex matrices in Cartesian
coordinates. Let $C$ count all real additions, subtractions, nonunit
constant scales and variable products, and let $R$ count just the variable
products. Signs and copies are free. Use the
[179-step control](double-lift.md#what-is-compared) and its
[repeated-child convention](finite-prices.md).

**Theorem.** For every such control plan of order $n\ge230$ real or
$n\ge134$ complex, there is a circuit for arbitrary dense matrices with
$$
 R'\le R,\qquad C-C'\ge \frac{49}{32}w n^2.
$$
This includes the tiled border. For a core alone, the bound is $2wn^2$
from order 225 real and 129 complex. There is no upper cutoff.

At prices $0<p\le q$ for linear operations and variable products,
respectively, apply the assertion to a minimizer of $pC+(q-p)R$.
The saving is at least $49pwn^2/32$ even if both sides reoptimize.
At $p=0$ the assertion guarantees no increase in products. Counting
only products gives no strict inequality by this proof.

The earlier [finite-price proof](finite-prices.md) covers smaller orders
with a smaller margin. Here the core target is 64 times as large for
real matrices and 128 times as large for complex matrices.

## Replacing a step or a child

A square step of side $d$ uses children of side $v=\lceil n/d\rceil$.
Saving $2d^2$ linear gates in its three maps suffices, since the
saving becomes $2wd^2v^2\ge2wn^2$. Keep the children and their paths.

* For a [pinned LITA base](fixed-origin.md) of side $b=2D$ the saving
  $6D^2+86D-32$ is at least $2b^2$ for $5\le D\le32$.
  The common shear and origin use the original product count.
* The [maps at sides 3 through 8](small-shared.md), including
  [order four](four-reuse.md), save respectively
  $30,35,585,1529,2197,10894$ at the same ranks.
* Appending $j$ transported binary axes multiplies these reductions
  and the squared side by $4^j$. The [checker](pinned_prices.py)
  confirms every product count, path multiplicity and rebate.
  Only the pure binary steps remain. Their distinct triples
  $(d,r,a)$ of side, products and linear price are
  $(2,7,15),(4,49,156),(8,343,1260),(16,2401,9348),(32,16807,66972)$.

For a pure binary rule, replacing a covered child in all $r$ copies
works since $r\ge d^2$. A rectangular rule uses $x=\lceil n/3\rceil$,
$y=\lceil n/2\rceil$, $h=\lceil n/6\rceil$ and 15 children of side
$x$ and 60 of side $h$. Replacing either covered group suffices since
$15x^2,60h^2\ge n^2$. Likewise replacing the three real children of
a complex split saves at least $6n^2$.

For direct real stopping and $n\ge22$, put $k=\lfloor n/2\rfloor$.
Use one binary level on the leading side $2k$ and compute the remainder
classically. With $D(k)=(2k-1)k^2$ the saving is
$$
 D(2k)-7D(k)-15k^2=(2k-12)k^2\ge2n^2
$$
because $k\ge11$ and $n\le2k+1$. This removes $k^3$ products.
At these orders direct Cartesian complex multiplication saves
$(2n-4)n^2$ operations and $n^3$ products by three direct real calls
and $5n^2$ linear work. The encoded control uses a split or recursion.

## A finite test with two counts

The induction stores pairs $(R,C)$ at each side and in each mode.
The invariant is that **every control bill either has a replacement at
the full core margin or has both counts at least those of one stored
pair**. This lets a stored pair stand for a more expensive child when
examining the parent. The unresolved recurrences below are increasing
in both child counts. A replacement for the smaller parent is valid
for the larger one. The repeated-child rule permits a group to use
the same replacement throughout.

1. Keep direct stopping candidates through 21 as applicable.
2. In complex modes try the real residual pairs $(R,C)$ as
   $(3R,3C+\ell n^2)$ with $\ell=5$ Cartesian or $4$ encoded.
3. For $n>1$ try each pure binary step with each residual pair at $v$,
   giving $(rR,rC+wav^2)$. For the rectangular branch combine residual
   pairs at $x,h$ with multiplicities 15 and 60, adding
   $w(22xy+36x^2)$ for maps and merges.
4. Keep only pairs minimal under componentwise comparison.
   Discard a pair if an explicit offer has at most as many products and
   costs at least $2wn^2$ fewer operations.

The offers use one revised square step and direct leaves. For a revised
step of side $d$, rank $r$, linear cost $a$, transported path count
$u$ and total map rebate $z$, define
$$
 F(P,J)=(r-4u)P+u(3P+2J)+w(a-z)v^2 .
$$
Here $(J,P)$ is the child bill. This is precisely the
[shared path formula](path-sharing.md#the-cost-of-one-path).
The real offer uses $J=v^3,P=D(v)$ and costs
$F_{\mathbb R}=rD(v)+(a-z+u)v^2$. For complex data try
$3F_{\mathbb R}+\ell n^2$ and $F(3D(v)+\ell v^2,3v^3)$ with $w=2$
in the second expression. Both use $3rv^3$ products.

The [integer check](pinned_prices.py) through $32\cdot224=7168$ gives

| Internal mode | Sides with residuals | Pairs in total | Largest set | Last side |
|---|---:|---:|---:|---:|
| Real | 142 | 297 | 8 | 224 |
| Cartesian | 91 | 204 | 7 | 128 |
| Encoded | 90 | 189 | 7 | 128 |

For any larger $n$, all remaining binary children have side at least
225. Both rectangular child sizes also exceed 224. Real induction
closes first, then the two complex inductions. The encoded exit adds
the same $9n^2$ on both sides. This proves the core assertion.

## Border

For a border with core $s\ge7n/8$, replacing a covered core saves
$2ws^2\ge49wn^2/32$. For a tile of side $b$ put
$$
 x=\lceil n/b\rceil,\quad y=\lceil s/b\rceil,\quad
 z=\lceil(n-s)/b\rceil,\qquad
 L=z(x^2+xy+y^2),\qquad M=L-x^2-z(x+y).
$$
There are $L$ calls to the tile and the assembly costs $w(n^2+Mb^2)$.
Replacing a covered tile throughout suffices since $Lb^2\ge n^2$.

If neither is covered, use the same invariant on both residual pairs.
The remaining sides in the claimed range are 230 through 256 real
and 134 through 146 complex. Test each core, tile and residual pair
combination with exactly this assembly charge. At the public complex
interface retain both the Cartesian pairs and the encoded pairs with
the conversion added. The checker covers **29,403 real and 39,300 complex**
bills with full-side offers satisfying the stated border margin.
The starting orders are sufficient. No optimality claim is made.

## Reproduction

Run the local factor checks first, then the induction.

~~~sh
python3 -B -S fixed_origin.py
python3 -B -S pinned_prices.py
~~~

The [finite-price proof](finite-prices.md#reproduction) lists the
supporting checks for the other maps. The induction uses exact
integer comparisons. It does not rely on timings or a sample of
multiplication prices.
