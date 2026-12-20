# Sharing a lift before the tensor expands

**Theorem.** For each minimizing plan of the
[179-step reference](double-lift.md#what-is-compared) at equal prices,
including every tie, there is one multiplication circuit saving the
following fraction of **each** of its two arithmetic counts. The inputs
are arbitrary dense real or Cartesian complex squares. The construction
can depend on the plan.

| Orders | Guaranteed reduction in both counts |
|---|---:|
| Every integer from 256 onward | 0.089% real, 0.075% complex |
| Every integer from 4,800 onward | 0.1175% |
| Every integer from 6,540 onward | 0.40% |
| Every integer from 6,540 through 16,384 | 1.16% real, 1.13% complex |
| Same interval allowing mixed scalar products | 1.16% real, 1.28% complex |
| Every power of two from 256 onward | 0.26% |
| Every power of two from 4,096 onward | 1.00% |
| Every integer from 150,000 onward | 1.00% |

Here $L$ counts real additions, subtractions and fixed nonunit scales,
and $R$ counts real variable products. Both sides pay for padding,
conversions and assembly. Signs and copies are free. Compare at the
minimum of $L+R$ in the reference, which already includes the 28
pinned LITA bases, binary steps, path sharing, rectangular recursion,
both complex modes and optional tiled borders. The result gives the
same fraction off $pL+qR$ for all nonnegative prices on these two
fixed circuits. Reoptimizing at each price is a different comparison.
The [earlier large-order argument](joint-percentage.md#large-orders-from-500000)
covers **every** reference plan from 500,000, irrespective of its price.

## What changes at real order 16,384

The reference first uses base 32 on blocks of side 512. An isolated
term then uses base 32, one binary axis and side-eight leaves. A shared
path instead uses base 32, two binary axes and side-four leaves.
The same linear map on the second base occurs thousands of times.
Its initial part can act on a much smaller set of first-base coordinates
before those coordinates expand into terms. Even though the two
branches have different binary depths, their first binary axis agrees.
We carry that change through the whole outer map and pay for the
other change only where needed.

| Stage | Linear operations | Variable products |
|---|---:|---:|
| Equal-price reference | 1,178,732,084,272 | 702,424,110,080 |
| Substitute the [cheaper maps](shear-potential.md) | 1,160,077,464,112 | 702,424,110,080 |
| Share the inner lift | 1,133,056,956,784 | 702,424,110,080 |
| Deepen selected groups | 1,151,032,057,328 | 685,917,249,024 |

The last step spends 17,975,100,544 linear operations to save
16,506,861,056 products. The net savings exceed 2.3499% in both
counts. A tensor identity gives the change in cost. The numerical
checks decide which instances to use.

## Where to split the linear map

Use the pinned [common conjugation and potential](shear-potential.md).
For a base $b=2d$, put $P=d(d-1)$. Work with the left, right and
forward test maps, postponing transposition of the test. Let $A_b$
be the improved standalone linear charge and $r_b$ its rank. The
three forward maps cost $G_b=A_b-r_b+b^2$. Stop them immediately
after the margins. Forget the cached pair sums and boundary aliases,
recomputing them in the remaining part when necessary. The charges are
$$
 F_b=48d^2+d+64,\qquad
 K_b=4d^2+8d+9,\qquad
 D_b=12P+15d+2+[d=5].
$$
$F_b$ counts gates of all three initial maps, $K_b$ counts carried
coordinates **per slot** and $D_b$ counts extra gates in all three
remaining maps. In particular the remaining work is $G_b-F_b+D_b$.

* Summing the ordinary input, border and margin gates gives
  $48d^2-18d+39$ additions and $19d+25$ scales.
* Carry $4P+7d$ off-diagonal entries, $d$ diagonal wires, $4d+4$
  margins, three corner wires and $g,2g$. The fourth corner is $-g$.
  The vanishing outgoing entries account for the $7d$.
* Per slot recompute the $4P$ pair sums, $2d$ partial sums and $3d$
  boundary sums. For example $a+c=A$, $a+b'=B$, $c+f=C$ and
  $b'+f=B+C-A=E$ in the adjusted ordinary tuple $(a,b',c,f)$.
  The remaining scale aliases cost two gates, plus one at $d=5$.

The outer triangle terms at base $a=2h$ alone have
$$
 T=16\binom{h+1}{3},\qquad X=4h^2+3h,\qquad C=6T-2h(h-1).
$$
They use $X$ coordinates in each slot. Writing $P_a=h(h-1)$, the
triangle stage takes $2T-2P_a$ additions in **each** slot and
$4P_a$ scales in the left slot. Thus $C$ includes the closing weights.
The triangle temporaries have no consumers in the other outer terms.
The [wire checker](triangle_exchange.py) counts every gate and
crossing wire and checks all signed path repetitions for each base.
Its modular samples compare the signed outputs before and after
recomputation. The identities justify the replacements over both fields.

## Moving the lift

For linear maps $U,V$ on different tensor indices,
$$
 (U\otimes I)(I\otimes V)=U\otimes V=(I\otimes V)(U\otimes I),
$$
with the corresponding input and output dimensions for each identity.
This holds for rectangular maps and zero extension. Use it separately
in the three slots. The origin and potential depend linearly on the
input. Thus evaluating them on a sum of outer wires gives the sum of
their evaluations with the same coefficients. The unchanged suffixes
then receive exactly their previous inputs. Count the change in the
forward test just as for the other slots. Unused gates can be dropped.

**Padding correction.** A forward test with $O$ outputs and $I$
live inputs has transpose correction $O-I$ by edge counting.
If an inner step pads side $v$ to $S$, the original separate
corrections at one signed test group include $+v^2$ at the outer
level and $-S^2$ at the inner one. An independently decoded child
can discard the padded outputs. Combining the two stages removes
both terms, so charge an extra $S^2-v^2$ per exchanged group and
coordinate. Padding the full core to $av$ still costs the full
outer bill. Its test uses all $(av)^2$ coordinates before cropping.

Write $w=1$ or $2$ for the real coordinate width. The next two
savings are per coordinate and are **alternatives**. Take the greater
available saving or zero and multiply it by $w$. Apply the exchange
only at the root. The amounts are additional to the ordinary map savings.

### When the branches need different bases

Suppose the outer base $a$ has no binary axes, and put
$v=\lceil s/a\rceil$ at core side $s$. For its isolated terms let
the inner base be $b$ with $j$ common binary axes. Put
$$
 t=2^j\lceil v/(2^jb)\rceil,\quad S=bt,\quad
 H=F_b t^2+3jS^2/4 .
$$
The term $3jS^2/4$ is the [external binary charge](path-depth.md).
Perform these changes and the initial inner map on $X$ wires instead
of $T$ triangles. Form the triangles on $K_b t^2$ coordinates instead
of $v^2$ per wire. Recompute the inner sums for each triangle.
The linear saving is
$$
 (T-X)H - TD_b t^2-C(K_b t^2-v^2)-T(S^2-v^2).
$$
All the other terms retain their original maps and child schedules.

### When the branches have a common initial map

Let $e$ be the number of shared outer paths, $p=r_a-4e$ and $M=p+3e$.
Each four-term path has three distinct signed groups in each slot.
Suppose both branches have the same inner base $b$ and padded side
$S=bt$, with binary depths $i,j$ for isolated and shared terms.
Order their binary axes so the first $m=\min(i,j)$ agree. Use the
narrow cut in **both** bases. Only $K_a$ copies of the common initial
inner map are needed. The remaining outer gates run on $K_b t^2$ entries.
The extra binary axes on one branch can act on the carried inner
coordinates after the outer map, since their indices are separate
from the inner base as well. Their excess cost is
$$
 W=\tfrac34\big(p(i-m)+3e(j-m)\big)(K_b-b^2)t^2.
$$
With $H_m=F_b t^2+3mS^2/4$, subtracting the new bill from the old gives
$$
 (M-K_a)H_m - M D_b t^2
 -(G_a-F_a)(K_b t^2-v^2)-D_aK_b t^2-W-M(S^2-v^2).
$$
In particular the outer recomputations pay the **full widened cost**.
No product changes here. Deeper choices can vary because the original
inner suffix outputs, including all signed coincidences, are preserved.

## Buying fewer products with part of the saving

Use either the earlier [individual leaf replacements](joint-savings.md#spending-a-map-saving-on-larger-replacements)
or the following operation on a larger group. Take one isolated term
or one entire shared path at each of the two bases. Let $k$ be the
number of paths taken, so $k\in\{0,1,2\}$. This Cartesian product
has $4^k$ terms and $3^k$ signed groups per slot. Take all $7^j$
binary words in this branch, where $j$ now denotes its own binary
depth. Require direct real leaves or a complex split into three
direct real leaves of the same side $v_0=2u+f$, $f=0$ or $1$.
Use $q=1$ or $3$ respectively.

Replace the leading cube of side $2u$ by a further binary factor.
Move its external change across the common internal binary expansions.
It acts on disjoint indices from those expansions and commutes with
the real linear split. Leave the split itself in its old position.
The saved real products $z$ and **increase** in linear work $h$ are
$$
 z=q7^j4^k u^3,\qquad
 h=3\cdot3^k\big[q7^j(3u^2+fu)+w4^j u^2\big]-z .
$$
Indeed the external change takes one sum per group per slot and
leading half-block entry, on $4^j$ copies. The internal changes take
three sums per entry after expansion. The three
[inverse changes on the fringe](binary-fringe.md#three-inverse-changes-on-the-fringe)
add $fu$ per slot and group, also after expansion. Transposing the test
removes $z$ merges. Equivalently, at depth $k$ each forward change is
replicated $3^k$ times, while the products and final merge adjustment
carry the factor $4^k$. This agrees with the
[shared decoder recurrence](path-sharing.md#the-cost-of-one-path).

A choice of an isolated term or a path uses disjoint product indices.
There are $r-4e$ isolated choices and $e$ path choices at a base
with $r$ terms and $e$ active paths, before counting the binary words.
Multiplying the two multiplicities gives the number of available
groups of this kind. The common maps up to the second base remain
shared whether the extra bit is selected or omitted. Deeper changes
are identical on the entire group. Hence several group changes add.

At real 16,384, use 8,110,704 groups containing one inner path and
4,402,856 with two isolated terms. They have $(h,z)=(1808,1792)$
and $(752,448)$ respectively. Multiplication gives the last line
of the worked example. The [example file](retained-orders.tsv)
records exact counts and the chosen prefix for fourteen products.
Its dot-separated fields are outer path flag, inner path flag, inner
base, binary depth, leaf side and number of groups. Slashes separate
choices. Any fixed enumeration within one kind works. For each example
the checker also sums the gates in execution order, applying the single
outer transpose correction $R-w(av)^2$ and paying for any exterior
conversion. It checks that this equals the price obtained by subtracting
the two savings from the reference before the extra bit.

## Changing depth before the second map finishes

The initial two-axis construction reaches 1.16% for real
matrices and 0.96% for complex matrices. We choose the two bases,
origins and order of the maps independently of the reference. We can
then deepen all terms in one row of the tensor product while the second
index still has very few coordinates.

### The two interfaces

Use axes $a,b$ and $j$ common binary factors with direct side $v=2u+f$.
The padded order is $N=ab\,2^jv$. For each axis $b=2d$ put
$\epsilon_b=1$ for the pin and $0$ for the free origin. Use its own
standalone charge and rank, $e_b=3(d(d-1)-\epsilon_b)$ paths,
$M_b=r_b-e_b$ groups and $i_b=r_b-4e_b$ isolated terms. Define the
analogous quantities for $a$.

For the free origin $g=0$ the cut parameters are
$$
 F_b=48d^2-2d+28,\qquad K_b=4d^2+8d+7,\qquad
 D_b=12d(d-1)+15d.
$$
Indeed, in each slot the ordinary inputs save $d+7$ gates, the border
saves one, and the margins save four. Drop the two wires $g,2g$ and
the scale aliases involving the pin. The [same checker](triangle_exchange.py)
counts the crossing wires, verifies every signed path and checks the
costs with either choice of origin.

Write $H_b=G_b-F_b+D_b$ for the suffix. Either prefix order reaches
the same $K_a$ by $K_b$ array because the two linear maps act on
different indices. If the first suffix is $a$, the forward cost is
$$
 P_{ab}=\min(F_a b^2+K_a F_b,\ F_b a^2+K_b F_a)+H_aK_b+M_aH_b.
$$
For a change made after both suffixes take the least of $P_{ab}$,
$P_{ba}$ and the two uncut costs $G_a b^2+M_aG_b,\ G_b a^2+M_bG_a$.
For an early change between suffixes pay the actual order.

Let $P$ be this cost. Perform the external binary changes before both
maps. Expand the internal binary words on the $M_aM_b$ groups.
For complex inputs use the [three-point split](eisenstein.md) after
that expansion, charging the exterior conversion once. Before any
extra depth, the bill with $q=1$ real or $3$ complex is
$$
\begin{aligned}
 R_0 &= q7^j r_a r_b v^3,\\
 L_0 &= w\left[P(2^jv)^2+3jN^2/4+3(7^j-4^j)v^2M_aM_b\right]\\
 &\quad+R_0-wN^2+[w=2]\left(3\cdot7^j M_aM_b v^2+9N^2\right).
\end{aligned}
$$
The single transpose correction includes the merges of all repeated
test outputs. A replacement of an entire core or square pays for the
entire padded side before cropping.

### Which fringe inverses can be skipped

A late change acts after both base maps, just before the internal
binary expansions. Keep the earlier values as well. On each
[one-exterior face](binary-fringe.md#three-inverse-changes-on-the-fringe)
there is exactly one interior slot. Each internal binary map copies
four coordinates up to sign and creates three by addition. Thus on
$4^j$ words that interior slot still has its original value available
by direct addressing. For complex data two of the three factors in
that slot project to signed coordinates, so both also have their
original values available. Use the original interior value and raw
opposite vector on this face. The leading cube still uses the changed
value. Keep the inverse correction on all other words and lanes.

For a fixed face the test depends only on the common binary word and
split lane in the interior slot. All terms of the selected group agree
on both, including terms sharing a wire in the opposite slot. Different
faces may use different copy words. No product is added. The earlier
values are live wires in the forward maps, so reversing the test
circuit includes all extra uses in the same transpose correction.

Put $J=q7^j(3u^2+uf)$, $E=w4^ju^2$ and $D=w4^juf$. For $k$ path
indices in a group, the earlier formula therefore improves to
$$
 z_k=q7^j4^ku^3,\qquad h_k=3\cdot3^k(J+E-D)-z_k.
$$
Taking groups in order $k=2,1,0$ gives multiplicities $e_ae_b$,
$e_ai_b+e_bi_a$ and $i_ai_b$.

### Reconstructing part of the first map later

For changes made after both maps, the [delayed triangle and path
identities](polynomial-prices.md#reconstruct-mixed-triangles-after-the-second-map)
further lower the forward price in each suffix order. We also allow
the [mixed scalar identity](polynomial-prices.md#polarization-on-a-family-of-signed-paths)
as a separate test, using the same multiplicities as the late binary
changes. The mixed identity requires commutative real scalar arithmetic.
The 1.13% complex guarantee uses only separate left and right factors.
Including the mixed identity gives 1.28% in the same interval.

### Whole rows

Fix one path at $a$ and take **every** term at $b$. With suffix $a$
first, the extra external binary change can act on the $K_b$ wires
before the second suffix. It commutes with that suffix and is identical
on each repeated group of the first path. There are three such groups
per slot. The internal changes still see $M_b$ groups. Charge all
fringe inverses in this row since the original values after the second
suffix need no longer be available. Hence
$$
 z_{\rm row}=4q7^jr_bu^3,\qquad
 h_{\rm row}=9(M_bJ+K_bE)-z_{\rm row}.
$$
After deepening all double paths, extending a row **replaces** its
$e_b$ double-path changes. Subtract $e_b(h_2,z_2)$ from its bill.
After all $e_a$ rows, $i_ae_b$ single paths and $i_ai_b$ isolated
pairs remain. These sets are disjoint. Exchange the roles of $a,b$
for the reverse order. The [integer checker](interleaved.py) checks
endpoints and the adjacent integers to each crossing in these lists.

### Complex examples

For the first two rows use a pinned 22 and free 30. For the last two
use pinned 26 and free 30. In every case $j=2,v=5$. Select all double
paths, extend $t$ rows, then take $p$ further combinations of an
isolated first term and a second path. They are available independently
of the row count. The program also counts the wires directly with
$3tM_b$ early groups and $9(e_a-t)e_b+3p$ late groups per slot.

| Order | $t$ | $p$ | Reference $L$ | Reference $R$ | New $L$ | New $R$ | Both save at least |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 13,200 | 172 | 5,595 | 1,912,974,088,425 | 1,119,287,767,500 | 1,894,327,682,928 | 1,108,377,683,280 | 0.9747% |
| 13,208 | 172 | 8,525 | 1,927,618,698,089 | 1,131,840,652,236 | 1,909,014,467,012 | 1,120,916,785,296 | 0.9651% |
| 15,600 | 285 | 5,287 | 3,003,984,222,175 | 1,753,769,020,500 | 2,974,524,140,468 | 1,736,569,802,352 | 0.9807% |
| 15,612 | 286 | 2,989 | 3,033,209,142,847 | 1,780,072,123,284 | 3,003,845,414,672 | 1,762,839,685,488 | 0.9680% |

These examples use the recorded minimizer from the earlier table,
keeping its exact rim. The all-ties check uses the simpler sequential
prefixes. The stronger interval bounds use the delayed formulas above.

## Keeping all reference ties

Let $F_w(s)$ denote the least total price of a square **without**
a border, including the exterior conversion when required. Compute
the [path-depth recurrence](path-sharing.md#optimizing-a-child-when-a-product-can-cost-more-than-one)
for each coordinate mode with the [current reference maps](double-lift.md#what-is-compared).
The weight at path depth $k$ is $3^k(L+R)+2(4^k-3^k)R$.
Store a bit for **every** minimizing choice. Within each region
$[l,h]$ with $h\le2l-2$, a square step of side $d$ and child side
$v$ contributes its offer at $\min(dv,h)$. Take backward minima,
unioning bits on a tie. An offer extended beyond its true interval
cannot win there. For the same step at a smaller child side the
child prices cannot increase and the positive net map charge strictly
decreases. Both properties are checked. Include the direct,
conversion and rectangular branches separately. A direct scan checks
prices and masks for the first 2,048 sides available at every depth.

At each state reconstruct lower and upper bounds on its product
contribution, a guaranteed map saving and counts of available direct
leaves indexed by side and path depth. At a real direct leaf of
side $v$ the contribution is $4^kv^3$ products, and a direct
Cartesian leaf has four copies. A conversion has three real children.
For a square with $r$ child calls and $u$ paths including binary
multiplicity, take $r-4u$ ordinary children and $u$ representatives
one depth deeper. Product replication is already in the leaf factor.
The map saving combines the local savings with those of the ordinary
children and three times that of each representative. Rectangular
steps use the 15 and 60 children and the [rectangular saving](hk-gauge.md).

At a tie take the smallest and largest product counts, the least
saving and the componentwise minimum of the leaf counts. All these
bounds therefore hold together for any one minimizer. Partial path
sharing at a tie also obeys them by linearity between the endpoints.
The new exchange and group rule use only uniquely determined root
and relevant child steps. The grouped leaves also require unique
direct or split decisions. No branch gets an exchange charge deduced
from another branch's product count.

For upper bounds $L_*,R_*$ on the two reference counts, a saving
$(x,y)$ is sufficient at fraction $\delta$ if
$$
 x\ge\delta L_*,\qquad y\ge\delta R_* .
$$
Starting with the guaranteed map saving, test prefixes in increasing
order of $h/z$. The code checks integer counts around the intersection
of the two fractional savings or uses an endpoint. It only needs a
feasible prefix. For a replacement of the whole core with counts
$(a,b)$ and reference core product range $[r_-,r_+]$, use
$x=F_w(s)-r_+-a$ and $y=r_--b$. In particular both gains must
come from the same candidate. Core replacements keep the rim. For
a replacement of the entire square, use the full minimizing price and
its full product range instead, and charge no separate rim.

## Verifying the orders

For $256\le n\le16{,}384$ the checker reads only the order, field
and control price columns from the [earlier table](selected-pairs.tsv).
It finds **every** placement at or below that price and requires the
minimum to equal it. For rim thickness $h>0$, core $s=n-h$ and tile
$b$, write $X=\lceil n/b\rceil$, $Y=\lceil s/b\rceil$ and
$Z=\lceil h/b\rceil$. The number of tile calls and merges are
$$
 B=Z(X^2+XY+Y^2),\qquad J=(Z-1)X^2+Z(X+Y)(Y-1).
$$
The price is $F_w(s)+wn^2+B F_w(b)+wJ b^2$. At fixed thickness
use the left end of a tile interval for $F_w(b),b^2$ and the right
end for $B,J$ to bound it below. For thickness intervals use the
area bound below. Prune only on strict excess.

For each attaining placement add the product ranges of core and
tiles to get $[r_0,r_1]$. Use $L_*=C-r_0,\ R_*=r_1$ for its
total price $C$. Besides the two leaf rules, allow the [partial pairs
and cycle constructions](selected-pairs.md) on the core. From 3,500
also try the two independent origins on the core or entire square.
Take $v\in\{4,\ldots,10\}$, $0\le j\le4$, even $14\le a\le b\le50$,
and the least even $b$ covering the requested side at fixed $a,j,v$,
with at most 4% padding per dimension. This restricted list suffices.
The check
covered 19,957 real and 16,510 complex placements. Real and complex
orders with multiple minimizing placements numbered 2,226 and 381.
The number of orders where tied minima can have different product
counts was 82 and 486 respectively.

### Bounding all possible rims at larger sides

For $N=500{,}000$ define
$$
 D(h)=10^{-6}\min_{1\le b\le N}
 \left\lfloor 10^6\lceil h/b\rceil F_w(b)/b^2\right\rfloor.
$$
This is nondecreasing. Each tile contributes its value at the right
end of each constant interval in $h$. Backward minima give $D$.
Ignoring nonnegative merges and rounding down the two long axes
gives a lower bound on the rim charge
$$
 wn^2+(n^2+ns+s^2)D(h).
$$
For a thickness interval at fixed $n$, take the smallest core and
the smallest thickness separately.

For $16{,}384<n\le N$ every possible core has $s\ge14{,}337$.
Group consecutive core sides $[l,u]$ with unchanged minimizing public
modes, internal root prices and masks. The product ranges, leaf
counts and forward savings are constant on this interval. Indeed
the child side of a fixed minimizing square cannot change without
strictly changing its price. The rectangular price strictly increases
if any of its rounded dimensions increases. The direct and conversion
prices increase strictly. The public exterior fee can still change.

To bound the full order for such a core, start at
$H=\min(\lfloor u/7\rfloor,N-l)$. For
$h_0=\lceil15H/16\rceil$, all thicknesses $h_0\le h\le H$
cost at least the core price $F_w(l)$ plus the displayed rim bound
at $s=l$, $n=l+h_0$, $h=h_0$. If this exceeds
$F_w(\min(N,u+H))$ they cannot minimize, since a full square is
available. Set $H=h_0-1$ and continue while possible.
At termination put $U=F_w(\min(N,u+H))$.

The surviving full plans have total cost at most $U$. Each rim uses
at most two thirds of its cost in products by the
[linear-work bound including scalar tiles](joint-percentage.md#trading-some-of-the-savings-for-products).
Thus for the core product range $[r_-,r_+]$ use
$$
 L_*=U-r_-,\qquad R_*=r_++\lfloor2(U-F_w(l))/3\rfloor .
$$
A whole-core replacement here must fit $u$ and uses the conservative
linear price $F_w(l)-r_+$. Dropping dominated padded grids preserves
the two inequalities. These are the worst certified savings on the
resulting intervals, rounded down in parts per million.

| Core side | Real | Complex |
|---|---:|---:|
| 14,337–32,768 | 8,310 | 5,939 |
| 32,769–65,536 | 4,987 | 4,128 |
| 65,537–98,304 | 5,334 | 4,115 |
| 98,305–131,072 | 5,433 | 5,678 |
| 131,073–500,000 | 10,174 | 41,047 |

The first four rows give at least 0.40%. At $n\ge150{,}000$ the
core side is at least $7n/8>131{,}072$. The last row and the
[unbounded grid proof](joint-percentage.md#large-orders-from-500000)
give the 1% conclusion.

### The grids and powers of two

For clarity, the grid offers can be priced independently. Use the
[24-row torsor grid](live-fibres.md) on 24 independent multiplications
of side $z=t^3$, of rank $\rho$ and linear charge $\ell$. A square step
of side $d$, rank $r$ and improved independent linear charge $a$
gives $x=dz$, $R=\lceil r/24\rceil\rho$ and
$L=az^2+\lceil r/24\rceil\ell$. Pay for a full final group.
One more binary axis changes $(x,L,R)$ to
$(2x,4L+12R+3x^2,7R)$. The three external basis changes use
$3x^2$ gates, the three internal maps use $9R$, and transposition
accounts for the remaining $3R$. At point side $k$ the resulting
padded side is $kx$. The pairs of bills are
$$
 \begin{aligned}
 \text{real}\quad &((L+R(k-1))k^2,\ Rk^3),\\
 \text{complex}\quad &((2L+R(3k+1))k^2+9(kx)^2,\ 3Rk^3).
 \end{aligned}
$$
The second line uses the [encoded split](eisenstein.md) at the
points and Cartesian coordinates at the interface. The checker
generates a finite set of offers. Feasibility of an offer is enough.

For powers through 16,384 the placement check directly enforces
the stated power thresholds. At 32,768 in both fields and 65,536
real, the [examples](retained-orders.tsv) attain the full reference
minimum with unique placement and fixed reference product count.
They save at least 1.6118%, 1.1287% and 1.0308% respectively.
For the remaining powers below 150,000 use the following grids,
with the rank-48 step of side four. The checker scans the border
minimum and every attaining placement, including product ranges.

| Field | Order | $t$ | Added binary axes | $k$ | Padded side | Savings in both counts at least |
|---|---:|---:|---:|---:|---:|---:|
| Complex | 65,536 | 8 | 2 | 8 | 65,536 | 2.1501% |
| Real | 131,072 | 13 | 0 | 15 | 131,820 | 8.4747% |
| Complex | 131,072 | 14 | 1 | 6 | 131,712 | 16.4374% |

The complex 65,536 grid is stronger than the nested example at that
order. The latter is retained to illustrate the effect of the exchange
by itself with grouped replacements.

## Reproduction and limits

Run from this directory, one process at a time. The two finite-range
checks use integer comparisons. The example check also reconstructs
the selected groups and requires byte equality with the table.

~~~sh
python3 -B -S triangle_exchange.py
python3 -B -S check_postpone.py
python3 -B -S check_polarization.py
python3 -B -S interleaved.py
python3 -B -S retained_orders.py small
python3 -B -S retained_orders.py large
python3 -B -S retained_orders.py examples
~~~

The infinite part uses the existing [grid certificate and its
reproduction instructions](joint-percentage.md). The argument extends
the [earlier two-lift calculation](double-lift.md#why-exchanging-the-two-lifts-saves-operations)
to the changed pinned maps and to branches with different child
formulas. The guaranteed fractions concern these prescribed arithmetic
bills. They do not establish an optimal rank, a smaller matrix
multiplication exponent, floating-point stability or GPU speed.
