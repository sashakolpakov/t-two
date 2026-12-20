# Comparing costs at a fixed product count and after reoptimization

The [table](sheared-orders.tsv) contains two distinct comparisons for
each integer order 1 through 4,096. Both use exact real arithmetic for one
dense matrix multiplication. Complex inputs and outputs are Cartesian.
Each addition, subtraction, nonunit scale and real variable product costs
one. Signs and copies are free. The [control](double-lift.md#what-is-compared)
optimizes 179 square steps, rectangular recursion, classical stopping,
path sharing, coordinate choices and a tiled border. It includes 28 LITA
bases with optimized linear maps. These bills describe circuits.
Elapsed time, data movement and floating-point accuracy are unmeasured.

## Same recursion and same product count

For the selected control circuit keep every branch, rank, padding decision,
coordinate mode and border. Substitute the new [pinned maps](fixed-origin.md),
[small square maps](finite-prices.md#which-steps-can-be-improved-immediately),
[coupled binary circuit](mixed-binary.md) and
[rectangular maps](hk-gauge.md). The **matched** column charges the result.
This isolates changes in linear work. The product column beside it applies
to both the control and matched circuits.

At a square node with $r$ products, $u$ selected paths and child side $v$,
the change in total charge is
$$
 w(a-a')v^2+(r-4u)D_0+3uD_1.
$$
Here $a-a'$ is the change in the node's map charge before sharing.
The path rebate is unchanged. $D_0,D_1$ are the reductions in the ordinary
and shared child circuits. The coefficient three follows from the
[path cost](path-sharing.md#the-cost-of-one-path) $3C+2R$ before its
rebate with $R$ unchanged. For a rectangular node use the change
$wx(2y-x)$ and $15,60$ copies of the two child reductions.
A three-real conversion triples the child reduction. At the border add
the core reduction and the tile reduction times the number of tile calls.
Every assembly and conversion price stays in the bill.

**At every integer order 256 through 4,096 the matched circuit saves at
least $2wn^2$ real operations at the same product count.** The checker
rebuilds the control tables, decodes each selected tree using the recorded
core and tile, and verifies its original cost and products. In particular
at $n=256,512,1024,2048,4096$ the reduction is exactly
$2880w(n/32)^2$. The separate [all-order theorem](pinned-prices.md)
works with every multiplication price, allows a change of tree, and
guarantees nonincrease of the product count.

## Moving the inverse face corrections through a base

The **reoptimized** column also admits the [free origin](zero-section.md)
with the [block shear](edge-shift.md), new placement of the conversion,
[translated partial layers](cropped-maps.md) and the following extra
circuits. The product count can rise or fall.

Use a pinned or free LITA base of side $d$, rank $r$, linear price $a$
and $e$ paths. Write $n=dt$ and choose
$$
 m=2^i,\qquad t=mv,\qquad v=s+h,\qquad s=2^j k,\qquad h>0.
$$
Use $i$ binary levels on the whole inner side. Inside each $v$ block use
$j$ further levels only on the leading $s$ square. Both external changes
commute with the LITA maps because they address separate digits. The
second is extended by the identity on the fringe, identically at each
outer address. For a contraction with one exterior label the opposite
vector on its face receives the [inverse transpose](binary-fringe.md).
The three slots share this convention, so the contraction is unchanged.
Two or three exterior labels require only unmodified entries. A repeated
signed LITA output agrees at every inner address. Its internal computation,
including the fringe, can therefore be shared.

Write $B=(3^j-2^j)kh$. For one tail, let $E,I$ denote the three external
and internal forward charges, $P$ the term count and $G$ an upper bound
on final directions in each slot. They are
$$
\begin{aligned}
 E&=3(it^2+j(ms)^2)/4,\\
 I&=3\left((7^i-4^i)v^2+7^i[(7^j-4^j)k^2+B]\right),\\
 P&=7^i(7^jk^3+v^3-s^3),\\
 G&=7^i(7^jk^2+v^2-s^2+B)=t^2+I/3.
\end{aligned}
$$
Indeed each inner child needs at most $7^jk^2$ leading directions,
$v^2-s^2$ untouched entries and $B$ new pairs on its opposite face.
One can keep raw directions while adjoining a third signed direction
to each binary pair, giving $3^j-2^j$ extra directions per length-$2^j$
vector. No reuse across different child copies is presumed.

Let $M=r-e$ and $L=d^2E+(a-r+d^2)t^2$. The external interface still has
$t^2$ positions per slot. In the [composition formula](cropped-maps.md#inserting-an-outer-multiplication)
the three-real change before the inner maps costs $4t^2$ per group,
or at most $4G$ after them, or $3G$ in encoded coordinates plus a
single conversion at the outer interface. Transposing the entire test
once gives
$$
\begin{aligned}
 C_R&=L+MI+2rP-n^2,\\
 C_C&=2(L+MI)+6rP-2n^2+
 \min\{M(I+4t^2),4MG,3MG+9n^2\}.
\end{aligned}
$$
The real product counts are $rP$ and $3rP$ respectively.
For example take the free base $(d,r,a,e)=(40,26370,186693,1140)$.
At order 3,920 choose $(i,j,k,h)=(1,3,6,1)$. Then $t=98$,
$(E,I,P)=(27939,234927,568015)$ and the real bill is 37,468,763,802,
including 14,978,555,550 products. At 1,960 choose $(0,3,6,1)$.
The complex bill is 16,148,104,896, including 6,419,380,950 real products.

The checker tries $0\le i\le5$, $1\le j\le5$, all positive $k,h$
as above and all 56 single LITA rows through order 4,096. Per fixed
$t$, an offer with no greater $P,E,I$ suffices to replace a dominated
one since $G=t^2+I/3$. Every standalone tail charge is checked against
the [separate enumeration](binary_fringe.py). A table entry beginning
with “inside” lists the zero-based menu row followed by $i,j,k,h$ and,
when complex, the minimizing conversion index starting at zero. Other
tags use the [earlier table conventions](cropped-maps.md#finite-comparison).

## Equal-price results

Every order from 256 through 4,096 has weight one here. These 3,841
orders per field isolate the above menu, before the earlier grid and
two-lift options.

| Field and rule | Lowest saving | Median | Highest saving | Orders saving at least 1% |
|---|---:|---:|---:|---:|
| Real, same tree | 0.0874% at 3,970 | 0.1720% | 1.0727% at 264 | 3 |
| Real, reoptimized | 0.1182% at 3,970 | 0.3461% | 4.1924% at 3,920 | 625 |
| Complex, same tree | 0.0630% at 3,717 | 0.1237% | 1.1597% at 3,375 | 99 |
| Complex, reoptimized | 0.0754% at 4,096 | 0.2485% | 4.1818% at 1,960 | 624 |

The reoptimized choice reduces the product count in 845 real and 820
complex cases. In the other cases it may spend additional products to
save linear work. The matched choice never increases products.

**With the [previous grid and exchange proof](double-lift.md), real
savings are at least 0.1% from order 194 and complex savings are at
least 0.0829% from order 12, at every integer order with no upper cutoff.**
In the new menu the minimum real fraction from 194 through 3,687 is
$35821205/26989867696$ at 3,473. The minimum complex fraction from 12
through 3,656 is $72253440/87088006913$ at 3,589. Beyond these intervals
the previous proof gives at least 0.1% in both fields. It gives at least
2% at every power of two from 2,048. Both proofs use the same control.
The equal-price fractions allow the product count to change.

Run the following from this directory, sequentially.

~~~sh
python3 -B -S practical_orders.py
python3 -B -S sheared_orders.py
~~~

The first verifies the earlier control and table. The second reconstructs
its selected circuits and checks every new row against the saved bytes.
The [pinned proof](pinned-prices.md) and [block shear](edge-shift.md)
supply the local verification commands. The
[compact-grid test](compact-grid.md) records one unsuccessful approach
to reducing the two middle sizes.
