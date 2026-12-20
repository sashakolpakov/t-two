# Simultaneous reductions at practical orders

For each integer $n$ from 256 through 4,096 choose the [recorded
equal-price control](sheared-orders.md) with counts $C$ for total real
operations and $R$ for real variable products. For each candidate $(A,B)$
compute
$$
 \sigma=\min\{(C-A)/C,(R-B)/R\}.
$$
Maximize this score over the offers below with ties broken by smaller $A$
then smaller $B$. Each selected pair comes from **one circuit**. Counting
a product in both columns does not charge it twice in the total.

| 3,841 orders per field | Lowest score | Order | Median score | Orders with both savings at least 1% |
|---|---:|---:|---:|---:|
| Real | 0.05689% | 3,691 | 0.58560% | 1,632 |
| Cartesian complex | 0.03904% | 3,682 | 0.48561% | 1,485 |

At all five powers of two in the range, the same selected circuit saves
at least 0.49% of total operations and 2.49% of products in both fields.
The [theorem for all orders from 231](joint-percentage.md) gives uniform
percentage bounds and covers every tie of the control. The finite table
compares to the recorded choice at ties. Both results concern arithmetic
only. The two optimizers have different menus. A product-only baseline,
measured throughput and numerical stability are separate questions.

## When linear operations and products must both decrease

The final three columns give a separate selection with the same reference.
Maximize the smaller reduction in $L=C-R$ and $R$. A reduction of at
least $\delta$ in both counts gives at least $\delta$ in every weighted
bill $pL+qR$ for $p,q\ge0$, $p+q>0$. This keeps both circuits fixed.
It says nothing about an optimizer choosing a different reference at
a different price.

| 3,841 orders per field | Lowest score | Order | Median score | Orders with both savings at least 1% |
|---|---:|---:|---:|---:|
| Real | 0.05689% | 3,691 | 0.21950% | 805 |
| Cartesian complex | 0.03874% | 3,685 | 0.14920% | 704 |

At real order 1,024 the baseline has 535,427,392 linear gates and
355,747,840 products. The two-depth circuit needs 539,005,568 linear
gates and 346,866,688 products. Its total is lower, but charging linear
work alone would reverse the comparison. The last columns instead select
533,647,424 linear gates and 354,565,120 products. At order 4,096 both
selections give the same cycle in both fields.

## Spending a map saving on larger replacements

Reconstruct the control core and border from [practical-orders.tsv](practical-orders.tsv).
At every node apply the rank-preserving [matched maps](sheared-orders.md)
and the additional [pinned sums](path-sums.md). Let $G$ be the saving.
A leaf of side $v$ at depth $k$ here means a direct real multiplication
below $k$ **shared four-term paths**. Depth counts no other steps. An
ordinary Cartesian leaf can always use four real leaves plus two additions
per output without changing its bill.

Within a path choose one representative child and make identical changes
to its four copies. An independent child can be changed separately.
Iterate that rule, so one decision at depth $k$ affects $4^k$ occurrences.
By the [shared decoder formula](path-sharing.md#the-cost-of-one-path),
a local change $(\Delta C,\Delta R)$ then costs
$$
 \left(3^k\Delta C+2(4^k-3^k)\Delta R,\quad 4^k\Delta R\right)
$$
at the root. Indeed the one-step change is $(3\Delta C+2\Delta R,4\Delta R)$,
and all rebates stay fixed. Decisions within the representative are
independent, since each copy receives the whole modified circuit.

For $v\ge2$ use $l=\lfloor v/2\rfloor$ and replace the leading cube of
side $2l$ by one binary level with direct children. Keep any remaining
contributions classical. With $D(l)=(2l-1)l^2$ the charge change is
$7D(l)+15l^2-D(2l)=(12-2l)l^2$, with $l^3$ fewer products. Consequently
one decision removes $p=4^k l^3$ products for $a=12\cdot3^k l^2-2p$
additional total operations.

Start at $(C-G,R)$. Visit decisions in increasing order of $a/p$.
Keep the endpoint of all nonpositive charges. Within a group of positive
charges the two fractional improvements vary linearly in opposite
directions. Test the two integer counts around their crossing if it
falls inside that group, otherwise continue to the next group.
For the separate selection, also sample crossings within groups of
nonpositive total charges. Saving a product can still require more linear
work. Both scores have the same crossing because equal fractional savings
in the total and products imply the same fraction in the linear work.
This constructs witnesses without asserting integer optimality.
These leaf offers alone save at least 0.050% real and 0.035% complex
in both counts throughout the range.

## Reading and reproducing the record

[The table](joint-savings.tsv) reports control, leaf and selected counts
and the choices for both candidates. It appends the linear count,
product count and choice from the separate selection. The [checker](joint_savings.py)
reconstructs both reference counts and the earlier matched saving at
each order. It pays the $9s^2$ external conversion when an encoded
complex square of side $s$ is used, including for each border tile.
All score comparisons and thresholds use integers or rational numbers.

* **leaf** is followed by one or more groups $v.k.i$, meaning $i$
  replacements in the group $(v,k)$ described above.
* **prior** uses the reoptimized circuit in the same row of
  [sheared-orders.tsv](sheared-orders.tsv). Its core and tile choices
  are recorded there.
* **path** gives $b,\epsilon,i,v$ in [the two-depth construction](path-depth.md)
  with one extra step, $k=\lfloor v/2\rfloor$ and $h=v\bmod2$.
  The two-depth calculation excludes border-sum reuse.
* **cycle** gives $t,k,h,a,b$ and the nested-set flag for a
  [cycle with selected lanes](lane-grid.md). The flag is 1 for nested
  sets and 0 for disjoint sets. At $h=0$ there is no digit cut.
* **core** preceding a path or cycle replaces only the chosen core.
  Its original border bill remains unchanged.

The search uses both depth variants at all 28 even bases, $0\le i\le6$
and $3\le v\le15$. Cycles use $10\le t\le22$, $3\le k\le9$,
uncut or with one restricted lane, $1\le a\le4$ and $a\le b\le t-2$.
For disjoint cuts also require $a+b<t-1$. For both families retain
sides through 4,096. Every larger available side may serve a smaller
target by zero padding, paying the entire larger bill. Removing a
dominated pair for a given target cannot lower its best score.

~~~sh
python3 -B -S joint_bound.py
python3 -B -S joint_savings.py
~~~

The second command requires a byte match with the complete table. It
expands counts symbolically and allocates no matrices of the target
sizes. See [the path tests](path-depth.md) for the separate signed-wire
and dense integer checks.
