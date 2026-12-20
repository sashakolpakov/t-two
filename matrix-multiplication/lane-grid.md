# Different digit sets inside one cycle

At order 3,456 the [uniform cycle](aligned-maps.md) costs 24,860,002,392
real operations. Cutting a single lane instead costs **24,856,364,568**.
Most of the gain over the separate [sheared recursion](sheared-orders.tsv)
already comes from the cycle. The smaller difference between these two
cycle prices measures the effect of changing the cut.

## Splitting a leaf index

Use the [six-label cycle](cycle-eight.md) with digit length $t$ and
classical point side $k$. Each row, inner or column index consists of a
block bit, an ordered digit pair and a lane in $[k]$. In the same $h<k$
lanes of each index remove $X\times Y$ from **both** blocks. Take $a=|X|$,
$b=|Y|$, with $X,Y$ either disjoint or $X\subseteq Y$. Use only ordinary
symbols for these sets and reserve at least one unmarked ordinary symbol.
The resulting side is
$$
 n=2(kt^2-hab).
$$
For instance $t=17,k=6,h=1,a=1,b=6$ leaves five lanes of 578 indices
and one of 566. The uniform cut drops one pair per block in every lane.

This is a restriction of the original matrix multiplication tensor.
Insert zeros at excluded indices on all three axes, including the test.
For a fixed lane triple the two occurrences of each index agree on its
allowed set. The original mixed-term cancellations therefore survive.
At an ordinary physical symbol the section simply reads the corresponding
digit up to sign. A restricted index on a leaf is dead if its two ordered
labels hold a pair from $X\times Y$. Keep exceptional sum symbols even
when their values could simplify. This gives a safe upper bound.

## Charging the three slots

The [checker](lane_grid.py) visits $6^6$ class patterns. The first three
classes are the exceptional symbols. Classes 3 and 4 are $X$ and
$Y\setminus X$, respectively. Class 5 has the remaining $u$ ordinary
symbols. Multiply their multiplicities along the six labels. For each
of eight lane types, bit $i$ marks a restricted lane of the index whose
pair $O_i$ is omitted by slot $i$. In each slot keep the leaves that pass
its original section-zero test and both of its active index tests.

* A scalar contraction is needed only if all three slots have a live
  leaf. Weight the type with $j$ restricted lanes by $h^j(k-h)^{3-j}$.
  The sum is the real product count $P$.
* To count addresses for one slot, fix its two lanes and let the third
  lane be full. Restricting that third lane can only remove contractions,
  and at least one full choice exists. Use $h^j(k-h)^{2-j}$ for this
  two-lane type. The count $D$ is the same in the three slots by cyclic
  permutation of labels, slots and lane indices.
* At each address add the two nonempty stars if both occur. Within a
  star with $m>0$ leaves charge $m-1$ once at its projected address.
  Filling the omitted center with an unmarked symbol preserves the star
  and can only help the other slots. Count class 5 at that center with
  multiplicity one. Call the combined sum per slot $J$.

Keep the [full pruned transforms and odd weight copies](aligned-maps.md)
for each lane pair. With $z=t-1$, $o=t\bmod 2$, the sum for all three
forward transforms per lane pair is
$$
 T=4(3z+2o)((t+1)^4-t^4)+8o(t+1)^4-12z(13+8z+z^2).
$$
Subtract the [address aliases](cycle_alias.py) in the uncut form for
$(k-h)^2$ full lane pairs. On the rest use the disjoint-cut alias bound
when the sets are disjoint, and take zero rebate for nested sets. Every
wire in a disjoint-cut reuse certificate survives when either active
lane becomes full. A full third lane supplies a completion. Use the
[unshifted odd-weight rule](cycle_weights.py) throughout. Write $F$ for
$k^2T+3J$ less these rebates.

Each point output is a dot product over its surviving contracted lanes.
The total cost of all such dots is $2P-D$. Test transposition adds
$D-n^2$ to the forward charge after unused gates are deleted, since the
outputs span the full $n^2$-dimensional matrix space. Thus the real bill
is $C=2P+F-n^2$.

For complex data use $3P$ real products. A three-product split at the
outer interface gives $3C+5n^2$. Alternatively perform both input and
test maps on two coordinates, giving $2(F+D-n^2)$. Three real dot
families cost $3(2P-D)$. The Cartesian split needs a sum at each input
address and three output operations per dot. The [three-point
coordinates](eisenstein.py) require only two output operations per dot
and $9n^2$ exterior operations. Hence take the minimum of
$$
 3C+5n^2,\qquad 6P+2F+4D-2n^2,\qquad 6P+2F+3D+7n^2.
$$

## Selected orders

The table compares total real arithmetic separately for real and
Cartesian complex inputs. Both reference columns are the reoptimized
prices in [sheared-orders.tsv](sheared-orders.tsv). These examples use
$h=1$ and nested sets except for the two marked disjoint cuts. They
are individual placements with no search over borders or recursion.
The order 3,328 example loses in both fields.

| Order | $t,k,a,b$ | Real cycle | Real reference | Complex cycle | Complex reference |
|---:|:---|---:|---:|---:|---:|
| 3,024 | 16,6,2,12 | 17,733,241,090 | 18,058,116,024 | 52,717,096,176 | 53,734,496,040 |
| 3,168 | 20,4,1,16 disjoint | 19,840,423,888 | 20,583,813,960 | 58,863,688,464 | 61,249,044,888 |
| 3,328 | 17,6,7,10 | 24,153,522,311 | 23,671,956,992 | 71,894,389,151 | 70,374,302,208 |
| 3,424 | 17,6,2,11 | 24,739,087,880 | 25,865,283,168 | 73,520,020,568 | 76,402,622,376 |
| 3,440 | 17,6,1,14 | 24,796,418,267 | 25,865,283,168 | 73,669,653,515 | 77,081,221,152 |
| 3,456 | 17,6,1,6 disjoint | 24,856,364,568 | 25,865,283,168 | 73,833,781,992 | 77,082,214,176 |
| 3,520 | 16,7,4,8 | 27,206,990,501 | 27,383,025,800 | 80,978,730,703 | 81,519,541,400 |
| 3,584 | 19,5,1,13 | 27,556,565,190 | 28,736,727,866 | 81,811,207,286 | 85,703,083,431 |
| 3,600 | 19,5,1,5 | 27,617,048,086 | 29,548,881,972 | 81,968,374,150 | 87,149,286,200 |

Run `python3 -B -S lane_grid.py` to check both pattern counts against
the full-cycle bills at $h=0$ and print field, order, real products,
total operations, reference and signed saving. These are arithmetic
bounds only. They do not measure execution time or memory traffic.
