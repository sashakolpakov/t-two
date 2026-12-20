# Two cross terms can cancel in one matrix product

**Can the repeated blocks of one dense matrix pair do something unavailable to an independent batch?** Yes. In the balanced six-coordinate construction, forbidding every unintended partition allows at most six rows. Eight rows suffice for all eight classical block products of one matrix pair if two unintended partitions are allowed to cancel. Each of the two by itself would give an error.

**Does the explicit correction circuit below reduce the product count against the recursive reference?** No. A finite classification and an induction rule out a strict win at any order within the class specified below. In particular, trying different row choices in this class cannot repair the shortfall. This conclusion is about the count charged by these constructions. It gives no lower bound for unrestricted matrix multiplication.

A [different choice of sections](weighted-sections.md#what-changes-on-six-labels) uses one weighted grid and recovers a 2.313% reduction at 338. Its maps and evaluation rule lie outside this classification.

## The comparison that changes the conclusion

For one dense product of order $n=2t^2$, put $m=t+1$. The construction uses
$$
R(t)=m^6+6m^5-m^4
$$
input-dependent bilinear products over $\mathbb C$. Each entry in the table uses this cost unit. Linear maps are free on both sides. The square column uses the [recursive base menu](order_cover.py), including the LITA bases. The next column gives that menu the additional option of peeling just two rows and columns using the [Hopcroft–Kerr rectangular formula](https://epubs.siam.org/doi/10.1137/0120004). Even this limited reference suffices.

| Order | Square recursion | With optional two-wide remainder | Six-coordinate construction |
|---:|---:|---:|---:|
| 128 | 680,640 | 680,640 | 879,174 |
| 242 | 4,383,840 | 4,251,392 | 4,458,240 |
| 338 | 10,848,432 | **10,668,848** | 10,718,064 |
| 512 | 31,593,040 | 31,593,040 | 32,573,190 |
| 578 | 44,632,752 | 43,437,624 | 45,244,656 |
| 2,048 | 1,405,833,732 | 1,405,833,732 | 1,525,094,406 |
| 8,192 | 67,480,019,136 | 67,480,019,136 | 82,362,783,750 |

At 338, square recursion alone suggests a saving of 130,368. Including the two-wide option reverses the comparison. The six-coordinate formula costs **49,216 extra products**. All figures are upper bounds from explicit algorithms. Stronger comparison menus can only reinforce the negative conclusion. No timing or numerical claim is involved.

## The identity

Use the centered sections and repeated-coordinate corrections of [Solomonik and Bläser](https://arxiv.org/pdf/2610.26563v2#page=29) on six cyclic torsors, each with $m$ points. Give each torsor a common origin $o$ and $t$ other points indexed by digits. Use
$$
P_a=\delta_a-\delta_o,\qquad Q_a=\delta_a-\mathbf1/m,\qquad E_a=\delta_a.
$$
Both $P$ and $Q$ sum to zero. Pairing $P_a$ against either $Q_b$ or $E_b$ gives $\delta_{ab}$. These identities also hold over a field in which $m$ is invertible.

Use the three slots $X,Y,Z$ in the pairing $\sum X_{ik}Y_{kj}Z_{ij}$. Write the outer column, row and inner bits as $c,b,h$ and encode them by $c+2b+4h$. The input blocks are $X_{bh},Y_{hc}$ and the output test block is $Z_{bc}$. In particular, the slot numbered $s=0,1,2$ ignores bit $s$. Each block has side $t^2$.

| Row | Code | Omit in X | Omit in Y | Omit in Z |
|---:|---:|---|---|---|
| 0 | 0 | 01 | 23 | 45 |
| 1 | 3 | 02 | 14 | 35 |
| 2 | 2 | 12 | 34 | 05 |
| 3 | 1 | 03 | 25 | 14 |
| 4 | 6 | 04 | 15 | 23 |
| 5 | 5 | 34 | 05 | 12 |
| 6 | 4 | 15 | 24 | 03 |
| 7 | 7 | 35 | 01 | 24 |

Call the three omitted pairs $U,V,W$. Use $V$ for row digits, $W$ for inner digits and $U$ for column digits. Omitted coordinates carry the constant one. The ordering of the two digits of a matrix index must agree in both slots that use it.

The two extra triples of row numbers, in slot order, are
$$
A=(0,6,1),\qquad B=(3,4,7).
$$
Use the permutation $\sigma$ taking $(0,1,2,3,4,5)$ to $(3,0,5,2,1,4)$. In rows outside $B$ read each digit pair in increasing order. In row $B_s$ read each pair in the order obtained by applying $\sigma$ to the ordered pair in row $A_s$. The table has exactly the necessary pair sets. Sorting again after this permutation would change the contraction.

For each row and label assign $P$ to the earlier of its two active slots and $Q$ to the other, subject to two rules.

* If the row is $A_s$ or $B_s$ and slot $s$ is active, assign $P$ to that slot.
* In rows 6 and 7 replace the section on coordinate 0 in slot $X$ by $E$. Its partner uses $P$ in both cases.

Negate the $X$ and $Y$ factors of row 0, so all diagonal products retain positive sign. In each slot sum the eight encoded blocks. Form the trilinear contraction of the three sums over the full grid. For each coordinate $j$ subtract $m$ times the contraction on the five other coordinates, retaining in each slot only the rows omitting $j$. Transposing the full $Z$ map gives the bilinear matrix algorithm.

### Why the mixed terms disappear

The [checker](paired_six.py) examines all $8^3$ row choices. The following partition uses the tests in the order shown.

| Reason | Choices |
|---|---:|
| A label is omitted twice and the remaining section is centered | 444 |
| A label is omitted three times | 58 |
| All three rows agree | 8 |
| Disjoint unintended choices $A,B$ | 2 |

A term in the first group is zero in the main contraction and every correction that contains it. In the second group exactly one coordinate is omitted three times. The main sum over it is a factor of $m$, canceled by that coordinate's correction. The counts by coordinate are $8,8,11,8,11,12$. For the diagonal group the pairings recover the eight products in the ordinary block multiplication formula.

The last two terms are the point of the construction. For each $s$, the codes of $A_s,B_s$ differ by $2^s$, so the slot sees the very same matrix block. Their ordered active coordinates correspond under $\sigma$, and the selected slot always uses $P$ on them. Relabeling the six summation coordinates therefore identifies the two contractions before signs. Only the first one contains the negated $X$ factor of row 0. Their sum is zero. This requires only the three matched block arguments. No exchange of matrix factors occurs.

The $j=5$ correction has just rows 6 and 7 in its $X$ slot. Both vanish at the origin on coordinate 0. This deletes exactly $m^4$ multiplications from that correction and proves the stated price.

## Scope and finite optimality

We consider the following restricted class for $t\ge 1$.

1. Use eight distinct ordered partitions into three pairs, with eight distinct pairs in each column. Assign the eight classical block triples bijectively. Retain the individual diagonal contractions.
2. Pair every unintended disjoint triple with another one by a common coordinate permutation that preserves all four ordered active digits in each slot, uses the same matrix block and permits cancellation by signs.
3. Among choices with no triple omission, every nonpartition must be killed by at least one lone centered section. Use the displayed $P,Q,E$ section options with at most one $E$ per active pair.
4. Use one main grid, the repeated-coordinate corrections and structural zero removal. A point is removable in this count if every participating row in some slot vanishes there from an excluded point. We permit different choices of excluded points. Any further grids required for multiple replications have nonnegative cost.

This leaves open different outer decompositions, cancellations among more than two terms, omissions of unequal size, alternative correction circuits and further reductions of the resulting tensor.

**Claim.** The charged count in this class is at least
$$
 m^6+6m^5-\max\{m^4,4m^3\}.
$$
For $t\ge3$ the displayed construction attains the bound.

### Exhausting the supports

There are $6!/(2!)^3=90$ possible rows. Relabeling coordinates lets us fix the first row to $01/23/45$. Count unordered sets containing that row, retaining all labelings with that first row. For the stricter rule that all disjoint triples must be diagonal, a new row is forbidden if it repeats a projection or one of its pairs complements two disjoint existing projections in the other slots. Two projections from a single row determine the third. Thus these tests suffice. The independent enumeration gives $1,74,1864,16400,37012,10232$ sets at sizes 1 through 6 and none larger.

For the paired rule [six_supports.c](six_supports.c) enumerates all 15,719,584 normalized sets with distinct column projections. It records each unintended partition when the last of its three rows is added. There are at most 40 per support since an $X$ omission has just six possible complementary ordered $Y,Z$ pairs and one is diagonal.

Suppose two unintended partitions match. If they had a row in common in one slot, the coordinate permutation would have to fix its four ordered active coordinates pointwise. These are precisely the union of the other two selected omissions. Those two omissions would then also stay fixed, giving the identical triple by column distinctness. Consequently all three rows change. The partner of row $i$ in slot $s$ must have the code of $i$ with bit $s$ toggled. In particular, counts of occurrences of rows in a given slot must come in equal pairs.

There is also a necessary local invariant. For a selected triple of rows, take column $s$. Let $a$ be the pair from the row selected in slot $s$, and $b,c$ the pairs in this column from the next and previous selected rows in cyclic order. Record
$$
 (|a\cap b|,\ |a\cap c|,\ |a\cap b\cap c|).
$$
The ordered digit identifications preserve these three numbers in all three columns. Each signature must occur evenly often. The enumerator tests the remaining possible bijections of rows to codes, fixing the first code to zero by a common XOR. Every extra triple must have its bit-toggled partner with the same signature. The surviving 1,088 supports are a **superset** of the feasible ones. The tests need only be necessary.

### Counting possible deletions

[The second verifier](six_bound.py) finds a triple in every surviving support for each label $j$ where $j$ is triply omitted and all other labels are omitted at most once. Thus all six singleton corrections are required by the specified rule. For every nonpartition without triple omission, collect the occurrences $(\text{row},\text{slot},\text{label})$ of its lone sections. At least one must remain centered. A singleton list forces its occurrence to be centered. Keeping just these singleton constraints first gives the following finite calculation.

* No slot of the main grid can lose every participant at any point.
* Whenever a correction slot could lose every participant, there are exactly two participating rows, each with just one possible uncentered label. If these labels agree, at most $m^4$ points disappear. If they differ, at most $m^3$ do.
* For each support all possible deletions have the same codimension. Enumerate subsets of these faces. Discard any subset whose required uncentered occurrences contain one of the full forbidden lists. Counting overlaps more than once can only increase the bound on deletions.

| Extra triples | Possible faces | Most simultaneous faces allowed by these tests | Points per face at most | Supports |
|---:|---:|---:|---:|---:|
| 2 | 0 | 0 | 0 | 448 |
| 2 | 1 | 1 | $m^4$ | 192 |
| 2 | 3 | 2 | $m^3$ | 64 |
| 2 | 6 | 4 | $m^3$ | 32 |
| 4 | 0 | 0 | 0 | 192 |
| 8 | 0 | 0 | 0 | 32 |
| 8 | 3 | 2 | $m^3$ | 128 |

This proves the lower bound on the charged count.

## A cheaper construction at every size

Let $B(q)$ be the square recursion price from [order_cover.py](order_cover.py). For $1\le t<64$, integer comparison gives $B(2t^2)$ strictly below the family lower bound except at $t=13$. There the order is 338. The square core of side 336 costs 10,157,280 using successive bases 2, 4 and 42. For $p\times2$ by $2\times q$ use the [Hopcroft–Kerr count](https://epubs.siam.org/doi/10.1137/0120004)
$$
 H(p,q)=\left\lceil(3pq+\max(p,q))/2\right\rceil .
$$
The remaining boxes have dimensions $(338,2,338)$, $(2,336,338)$ and $(336,336,2)$. By cycling the trace these cost $H(338,338)+H(338,336)+H(336,336)=171535+170521+169512$. This gives the claimed 10,668,848.

For the infinite tail the verifier checks
$$
 B(q)\le\tfrac65(q-1)^{69/25}\qquad(128\le q\le4064),\qquad
 14180^{25}\le32^{69}.
$$
For $n>127$ choose $k\ge0$ with $127\cdot32^k<n\le127\cdot32^{k+1}$ and let $q=\lceil n/32^k\rceil$. Therefore $128\le q\le4064$. Using $k$ levels of LITA-32 followed by $B(q)$ costs at most $\tfrac65n^{69/25}$. Taking the left limit $q-1$ accounts for all padding.

For $t\ge64$ the family floor is $R(t)>t^6+12t^5$. Its latter lower estimate exceeds $\tfrac65(2t^2)^{69/25}$ at 64 by integer powering. The ratio is proportional to $(t+12)t^{-13/25}$, increasing whenever $12t>156$. This completes the comparison. Any smaller order padded to one of these sizes also has the cheaper competitor by the same padding. A substitution inside a tensor power or block recursion can likewise replace each invocation by a lower product count at the same dimensions.

## Reproduction

Run from this directory with standard Python and a C99 compiler.

~~~sh
python3 -B -S paired_six.py
work=$(mktemp -d)
cc -std=c99 -O3 -Wall -Wextra -Werror six_supports.c -o "$work/enumerate"
"$work/enumerate" | python3 -B -S six_bound.py
~~~

The first command verifies the index and sign identities, executes the integer maps and checks the complete $8^6=262144$ coefficients at $t=2$. For that check encode the two input entries at flat indices $i,j$ by $L^{n^2 i}$ and $L^j$. The implementation uses integer maps $P,mQ,mE$ and compares both sides at scale $m^6$. Each coefficient of the difference in any output is bounded by $8^3 m^{12}(m^6+6m^6)+m^6$. The base $L$ exceeds twice this bound, so successive reductions modulo $L$ prove equality of all coefficients from equality of the integers. Removing the sign change must fail. Dense integer fixtures at orders 8, 18 and 32 separately check the full reconstruction.

The second check streams the normalized supports and verifies the counts, the deletion constraints and the finite and infinite ranges of the comparison.
