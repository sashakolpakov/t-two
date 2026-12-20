# Why two scalar constructions tie at small complex orders

**At complex orders 2 through 11, neither of the two families below can beat the 179-step control at equal arithmetic prices.** The first builds the usual dot products from separate scalar multiplications. The second applies one seven-term binary matrix identity before the scalar multiplications. The result permits different scalar recipes at every occurrence and shared linear maps. A decomposition that mixes several occurrences into new products falls outside the argument.

| Order | Control | Minimum in the dot-product family | Lower bound with one binary level |
|---:|---:|---:|---:|
| 1 | 6 | 6 | — |
| 2 | 56 | 56 | 66 |
| 3 | 180 | 180 | 203 |
| 4 | 416 | 416 | 488 |
| 5 | 800 | 800 | 899 |
| 6 | 1,368 | 1,368 | 1,476 |
| 7 | 2,156 | 2,156 | 2,305 |
| 8 | 3,200 | 3,200 | 3,296 |
| 9 | 4,536 | 4,536 | 4,687 |
| 10 | 6,200 | 6,200 | 6,200 |
| 11 | 8,228 | 8,228 | 8,297 |

The [checker](tiny_complex.py) compares both bounds with [the saved prices](practical-orders.tsv). The binary bound at 10 leaves equality possible. It does not exhibit a binary recipe attaining that price.

## Cost and directions

Inputs and output are Cartesian. Use real bilinear circuits, with a linear encoder for each input and a linear decoder of the products. Each scalar occurrence supplies its own list of nonzero rank-one terms. Charge one per real variable product, binary sum or difference, and nonunit fixed scaling. Signs and copies are free. Linear gates may be shared across the entire slot. Products are counted separately as given by the decomposition, without combining equal terms across occurrences.

A direction is a nonzero real linear form up to nonzero scale. Call a coordinate direction raw. For $R$ variable products let $F$ count the distinct nonraw directions required in each of the two encoders and the transposed decoder, summed over the three slots. Total arithmetic satisfies
$$
 C\ge 2R+F-2n^2.
$$
Every new direction needs a first addition, even allowing arbitrary fixed coefficients. A decoder with $a$ additions transposes to a test circuit with $a+2n^2-R$ additions. Indeed, reversing the edges merges the outgoing wires of each live node, costing its fan-out minus one. Unary scales cancel in the edge count. Remove dead gates first. All $R$ products have nonzero test forms. Ignoring the cost of scales in this lower bound only weakens it.

## One scalar occurrence

The trilinear form is $(ac-bd)x+(ad+bc)y$. Contracting any slot against a nonzero real vector leaves a matrix of rank two. Thus each slot must span two dimensions. Two products cannot suffice, since killing one factor would leave rank at most one. With three products every pair of factors in a slot must be independent for the same reason.

At rank three at least **four** of the nine directions, counted by slot, are nonraw. Otherwise each slot would have two raw directions and one mixed form. There are four required nonzeros in the Cartesian coefficient array, alternating like a checkerboard. A term with $m>0$ mixed factors covers $2^{m-1}$ required and $2^{m-1}$ forbidden positions. A fully raw term covers one position.

* With mixed counts $1,1,1$ at most three required positions are covered.
* With $2,1,0$ the two smaller terms must each cover a further required position. Together they can cancel at most one of the two forbidden positions of the largest term.
* With $3,0,0$ four forbidden positions need cancellation and the two raw terms cover at most two.

This argument permits arbitrary real coefficients and any assignment of the three products.

## Ordinary complex dot products

There are $n^3$ independent scalar occurrences, indexed by row, middle and column. Suppose $Q$ use at least four products. A direction on one entry can serve at most $n$ occurrences, since only the opposite index is free. Thus $R\ge3n^3+Q$ and $F\ge4(n^3-Q)/n$. Hence
$$
 C\ge6n^3+2n^2+(2-4/n)Q.
$$
For $n\ge2$ the [Cartesian three-product rule](zero-section.md#moving-the-complex-split-through-the-tensor) realizes $6n^3+2n^2$ by sharing its maps. At $n=2$ the direct four-product rule also realizes 56. At $n=1$ the coefficient of $Q$ is negative. Four products and two additions attain six, whereas three products cost at least eight.

## One binary level

Take $n=2k+h$, $k\ge1$, $h\in\{0,1\}$. Use $k$ full layers with labels 0 and 1, plus a last layer with label 0 alone if $h=1$. Use the seven terms in [the binary formula](transported.py) on these labels. Permit a common unimodular integer change on each of the three binary indices. For coefficient matrices $U,V,Z$ in row-major order and index changes $P,Q,S$, the new factors are
$$
 P^T U Q,\qquad Q^{-1} V S,\qquad P^{-1} Z S^{-T}.
$$
The test uses row and column order. Apply the formula to full and cropped layers by zero extension, dropping vanished terms. Each surviving occurrence is then ordinary complex multiplication of two complex linear forms against a complex output test, with an independent real scalar decomposition. This fixes the matrix factors before the scalar decompositions.

### Interior count

Modulo two there are six possible invertible changes on each index. A direction surviving reduction is present over the reals. Two distinct nonzero binary directions have a nonzero two-row minor modulo two, hence are nonproportional over the reals. The [finite check](tiny_complex.py) finds seven distinct nonzero directions in each slot for every change. Let $a$ count raw matrix directions of a term modulo two, and sum over the seven terms.

| $\sum a$ | Terms with $a=3$ | Changes |
|---:|---:|---:|
| 6 | 0 | 24 |
| 8 | 0 | 144 |
| 9 | 1 | 48 |

For a rank-three scalar occurrence there are at least $9-2a+\mathbf1_{a=3}$ nonraw directions after multiplying the matrix and scalar forms. Each nonraw matrix direction makes all three scalar forms nonraw. Each raw matrix direction allows at most two raw scalar forms, subject to the scalar bound above. Distinct matrix directions cannot yield proportional tensor products. The table therefore gives a sum of at least 46 per full layer triple.

A direction can be reused at most $k$ times across full layer triples. For $Q$ interior occurrences with four or more products, each still contributes at least $2(3-a)$ nonraw directions because each scalar slot spans two dimensions. This loses at most four per changed occurrence. Consequently the interior contributes at least
$$
 R_{\rm in}\ge21k^3+Q,\qquad F_{\rm in}\ge46k^2-4Q/k.
$$
The net correction $(2-4/k)Q$ is nonnegative for $k\ge2$. At $k=1$ use $Q\le7$, costing at most 14 in the lower bound.

### Last layer when the order is odd

For a triple with one, two or three last-layer indices, the checker finds at least four, two or one surviving terms respectively. This gives at least $12k^2+6k+1$ additional scalar occurrences. Their directions on slots containing a last layer have disjoint support from the interior slots already counted.

For a slot with exactly one last-layer index, fix a full layer for the opposite index. The restricted slot forms among surviving terms cover all three nonzero binary directions on the two remaining coordinates. Two are raw and one is mixed, forcing at least $1+1+3=5$ nonraw scalar directions if the occurrences use rank three. There are $6k$ such slot groups. For a slot with both indices in the last layer, fixing a full opposite layer forces at least one nonraw direction, giving three more.

For each counted matrix direction retain one representative occurrence. Raising its rank can lose at most one of the required scalar directions, by the two-dimensional span condition. An occurrence with one last index can represent a direction in at most two counted slots. With two last indices it can represent only its doubly restricted slot, because we used a full opposite layer. Each loss is thus covered by the two extra units in $2R$ per additional product. Altogether the last layer contributes at least $6(12k^2+6k+1)+30k+3$ to $2R+F$.

Combining these estimates gives
$$
 C-(6n^3+2n^2)\ \ge\
 6k^2(5-k)+h(14k-1)-14\mathbf1_{k=1}.
$$
This is nonnegative for $1\le k\le5$. Run `python3 -B -S tiny_complex.py` to check the 216 changes, all last-layer patterns and the table. The obstruction leaves open other binary identities, broader index transformations and joint products that do not separate by scalar occurrence.
