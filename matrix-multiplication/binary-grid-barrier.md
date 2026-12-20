# A sharp 41-addition bound under arbitrary order-four index bases

Fix one of the three forward maps in the [binary formula](binary-obstruction.md#the-three-slot-maps)
and take its tensor square. The 16 physical entries are the coordinates
of an order-four matrix. Its 49 required forms are the ordered pairs
of the seven binary forms, with the two row bits grouped together and
the two column bits grouped together.

**Theorem.** Over the reals or complexes, every such forward map needs
at least 41 two-input additions, even after arbitrary independent
invertible changes of the four row and four column coordinates.
The minimum over these choices is exactly 41 in each slot. The three
minima can be attained simultaneously.

Copies, signs and nonzero scalar multiples are free in the lower bound.
Intermediate linear forms are unrestricted. An index change may mix
the two bits of its four-dimensional index. Equivalently, keep the
target forms fixed and choose any two bases of the row and column
spaces. Their 16 outer products are the available raw forms. Allowing
these two bases independently in each slot includes the narrower case
where adjacent slots must use matching dual changes.

This fixes the binary tensor square. It leaves open other rank
decompositions, choices of child formula depending on the parent
term, and circuits sharing work across different scalar positions of
a block.

## Six grid directions and a seventh direction

Use $e_0,e_1$ for the coordinate vectors in two dimensions. In each
slot choose row representatives $r_0,r_1$ and column representatives
$c_0,c_1$ from the following table. Put $r_2=r_0+r_1$ and
$c_2=c_0+c_1$. The test convention uses row-major output coordinates
$(x,y,z,w)$.

| Slot | $r_0$ | $r_1$ | $c_0$ | $c_1$ |
|---|---|---|---|---|
| Left | $e_0$ | $-e_1$ | $-e_0-e_1$ | $e_0$ |
| Right | $e_0$ | $-e_1$ | $e_1$ | $e_0-e_1$ |
| Test | $e_0$ | $e_1$ | $-e_0-e_1$ | $e_1$ |

A direction is a line, so a nonzero scalar factor has no effect.
Substitution in the seven displayed forms of the binary formula gives
six rank-one directions $r_i c_j^T$ with $i\ne j$ and one rank-two
direction
$$
 J=r_1c_0^T-r_0c_1^T .
$$
For example, the left seventh direction here means the exceptional
rank-two form $c+d-a$, irrespective of its position in the original
list. The six rank-one directions and $J$ span the four-dimensional
space, so their tensor square spans all 16 dimensions.

Use the $r$ and $c$ bases to identify each digit with a two-by-two
matrix. In these coordinates the three missing equal-label directions
are $p_i p_i^T$ with $p_0=e_0$, $p_1=e_1$, $p_2=e_0+e_1$. All are
symmetric. The six unequal-label forms are nonsymmetric, and $J$
is skew-symmetric. In particular, **the span of any two equal-label
forms contains none of the seven target directions**. The rank-two
letter matters here even though it cannot itself produce a raw output.

## How many of the 49 outputs can be raw?

A target using $J$ on either digit has matrix rank at least two after
grouping row bits and column bits. A raw entry has rank one. Therefore
a raw target requires a chosen row line $r_i\otimes r_j$ and a chosen
column line $c_k\otimes c_l$ with $i\ne k$ and $j\ne l$.

Let $P,Q$ be the subsets of the nine two-digit words in
$\{0,1,2\}^2$ that occur in the chosen row and column bases,
respectively. Ignore basis lines outside these grids. For digit
$h=1,2$ let $D_h$ be the dot product of the two three-entry vectors
of label multiplicities in that digit. Let $m=|P\cap Q|$. The number
of raw targets is, by inclusion and exclusion,
$$
 S=|P|\,|Q|-D_1-D_2+m.
$$
Every multiplicity is at most two because fixing one digit leaves a
two-dimensional subspace.

First suppose $S\ge9$. Both grids must have four chosen lines.

* At most two on either side gives $S\le8$. With three on each
  side, obtaining nine would require disjoint label sets in each
  digit. Each set has size at least two in a three-label alphabet.
* With three on one side and four on the other, the possible
  multiplicities are permutations of $(2,1,0)$ or $(1,1,1)$ against
  $(2,2,0)$ or $(2,1,1)$. Thus each $D_h\ge2$. Equality requires
  $(2,1,0)$ against $(0,2,2)$ in a common label order and implies
  $m\le1$. If either dot product equals two, $S\ge9$ requires both
  to equal two and $m=1$. But the three words then occupy three
  corners of a two-by-two grid. The intersection would have to use
  the minority label in both digits, precisely the missing corner.
  If both dot products are at least three, $S\ge9$ requires $m=3$.
  Then the smaller set is contained in the larger, giving each
  dot product at least four, a contradiction.

For four chosen lines on each side the multiplicities are permutations
of $(2,2,0)$ or $(2,1,1)$. Hence $D_h\ge4$. Equality forces at least
one vector to have a zero, with the other vector taking value two
there. At most two words of the other set can then lie in the
intersection. If both dot products are at least five, $S\le10$,
and attaining ten would force $m=4$. Equal sets have dot products
at least six. Consequently
$$
 S\le10,\qquad
 S=10\ \Longrightarrow\ D_1=D_2=4,\quad m=2.
$$
Also $S=9$ requires $m\ge1$.

When $S=10$, the two common words differ in **both** digits. If they
shared a first label, it would occur twice on each side. Its
contribution would exhaust $D_1=4$, so the remaining two words on
each side would have a common first label on that side and distinct
second labels. If the common words have second labels 0 and 1 after
relabeling, each second-digit multiplicity vector must then be one
of $(2,2,0),(2,1,1),(1,2,1)$. Their dot product is at least five.
This contradicts $D_2=4$. The other digit is symmetric.

For instance, $P=\{00,01,10,12\}$ and $Q=\{21,22,01,12\}$ really
do give ten raw targets. Independence follows by grouping $P$ on
the first digit and $Q$ on the second. The two common words are
$01,12$.

## Why one helper cannot suffice

For every common word in $P\cap Q$ the associated raw entry uses the
same label on the row and column of each digit. Call it a missing
entry. In the digit grouping its two factors are both equal-label
directions. Every raw wire is simple in this grouping once $S\ge9$,
and so is every required output.

Discard dead gates, zero wires and repetitions of a direction already
available. A helper is a gate whose result is not a required direction.
Since the targets span, every raw entry must influence the outputs.
A missing entry cannot feed a target gate with another simple input.
Indeed a nonzero sum of two simple tensors can be simple only if the
summands share a factor line, by the rank of the two-factor
flattening. That line would persist in the result, whereas neither
factor of the missing entry occurs among the seven target directions.

Suppose $S=10$. Write the two missing entries as $z=z_1\otimes z_2$
and $y=y_1\otimes y_2$. For each $h$, $z_h,y_h$ are independent
equal-label forms. For any nonzero $\alpha,\beta$,
$$
 \alpha z+\beta y
$$
has flattening rank two, with the two factor spaces exactly
$\langle z_h,y_h\rangle$. In any decomposition into two simple
tensors the corresponding two factors must span those same spaces.
Neither summand can be a target, by the symmetry observation about
all seven directions.

Assume there is just one helper $H$. Until it is formed no gate can
read either missing entry. Afterward any direct use of one of those
entries in a target gate requires $H$ as the other input. There are
three cases.

1. If neither missing entry feeds $H$, both must be used in target
   gates with $H$. Eliminating $H$ expresses a nontrivial combination
   of $z,y$ as a combination of two targets, which is impossible.
2. If just one, say $z$, feeds $H$, then its other input is simple.
   A target using $y$ and $H$ would express a nontrivial combination
   of $z,y$ as a sum of that simple input with a target. This too is
   impossible.
3. If both feed $H$, it lies in $\langle z,y\rangle$. No target
   belongs to this space. Thus neither missing entry can be read
   directly again. Modulo the other 14 raw entries all outputs then
   lie on the single line of $H$, contradicting spanning.

Every nonraw output needs a gate. For $S\le8$ this already requires
41. At $S=9$ at least one missing entry demands a helper in addition
to 40 nonraw outputs. At $S=10$ the two helpers just proved necessary
bring the 39 nonraw outputs up to 41.

## Attainment and the order-68 consequence

In the original coordinates the binary slot first makes $c+d$,
$f-e$ or $y+w$, respectively, keeping the three raw targets. The
remaining seven-direction map on these four inputs costs three
additions per fibre. Apply the one-addition changes on both axes
before expanding either. This uses $4+4$ additions, followed by
$3(4+7)$ for the two expansions. These are simultaneous 41-addition
circuits for the two inputs and the forward test. Transposition costs
an additional $49-16=33$ additions for the test, by reversing the
edges of a live linear circuit. The same argument in reverse gives
the corresponding decoder lower bound.

Thus $3\cdot41+33=156$ is sharp for these three linear maps.
At order 68 with two binary axes and 49 separate classical products
of side 17, this gives
$$
 R=49\cdot17^3=240737,\qquad
 L=(156+49\cdot16)17^2=271660 .
$$
A change of the order-four index bases alone cannot lower this
linear bill when the three maps run separately at each scalar
position and the classical children are retained.
