# Uneven third splits at real orders 44 and 45

The real control at order 44 costs **143,385** operations. A third binary
level on five pairs and one singleton looks 75 operations cheaper before
the cost of the singleton faces is included. With the coupled tapes and
all their existing wires available, those faces require exactly 515 extra
additions in the model below. The resulting **143,825** misses the control
by **440**. Keeping the same classical border at order 45 preserves this
gap.

## Which circuits are compared?

Use two [binary levels](transported.md#give-both-sides-the-order-two-changes)
on 44, giving $49$ parent words and side-11 products. Write $p$ for a
fixed parent word, shared between the left, right and forward test slots.
Each slot has $49$ distinct parent directions. Work over the reals, with
copies and signs free and each addition, subtraction, fixed nonunit
scale and product charged one. All claims about additions concern the
three **forward** maps, with the test subsequently transposed.

* In the three 11-label sets choose $a,b,c$ disjoint pairs respectively,
  leaving the rest as singletons. Use the same pairing for every $p$.
  On boxes of three pairs use the binary tensor. On boxes of a pair in
  each of two sets and a singleton in the third, called *faces*, allow
  any exact four-product bilinear formula for that individual box and
  parent. Terms with at least two singletons remain classical.
* Retain the prescribed forward tapes on the three-pair boxes. Use either
  the ordinary three-level tape, with all external changes in axis order
  followed by all internal maps in axis order, or the
  [coupled tape](mixed-binary.md). Each two-pair address uses its own
  copy of the corresponding slot tape. Addresses involving a singleton
  use the ordinary two-level tape on each scalar position independently.
  Retain their raw vector outputs for each $p$. No gate of these tapes
  is removed or reassigned.
* A face has one interior slot, on two pairs, and two vector slots, each
  on a pair and a singleton. Each of its factors must be a single
  direction on its own address multiplied tensorially by the prescribed
  direction of $p$. All existing wires in that slot are available,
  including inputs and intermediate sums. Extra gates may be shared
  freely. The formulas for different faces need not be the same.
  Every chosen scalar product is evaluated and the test map is reversed
  by summing contributions to each live wire. There is no refactorization
  of a sum across faces, or between different parent words.

Thus the result is about specific retained tapes and independent faces.
Changing the interior decomposition or combining faces into a larger
tensor could change the conclusion.

## The preliminary bill

For $D(t)=(2t-1)t^2$ the reference costs
$49D(11)+156\cdot11^2=143385$, with $49\cdot11^3=65219$ products.
For a live forward test with $R$ outputs, reversing its wires contributes
$R-44^2$ additions beyond its forward addition count. Hence a reduction
of one product also saves one merge. All constructions keep the same
input and output sizes.

A three-pair box replaces eight products by seven. A face takes four
products either way. Thus at each parent there are $11^3-abc$ products.
Each interior address in a slot replaces four two-level maps of 41
additions by one three-level map of 327 additions, an increase of
$327-4\cdot41=163$. The coupled tape saves one further addition in
each input, on $ab$ and $bc$ addresses. The preliminary excess over
the reference, before adding any new face directions, is therefore

$$
 163(ab+bc+ac)-98abc-\epsilon(ab+bc),
$$

with $\epsilon=0$ for uniform and $\epsilon=1$ for coupled tapes.
If a pair count vanishes, there is no product saving. For positive
counts at most five, with at least one strictly below five,
$1/a+1/b+1/c\ge13/20$. Even replacing 163 by 162 in every term
leaves a strictly positive excess because $162\cdot13/20>98$.
Only $a=b=c=5$ can compete. These preliminary savings are 25 and 75.

## A missing raw direction forces a face charge

Fix one interior slot and one parent $p$. Up to transposition, a face
contracts a two-by-two matrix $M$ with vectors $u,v$ as $u^TMv$.
Its four interior forms must span the four-dimensional matrix space.
The vector directions supplied without further work are the two
coordinate lines in each companion slot. Even an arbitrary choice
of two independent lines in each vector slot would lead to the
same obstruction.

Indeed, if no other vector direction is used, the four products must
use all four combinations of these lines. Otherwise their vector
outer products do not span the matrix space. In the resulting vector
bases, comparing coefficients forces the four interior forms to be
the four entries of the corresponding transformed matrix, up to scales.
Their coefficient matrices are rank one and their projective factors
form a complete two-by-two grid.

For each slot of the seven-term binary formula, six coefficients are
rank-one matrices. Their factor lines form a bipartite graph on three
vertices per side, all of degree two. This is a six-cycle. It contains
no complete two-by-two grid. The seventh form has rank two. Flips of
row, inner or column indices and invertible changes on the two matrix
indices preserve this incidence property. Thus when the only available
interior directions for $p$ are the seven prescribed ones, the face
needs a new direction somewhere. This argument even allows arbitrary
nonzero rescaling of the available directions.

## Counting actual free directions

For each slot and $p$, the [checker](offcenter.py) takes every input
and gate in one interior tape and tests whether its coefficients have
the form $v_p\otimes w$, where $v_p$ is the outer direction. There
are exactly two possibilities. The directions of $w$ are the seven
targets alone, or the seven targets together with their one missing
raw coordinate. In the latter case all four raw forms are available,
so the ordinary four face products need no extra addition.

| Interior tape | Parent words with all raw forms, left | Right | Test |
|---|---:|---:|---:|
| Uniform | 16 | 16 | 16 |
| Coupled | 14 | 14 | 16 |

For example, in the uniform schedule the third external change
runs after the first two. Its inputs already expose all four raw
forms for the $4^2$ parent words belonging to the first two external
bases. In the coupled inputs there are nine raw parent words and five
more valid parent prefixes among the helper wires. Directions at
different parent words are nonproportional in each slot.

For each remaining slot and parent there are $5^2=25$ faces.
A new interior direction belongs to just one of them. A new vector
direction fixes one of the pairs, so at most five faces can use it.
The vector's singleton index also fixes the exterior orientation.
Addresses in different orientations use disjoint types of coordinate
support in a given slot. Thus at least five new gates are necessary
for each remaining slot and parent. Sharing arbitrary intermediates
does not avoid producing the required distinct output directions.

Five additions suffice. Permute both vector bases to match the
interior coordinate flips for $p$. Write the interior entries as
$A,B,C,D$ in row order. In the ordinary four-term expansion of
$u^TMv$, replace the indicated two terms using the relevant identity.

$$
\begin{aligned}
\text{Left:}\quad
 u_1(Cv_0+Dv_1)&=u_1((C+D)v_0+D(v_1-v_0)),\\
\text{Right:}\quad
 u_0(Av_0+Bv_1)&=u_0(A(v_0+v_1)+(B-A)v_1),\\
\text{Test:}\quad
 (u_0B+u_1D)v_1&=((u_0-u_1)B+u_1(B+D))v_1.
\end{aligned}
$$

The interior sums and differences are existing directions. Only the
vector sum or difference is new. Its five copies, one per pair in that
vector, work for all 25 faces because the flips depend on $p$ alone.
This is the [fringe correction](binary-fringe.md) applied only where
the missing raw form is unavailable.

## Exact bills

The changed rank is $49(11^3-5^3)=59094$ in all three rows below.
The first row deliberately exposes only the seven interior outputs at
each parent, as in a calculation that prices every fringe correction.
The last two rows allow every existing wire.

| Construction | Preliminary | Added face gates | Order 44 | Order 45 |
|---|---:|---:|---:|---:|
| Uniform, outputs only | 143,360 | 735 | 144,095 | 155,888 |
| Uniform, all wires | 143,360 | 495 | 143,855 | 155,648 |
| Coupled, all wires | 143,310 | 515 | 143,825 | 155,618 |
| Two-level reference | 143,385 | 0 | 143,385 | 155,178 |

The last column adds $D(45)-D(44)=11793$ to each order-44 bill.
A price change reverses this particular comparison. At linear price
$p>0$ and variable-product price $q$, the coupled circuit's excess over
the two-level reference is $440p-6125(q-p)$. It becomes cheaper when
$q/p>1313/1225$. This compares the two fixed plans, leaving open which
plan minimizes a larger menu at that price.

Run `python3 -B -S offcenter.py` to check the two tape schedules,
the six-cycles, the full set of available directions at every parent,
each four-term identity with its actual coordinate flips, all positive
pair counts and the final bills.
