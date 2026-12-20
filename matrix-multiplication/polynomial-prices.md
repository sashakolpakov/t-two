# Spending linear operations to remove scalar products

For arbitrary dense matrices, how many real variable products can we
remove while keeping the **total** number of real scalar operations
below the minimum of the [179-step reference](double-lift.md#what-is-compared)?
Let $L$ count real additions, subtractions and fixed nonunit scales,
$R$ count products of input-dependent real quantities, and $C=L+R$.
Signs and copies are free. Both complex interfaces are Cartesian.

**Finite theorem.** Fix the [recorded equal-price minimizer](selected-pairs.tsv)
at each order. Require $100C'\le99C$, including all input and output
maps. In both fields the following savings in $R$ are attainable with
that requirement.

| Orders | Separate left and right factors | Also allowing mixed scalar gates |
|---|---:|---:|
| Every multiple of 1,024 from 2,048 through 16,384 | 5% | 5% |
| Every multiple of 1,024 from 2,048 through 9,216 | 10% | 10% |
| 2,048, 4,096, 8,192 and 16,384 | 11.3% | 11.5% |

These percentages concern variable products. The circuit with fewer
products can do more linear work. Each line of the following table is
one circuit with its own complete bill. Savings are rounded down,
increases up. The last column gives the product saving under the same
budget when both operands of every multiplication must stay separate.

| Field | Order | Products removed | Linear increase | Total saved | Products removed with separate factors |
|---|---:|---:|---:|---:|---:|
| Real | 2,048 | 19.22% | 11.64% | 1.00% | 19.04% |
| Real | 4,096 | 19.75% | 12.34% | 1.00% | 19.59% |
| Real | 6,144 | 27.07% | 17.53% | 1.00% | 26.70% |
| Real | 8,192 | 15.63% | 6.75% | 1.00% | 14.79% |
| Real | 16,384 | 13.01% | 6.17% | 1.00% | 12.80% |
| Complex | 2,048 | 19.62% | 12.13% | 1.00% | 19.45% |
| Complex | 4,096 | 28.67% | 18.88% | 1.00% | 28.34% |
| Complex | 6,144 | 13.09% | 5.99% | 1.00% | 12.79% |
| Complex | 8,192 | 13.49% | 6.25% | 1.00% | 13.23% |
| Complex | 16,384 | 11.52% | 5.65% | 1.00% | 11.35% |

At complex order 4,096 the control has $L=72,811,893,696$ and
$R=52,294,932,480$. Use the pinned and free versions of the 32 map,
no common binary axes and real leaf side four. Pair all 516,240
double paths and 3,132,939 of the single paths as defined below.
This gives $L'=86,555,355,736$ and $R'=37,300,401,840$. The net
saving is 1,251,068,600 operations. The separate-factor option already
saves 28.34% of products. Allowing mixed products contributes only about
0.33 percentage points here.

The [Metal kernel comparison](fused-sections.md) separates the change
of outer maps from polarization. Keeping the same two axes with plain
leaves saves 26.15% of variable products and 2.79% of total arithmetic
against the recorded reference. This version gave the fastest signed
path kernels among the four layouts and formulas tested.

The [full table](product-budget.tsv) includes every order in the claim.
The smallest mixed-menu product reduction is 5.34% at complex order
10,240. For reductions in **each** count at once, including every
reference tie, see [the separate theorem](retained-orders.md).

## Reconstruct mixed triangles after the second map

Choose the two origins and the cut in the [two-axis construction](retained-orders.md#the-two-interfaces).
Finish the suffix of $a=2d$ first. Write $H_b$ for the second
suffix charge across all three forward slots, $K_b$ for the incoming
width and $M_b$ for the number of outgoing signed groups **per slot**.
A piece of the first map producing $r$ wires per slot in $s$ additions
per slot can be delayed if $u$ additional wires suffice to make its
operands available. If reconstruction takes the same $s$ additions,
the saving across all slots is
$$
 (r-u)H_b-3s(M_b-K_b).
$$
Indeed, $r-u$ fewer groups go through the second suffix. The $s$
additions now act on $M_b$ rather than $K_b$ coordinates in each slot.
Every signed factor is recovered by linearity. Two disjoint choices work.

* On the [ordinary paths](path-sharing.md), remove the final additions
  $X_{ij}=E_{ji}+u_i$ and $Z_{ij}=B_{ji}+u_j$. The reverse edge forms
  $E,B$ are retained, including the exceptional pin's surviving ends.
  Send the $d$ diagonal wires through the second suffix once per slot.
  Thus $r=s=2(d(d-1)-\epsilon_a)$ and $u=d$.
* On each ordinary oriented triangle with successive edges $e,f,g$,
  denote their four entries by $a_e,b_e,c_e,f_e$ and likewise on
  the other two edges. Put $P=a_e+a_f+a_g$ and $Q=f_e+f_f+f_g$.
  Both pure cycles are already outputs. The signed edge forms
  $A=a+c,\ B=a+b,\ C=c+f,\ E=b+f$ give
  $$
   c_e+b_f-a_g=A_e+B_f-P,\qquad
   b_e+c_f-f_g=E_e+C_f-Q.
  $$
  Hence $r=2d(d-1)(d-2),\ s=2r,\ u=0$. Each directed ordering
  contributes both identities. Undo and restore test signs by free
  negation. All closing triangles remain as before.

Apply each saving only when positive. The [gate check](check_postpone.py)
decodes the signed forms, verifies the four edge operands and the
diagonal wires, and checks that the removed gates have no other users.
At $a=22$ pinned and $b=30$ free, $H_b=63,761$, $M_b=11,250$ and
$K_b=1,027$. The two delays together save 11,310,225 scalar forward
operations before block replication. With $2^jv=20$ on two real
coordinates that saves 9,048,180,000 linear operations. These delays
are used with changes **after** both maps. The separate early-row
option still pays for its original suffix order and full maps.

## Polarization on a family of signed paths

Matrix multiplication is a degree-two polynomial map in the two
inputs together. We use the classical Winograd inner-product identity.
For two coordinates of the contracted index, take
$$
 x_0y_0+x_1y_1=(x_0+y_1)(x_1+y_0)-x_0x_1-y_0y_1 .
$$
Here $x$ belongs to one row and $y$ to one column. The two pure
products give corrections shared down a column or across a row.
Commutativity of the scalar entries matters. Apply this only after
reaching real scalar gates. See S. Winograd, [A New Algorithm for Inner
Product](https://doi.org/10.1109/TC.1968.227420), IEEE Transactions on Computers C-17 (1968), 693–694.

For a real leaf of side $v$ put $d=\lfloor v/2\rfloor$. Pair
consecutive contracted coordinates and leave the last one alone if
$v$ is odd. Each output now needs $d$ more linear gates before the
corrections, since each pair introduces two operand sums and eliminates
one merge. The pure products can be summed first into two vectors of
length $v$.

Take one [group](retained-orders.md#buying-fewer-products-with-part-of-the-saving)
with $k$ path indices, $T=4^k$ terms and $M=3^k$ signed directions in
each slot. Use all common binary words and the entire real split of
each complex entry. Their count is $m=q7^j$, and before expansion
there are $s=w4^j$ real coordinates. Here $(w,q)$ is $(1,1)$ or $(2,3)$.
The product saving is
$$
 z=m(Tdv^2-2Mdv).
$$
There is one mixed product per output pair per term. A pure correction
is unchanged if the entire input is negated, so a signed input group
needs the pure products only once. Retain the individual signs in the
mixed operands and the signed test coefficients during assembly.

The increase in linear work is
$$
 h=m\big(Tdv^2+2Mv(d-1)\big)+4M(m-s)v
       +2s k3^{k-1} v+2Msv^2 .
$$
The incidence term is zero for $k=0$. Here is why the formula suffices.

1. Count the mixed sums and missing merges as above. Summing $d$ pure
   products costs $d-1$ additions per vector position and input group.
2. Each correction matrix has the form $r\mathbf1^\top+\mathbf1 c^\top$.
   The test transpose acts on the channel index, so transmit the two
   vectors separately. The binary internal transpose takes six additions
   to go from seven channels to four, and the three-point transpose
   takes two to go from three to two. Summing the differences of the
   channel counts gives $2(m-s)$ additions per scalar direction. There
   are two vectors for each of $M$ groups.
3. In one path the four terms send three input groups to three test
   groups. Two test groups receive one contribution each and one
   receives two, with the original test signs. This needs one vector
   addition. With $k$ paths, the signed incidence is a tensor product.
   Applying one digit at a time needs $k3^{k-1}$ vector additions for
   each of the two corrections. This commutes with the channel transpose.
4. Subtract the returned row and column corrections from each of
   $Ms$ matrices at two additions per entry.

At $v=5,\ j=k=2$ on encoded complex data, one such change saves
91,140 real products for 167,850 extra linear gates. The [integer
fixtures](check_polarization.py) compare the arithmetic, signed
contractions and the coefficients of the test after the channel
transpose. The identity proves correctness without a sampling assumption.

### An alternative for an entire uniform circuit

One can also pull both vectors through the entire decoding map.
Let $N$ be the actual square order and let a base circuit cost $(L,R)$
with uniform real scalar matrix leaves of side $v$. Write
$$
 t=R/v^3,\qquad o=w(N/v)^2,\qquad F=(L-R)/v^2+o.
$$
The forward maps act independently of the positions in a leaf. By the
test transpose correction, $F$ is their combined charge per position.
There are at most $b$ distinct signed input directions per slot.
For the two-axis schedule take $b=q7^j M_aM_b$ and for the cycle use
$b=t$. Use the cyclic symmetry of the trace to put a cheapest forward
slot in the test position. For complex Cartesian inputs the output test
can be conjugated and transposed by signs and indexing to use the
real part of the trace. Thus the inverse map costs at most
$\lfloor F/3\rfloor+t-o$ gates per position by transposition.
The rotation keeps $L$ unchanged. The number of signed groups has
the same upper bound in each slot.

Now apply the pairing everywhere. Count the pure vectors as above
and return one copy of each length-$v$ vector per term, reversing
the actual signed test map. A sufficient price is
$$
\begin{aligned}
 R'&=R-tdv^2+2bdv,\\
 L'&=L+tdv^2+2bv(d-1)+2v(\lfloor F/3\rfloor+t-o)+2wN^2 .
\end{aligned}
$$
The last term applies both corrections at the external interface. This
option is independent of the groupwise transmission formula.

## What changes with the price of a product?

To measure the effect of the tensor construction, give the control the
same Winograd pairing with signed group sharing at any real direct leaf.
Reoptimize all [179 steps, depth decisions, conversions and tiled borders](retained-orders.md#keeping-all-reference-ties)
for $L+\lambda R$ at each $\lambda$. The following are savings against
that strengthened control in this weighted sum, rounded down.

| Order | Real $\lambda=1$ | Complex $\lambda=1$ | Real $\lambda=4$ | Complex $\lambda=4$ | Real $\lambda=8$ | Complex $\lambda=8$ |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 2.98% | 3.33% | −0.25% | 0.00% | 0.02% | 0.23% |
| 4,096 | 4.69% | 4.90% | 7.82% | 5.30% | 4.07% | 3.44% |
| 8,192 | 5.21% | 3.08% | 5.33% | 4.80% | 3.58% | 3.19% |
| 16,384 | 2.77% | 1.98% | 4.61% | 4.24% | 3.13% | 2.89% |

These schedules minimize the weighted price among the offers below.
They generally differ from the product-budget choices. A negative
entry records a loss. The prices are sensitivity tests. No measured
GPU cost ratio is assumed. At equal prices the mixed changes have
positive net cost and the table selects separate factors.

For the strengthened reference the direct real stopping price at
path depth $k$ is
$$
 (1+\lambda)4^kv^3-3^kv^2+\min(0,h-\lambda z)
$$
with $w=q=1,\ j=0$ and the groupwise $h,z$ above for $v\ge2$.
The correction vectors are assembled at that leaf. At a real leaf of
side one use the original price. All other prices follow by the same
recursive additions of disjoint groups. A change applies uniformly to
a full group, preserving the parent test merges. No separability of the
new scalar gates is assumed in deriving a further path rebate.
At equal prices $h>z$ so the two reference menus give the same minima.

The [price table](polynomial-prices.tsv) includes two controls to show
how much this choice matters.

* **Original** omits the pairing option. At real 8,192 with $\lambda=8$
  its minimum is 859,315,478,789. The paired control gets 776,141,950,352.
  The whole-circuit construction costs 748,293,010,704. Comparing to the
  original alone would give 12.91% instead of 3.58%.
* **Free return** drops all reference costs for transmitting the
  correction vectors and applying them, keeping their construction.
  This gives a lower bound for the same grouped pairing choices with
  any nonnegative return charge. It need not be achievable. At real
  8,192 and $\lambda=8$ the new circuit still beats this lower bound by
  0.55%. At complex 16,384 it exceeds the lower bound by about 0.31%,
  so that stronger comparison is inconclusive there.

## Reproducing the finite comparisons

The candidates cover the exact order with two even axes
$14\le a\le b\le50$, either origin on each axis, $0\le j\le4$ and
$3\le v\le16$. The other option is the [six-label cycle](cycle-eight.md)
with digit length 16 or 32, zero to three binary axes and the same leaf
sizes. A cycle with rank $r$ and standalone linear cost $A$ at side $b$
becomes $(7r,4A+12r+3b^2)$ at side $2b$ by binary transport.
For the resulting base at side $b$, real counts are
$((A+r(v-1))v^2,rv^3)$. In complex data the three-point formula gives
$((2A+r(3v+1))v^2+9N^2,3rv^3)$.

In the files, width 1 denotes real and 2 denotes Cartesian complex.
The schedule starts with either **axes** followed by $a,b,\epsilon_a,
\epsilon_b,j,v$ or **cycle** followed by digit length, $j,v$.
**Binary** uses [late binary changes](retained-orders.md#which-fringe-inverses-can-be-skipped).
**Paired** uses the groupwise quadratic rule. The entries that follow
give the prefix lengths, starting with double paths, then single paths,
then isolates. A cycle has only isolates. Each prefix uses any fixed
enumeration, with missing lengths zero. **Full** uses the entire
decoder for the vectors. Price savings are integer parts per million
rounded toward negative infinity.

For the product budget the price changes affinely in each prefix
length, and products decrease. Check the longest feasible prefix in
each segment as well as the unchanged circuit. For the weighted
problem it suffices to check both ends. These are attainable upper
bounds. They establish no optimum over all matrix multiplication
algorithms. They also make no claim about bandwidth, numerical error
or device throughput.

Run the following from this directory, one process at a time.

~~~sh
python3 -B -S check_postpone.py
python3 -B -S check_polarization.py
python3 -B -S retained_orders.py small
python3 -B -S polynomial_prices.py
~~~

The main sweep checks the price and ties in the earlier table.
The [price checker](polynomial_prices.py) also checks the recorded
[control anchors](price-controls.tsv) where available and requires
byte equality with both new tables. Its optional --write flag
regenerates those two files.
