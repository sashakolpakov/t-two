# A fixed percentage off both parts of a matrix product

The [later calculation](retained-orders.md) strengthens the bounds
for equal-price minimizers from order 256 onward. It uses the
large-order result below for the infinite range.

**Theorem.** Use the [179-step reference](double-lift.md#what-is-compared)
and write $L$ for its linear operations and $R$ for its real variable
products. The input matrices are arbitrary dense squares. A linear
operation is a real addition, subtraction or fixed nonunit scale. Signs
and copies are free. Complex data start and finish in Cartesian coordinates.
All bills include padding, conversion and output assembly.

| Orders | Which reference plans are covered | Simultaneous reduction in each of $L,R$ |
|---|---|---:|
| Real $n\ge71$ | Every minimizer of $L+R$, including ties | At least 0.001% |
| Real $n\ge228$ and complex $n\ge20$ | Every minimizer of $L+R$, including ties | At least 0.01% |
| Every integer $n\ge500{,}000$ | Every plan in the reference | At least 1% |

For each covered plan there is **one** circuit with $L'\le(1-\delta)L$
and $R'\le(1-\delta)R$, where $\delta$ is the stated fraction. It may
depend on the plan. The same circuit saves this fraction of every bill
$pL+qR$ with nonnegative prices, at least one positive. The last row
also applies when the reference is optimized anew at each price.
The first two rows compare to the fixed equal-price optimum.

The smaller bound starts at practical sizes. The
[order-by-order comparison](joint-savings.md#when-linear-operations-and-products-must-both-decrease)
usually gives larger gains against the recorded choice. The guarantee has
no upper cutoff. It proves neither a hardware speedup nor a new exponent
for unrestricted matrix multiplication.

## Orders 231 through 500,000

Keep the reference border and its exterior conversion, if present.
The core side $s$ satisfies $7n/8\le s\le n$ and $s\ge225$ by the
[short-core check](joint-bound.md#preserve-the-border-and-change-individual-leaves).
Use $w=1$ real or $2$ complex. Compute two quantities in each internal mode.

* $G$ bounds from below the linear work saved in every minimizing tree
  by the [rank-preserving changes](joint-bound.md#two-quantities-in-an-optimal-square).
  Now include map changes even inside shared paths.
* $B$ counts disjoint $4\times4\times4$ classical cubes outside shared
  paths. For this count use only independent calls.

### Charging shared calls and treating ties

Use the [path recurrence](path-sharing.md#optimizing-a-child-when-a-product-can-cost-more-than-one).
At path depth $k$ optimize $3^k(L+R)+2(4^k-3^k)R$. Store the least
**unweighted** saving among all attaining branches. A square rule of
side $d$, rank $r$ and $u$ paths including their binary multiplicity
has child side $v=\lceil s/d\rceil$ and saves $g$ in its scalar maps.
Its saving is at least
$$
 wgv^2+(r-4u)G_k(v)+3uG_{k+1}(v).
$$
For a shared quartet the child linear work costs three copies plus
one product-vector merge of fixed length. This explains the factor three.
The changed wires preserve path signs and rebates. A conversion triples
the real saving. A rectangular rule includes both groups of children
and the [rectangular map saving](hk-gauge.md).

The [finite checker](joint_bridge.py) uses blocks $[l,h]$ with
$h\le2l-2$ so all square children have already been computed. For
each $d,v$ put its pair (price, guaranteed saving) at $\min(dv,h)$.
A backward minimum in lexicographic order gives the square entries.
Every genuine offer is present. An offer propagated farther down than
necessary is a price at a larger child side for the same step. It is
strictly more expensive since both child prices are nondecreasing
and the net map bill is positive. Insert the direct, rectangular and
conversion branches. The checker tests monotonicity throughout and
compares every depth with the original recurrence through 7,168.

### Available cubes

For the required optimal cores,
$$
 B\ \ge\ w s^{5/2}/144. \tag{1}
$$
For a direct real leaf take $\lfloor s/4\rfloor^3$ cubes. A Cartesian
leaf has four times as many. At a square rule use $r-4u$ independent
children. A split uses three real children, and a rectangular rule
uses both groups of 15 and 60 children. At ties take the least count.

The checker verifies (1) at sides 4 through 3,072 in each mode with
two exceptions, complex sides 113 and 114. They are too small to be
the public core here. For larger sides use induction.

* For $s>3072$ a square rule has $v\ge4$ and $(r-4u)^2\ge d^5$.
  To exclude an optimal complex branch with $v=113$ or $114$, compare
  that branch to the optimum at $dv$ whenever $dv>3072$. Even there
  the branch is strictly more expensive. It is constant on its plateau
  while the optimum is nondecreasing.
* Both rectangular children exceed 114. Their multiplicities suffice
  since $15/3^{5/2}+60/6^{5/2}>1$. Three real calls also suffice.
  For direct leaves use $\lfloor s/4\rfloor\ge s/7$ here.

### Trading some of the savings for products

Write $C=L+R$ for the chosen whole plan. We have $R\le2C/3$.
Indeed $L\ge R/2$ at direct leaves except real side one. A
complex split covers the possible scalar exception with its coordinate
cost. At a square rule the net map charge per coordinate and child
entry is at least $r-u$ by the checked inequalities. This covers even
real scalar children. On a path the child linear charge before the
rebate is $3L_{\rm child}+R_{\rm child}$ for $4R_{\rm child}$ products.
The rectangular map charge is at least 58, more than half of 75 even
if all real children are scalar. For a real border with tile one there
are $T=(n-s)(n^2+ns+s^2)$ scalar calls. The assembly and merges cost
$T-(n^2-s^2)\ge T/2$. Larger tiles satisfy the core inequality.

Let $U(s)$ be the full square price in the core's mode at
$\min(500000,\lfloor8s/7\rfloor)$, including exterior conversion.
Then $C\le U(s)$ by optimality and monotonicity. For each $225\le s\le500000$
the checker verifies in every mode
$$
 30000(G-40)\ge11U(s),\qquad
 120000w s^{5/2}\ge144U(s). \tag{2}
$$
The smallest ratios $G/U$ occur at real side 6,940, Cartesian side
5,149 and encoded side 5,152.

Replace $m=\lceil R/80000\rceil$ cubes. This many are available by
(1), (2) and integrality, since $R/80000\le U/120000$.
A direct cube has 64 products and 48 additions. One [binary
level](transported.md#give-both-sides-the-order-two-changes) with seven
direct side-two children has 56 products and $7\cdot4+15\cdot4=88$
additions. Group each cube's contributions first. All other output merges
are unchanged. Thus $R-R'=8m\ge R/10000$ and
$$
 L-L'\ge G-40m
 \ge G-40-5R/10000
 \ge L/10000,
$$
where $L+5R=C+4R\le11C/3$. The replacements need not repeat in
unrelated calls. In the reference alone every such independent cube
exchange would increase the equal-price bill by 32.

## Smaller orders and the placement of complex conversion

The [small-order checker](joint_small.py) considers all minimum-price
roots, both complex representations and **every** allowed border at
sides through 230. For each minimizing core keep a lower bound on its
linear saving $G$ at the original product count. Ignore tile savings.
Use the finite calculation above with two additional ways to save linear
operations. These alternatives use the same repeated-child convention
as the [reference](finite-prices.md). Take the larger guaranteed saving
when two calculations cover the same core. Never add overlapping savings.

Let a pure binary step have depth $j$, child side $v$, padded side
$S=2^jv$ and external charge $E=3jS^2/4$. Its internal linear charge
is $I=4(7^j-4^j)v^2$. The split into three real products costs $c=5$
linear operations per entry in Cartesian or $c=4$ in encoded coordinates.
The [external changes](transported.md#give-both-sides-the-order-two-changes)
are real linear and preserve the three slot dimensions. They commute with
the coordinate maps of the split. In each of the following alternatives
the final split is just after the external changes and before the internal
binary maps.

1. If the split at side $s$ came first and its real child starts with
   this step, its old charge above the real children of side $v$ was
   $cs^2+3(E+I)$. The new charge $2E+cS^2+3I$ saves
   $E-c(S^2-s^2)$. Take the larger of this and the saving from changing
   the three real maps. When a real child can have different minimizing
   roots, take the least such bound across those roots.
2. If the Cartesian binary step came first and **every** minimizing
   Cartesian child at $v$ takes the split, the old charge was
   $2(E+I)+5\cdot7^jv^2$. The new charge is $2E+5S^2+3I$.
   Subtraction gives a saving of $(7^j-4^j)v^2$. This case matters
   when two placements tie in the control.

The real leaves below the split and their multiplicities stay unchanged.
Take $J=100000$ at real orders below 228 and $J=10000$ otherwise.
Use the independent $2\times2\times2$ cubes of the
[earlier bound](joint-bound.md#two-quantities-in-an-optimal-square),
of which there are at least $ws^2/9$. At the covered orders the
checker verifies for every minimizing placement that
$$
 Jws^2\ge6C,\qquad 3J(G-11)\ge23C .
$$
Since $R\le2C/3$, there are at least $\lceil R/J\rceil$ such cubes.
Change that many to the seven-product formula. Each removes one product
and costs eleven linear gates. We have $L+11R=C+10R\le23C/3$, so
the linear saving is at least $L/J$ and the product saving at least $R/J$.

The check also covers real 40–43, 48–51, 55–59 and 63–67, and complex
14, 16 and 18. Shorter ranges without a certificate here remain open
for these methods. Strict improvement at every positive order would
already fail at real side one, with one product and no linear gates.

## Large orders from 500,000

This part works for every reference bill, even one that is inefficient
at equal prices. We use finitely many inequalities on the possible
pairs $(R,L)$, then show that no pair satisfying them can escape all
the listed grids. No averaging of circuits is required.

### The lower bounds

Put $W=\log_{32}14180$, $H=74/27$, $\nu=(1+w)/2$ and
$$
 B_{p,q}(n)=w\big[\nu(p+q)n^W+p c_w n^H\big].
$$
Use the nine price pairs $(p,q)$ in the [weighted proof](weighted-tail.md)
including $(0,1)$, with its tabulated $c_w$. For each such pair the
tiled reference satisfies $pL+qR\ge B_{p,q}(n)-8pw n^2$ here. Add
$(1,0)$ with $c_1=1.81$, $c_2=2.58$. We claim that all ten satisfy
$$
 qR+p(L+20wn^2)\ \ge\ B_{p,q}(n). \tag{3}
$$

For the new direction first prove the core bound
$L\ge B_{1,0}(s)-8ws^2$. Every core has $R\ge w\nu s^W$ by the
[rank induction](weighted-tail.md#a-lower-bound-that-survives-sharing).
Through side 20,480 minimize a lower bound on linear cost by the
ordinary recurrence. At a square rule with linear charge $a$ and
sharing rebate $z$ use
$$
 (r-u)L_{\rm low}(v) + u R_{\rm low}(v)+w(a-z)v^2.
$$
Indeed the shared quartet costs $3L_{\rm child}+R_{\rm child}$ before
its rebate. It is safe to lower-bound these two coordinates separately.
Take $R_{\rm low}$ from the rank floor with directed rounding.
Test both the independent and shared choices. Direct stopping costs
$w(ws-1)s^2$ in linear work, except that encoded direct stopping
is unavailable. Coordinate and rectangular costs carry over unchanged.
The checker compares the resulting lower bounds to upward-rounded
targets. The tightest sides are 1,664 real, 18 Cartesian and 896 encoded.

Above 20,480 use induction in all three modes. For each square step and
sharing choice the checked inequalities at $v_0=\lfloor20480/d\rfloor+1$ are
$$
 r-u>d^H,\qquad 1.81(r-u-d^H)v_0^{H-2}
          \ge8(r-u-d^2)-(a-z).
$$
Together with $r\ge d^W$, these give the desired bound at $dv$,
hence at $s$ by monotonicity of the target at these sizes.
For a rectangular step both positive powers gain a factor above 1.1,
and the negative term costs at most $32ws^2$ as in the weighted proof.
The surplus exceeds $24ws^2$ since $s^{H-2}\ge100$ and
$0.1(\nu+1.81)\cdot100>24$. Three real calls have the correct leading
power and $3(1.81)-2(2.58)=0.27$ of surplus on the second power.
This covers the quadratic shortfall after the split's four or five
linear operations per entry. Direct stopping suffices since
$s^{3-W}>6$ and $\nu+c_w\le4.08$.

For the tiled border let
$$
 f(v)=\nu v^{W-3}+c_w v^{H-3}-8/v.
$$
On $[16,n]$ the minimum is at an endpoint because $v^2 f'(v)$ is
decreasing. We have $f(16)>(8+1.81\cdot6-8)/16>1/2$ and
$f(n)<1/2$ at $n\ge500000$ since $n^{3-W}>10$. For $v<16$ the
prefix check gives $L(v)+wv^2\ge wv^3/2$. Thus the core contributes
at least $w s^3 f(n)$ and each tile of side $b$ contributes at least
$w b^3 f(n)$ after adding $wb^2$ to its linear charge.

The core and tiles together cover at least $n^3$ scalar terms. The
tile merges pay for this last adjustment except once per output tile.
With $x=\lceil n/b\rceil$, $y=\lceil s/b\rceil$ and
$z=\lceil(n-s)/b\rceil$, the unpaid amount is at most
$wb^2(x^2+z(x+y))\le8.5wn^2$, since $bx,by\le2n$ and $bz\le9n/8$.
Together with the $8wn^2$ in $f(n)$ this proves (3).

### Checking a finite set of corners

Give a candidate of padded side $S$ the adjusted pair $(r,a)$ of
products and linear cost **plus** $20wS^2$. For each interval $[l,h]$
of requested sides take candidates covering $h$ and sort by increasing
$r_i$. Write $\lambda=0.99$. Check

* $r_1\le\lambda B_{0,1}(l)$ and $a_m\le\lambda B_{1,0}(l)$,
* for every $i<m$, at least one of the ten pairs satisfies
  $$
  q r_{i+1}+p a_i\le\lambda B_{p,q}(l). \tag{4}
  $$

Suppose the reference is at $n\in[l,h]$. Choose the last index $i$
with $r_i\le\lambda R$. The first endpoint ensures that it exists.
If $i=m$, the last endpoint bounds $a_i$. Otherwise
$r_{i+1}>\lambda R$. Having also $a_i>\lambda(L+20wn^2)$ would
contradict (4) by (3). Hence the chosen circuit saves both percentages,
since subtracting $20wS^2$ removes at least $20\lambda wn^2$.
These tests cover the entire region of possible reference bills,
including points between supported price optima.

### The grid parameters and extension to every larger side

The [certificate](joint-grid.tsv) covers all real side parameters from
$N=500000$ to $DN=2{,}000{,}000{,}000$ with $D=4000$. Consecutive
closed intervals share an endpoint. Its 344 real intervals contain 2,224
plans and its 330 complex intervals contain 1,772. Search heuristics
only locate the intervals. The [checker](joint_grid.py) reconstructs
the bills and verifies coverage and all corner tests with integers and
rational numbers.

Each tuple $(j,d,z,m,b,k,i)$ specifies the following circuit.

1. Use the rank-preserving maps of the finite construction at base
   $d$ with $r$ products and $a$ linear gates. Group the products
   into $g=\lceil r/m\rceil$ batches, with spare slots zero-filled.
   Each batch uses the [pruned torsor grid](live-fibres.md) of capacity
   $z$ and $m$ simultaneous products, with charges $r_g,a_g$.
   The resulting identity has side $dz$, rank $gr_g$ and linear
   charge $az^2+ga_g$.
2. Transport $b$ binary factors across the identity. Each step maps
   side, rank and gates $(s,r,a)$ to $(2s,7r,4a+12r+3s^2)$.
   At each terminal term choose the $i$th pair in the sorted list
   of distinct (linear, product) charges at side $k$, starting at zero.
   The list combines the nine [point choices](weighted_replay.py)
   with zero through four padded transported binary levels followed
   by classical multiplication. For these latter complex choices use
   three real calls and $4k^2$ internal linear work. A point $(a_k,r_k)$
   gives the pair $(r r_k,wa k^2+r a_k)$ at side $sk$, plus $9(sk)^2$
   linear work for the external conversion when $w=2$.
3. Apply $j$ ordinary order-32 layers. Each sends products to $14180$
   times their old count and linear charge $A$ to
   $14180 A+104810w s^2$ where $s$ is the previous side. Add the
   adjustment once at the final padded side.

To extend the intervals, take the 48-product order-four base with 276
linear gates followed by two grids of 24 simultaneous products at
digit length ten. This gives side $D=4\cdot10^3$, rank
$\rho=7{,}365{,}261{,}936$ and linear charge $a_D=70{,}994{,}387{,}328$.
The checks $\rho^{27}\le D^{74}$ and $a_D\le20(\rho-D^2)$ imply that
both adjusted coordinates grow by at most $\rho$ per such layer.
Every $B_{p,q}$ grows by at least $D^H$. Thus both endpoints and (4)
remain true when multiplying an interval by $D$ and lifting each of its
circuits once. Repetition covers every larger order. The use of real
intervals avoids rounding at the boundaries.

## Verification

Run sequentially from this directory. The checks operate on circuit
counts and small base descriptions.

~~~sh
python3 -B -S joint_bound.py
python3 -B -S joint_small.py
python3 -B -S joint_bridge.py
python3 -B -S joint_grid.py --regenerate
~~~

The first checks the short cores and two-cube counts. The second checks
small orders and their borders. The third checks all core budgets
through 500,000. The last checks the lower bounds, reconstructs the
listed plans, then regenerates the certificate and requires byte equality.
For a quick check of the stored plans conditional on the lower bounds,
use the last command with the option `--receipts-only` in place of `--regenerate`.
