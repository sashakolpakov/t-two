# Fewer total operations and fewer products in the same circuit

**Theorem.** Choose any minimizer at equal prices of the
[179-step control](double-lift.md#what-is-compared) with its repeated
children, sharing and optional tiled border. Let $w=1$ for real matrices
or $2$ for Cartesian complex matrices. For every $n\ge231$, if its
charges are $(C,R)$, a single circuit for the same dense multiplication
has charges $(C',R')$ satisfying
$$
 C-C'\ge w n^2,\qquad R-R'\ge \lceil w n^2/16\rceil.
$$
Each real addition, subtraction, fixed nonunit scale or input-dependent
product counts once in $C$. Only the last category counts in $R$. Signs
and copies are free. Both sides pay for conversion, padding and assembly.
For $L=C-R$, the same circuit also satisfies
$$
 L-L'\ge \tfrac{63}{64}wn^2.
$$
Thus every nonnegative price pair on linear operations and variable
products, with at least one price positive, favors this replacement over
the fixed reference. The statement does not reoptimize the reference
after changing the prices.

The comparison uses the products of the chosen total-cost optimum. A
product-only optimizer may choose another reference. The replacement
may specialize individual child occurrences. The margins are additive.
A different [construction](joint-percentage.md) gives a fixed percentage
at every order from 231. Neither result estimates GPU time.

## Two quantities in an optimal square

Consider a square of side $s$ before attaching a border. Work in real,
Cartesian or internal [three-point coordinates](eisenstein.md), counting
both complex modes with $w=2$. Start at the root. At each
[shared path](path-sharing.md) leave the entire four-child computation
intact and continue down isolated calls only. Every child visited in this
way is priced at ordinary equal prices. Track two quantities.

* $G$ counts saved linear gates at fixed products. At each visited LITA
  node use the [common shear and pin](fixed-origin.md), [closing
  pairs](pinned-boundary.md) and [ordinary sums](path-sums.md). Use the
  [same-rank smaller maps](pinned-prices.md) and
  [rectangular reduction](hk-gauge.md) where applicable.
* $B$ counts disjoint classical $2\times2\times2$ cubes in direct
  leaves outside all shared paths. These are disjoint sets of scalar
  product terms. Their input or output addresses can coincide.

For every minimizing square we claim
$$
 G\ge \tfrac{35}{16}w s^2\quad(s\ge225),\qquad
 B\ge w s^2/9\quad(s\ge2). \tag{1}
$$
The first quantity pays for exploiting the second.

### Finite check including ties

Run [the verifier](joint_bound.py) with

~~~sh
python3 -B -S joint_bound.py
~~~

It computes the [control prices](path_prices.py) including the higher
product prices inside shared paths. At each side through
$7,168=32\cdot224$ reconstruct every root branch that attains the
minimum. For each quantity add the contributions of visited children
and take the least bound over minimizing branches. The two worst cases
can come from different branches. Both lower bounds hold for every
minimizer because each visited child has a positive coefficient on its
total charge and hence must itself minimize at equal prices.

* A direct real leaf has $G=0$, $B=\lfloor s/2\rfloor^3$. Decompose a
  direct Cartesian product into four such leaves and two coordinate
  additions per output. This preserves its original charge
  $4(2s-1)s^2+2s^2$ and $4s^3$ products.
* A complex split contributes three real children with unchanged conversion
  cost. A rectangular step contributes $15$ children of side
  $x=\lceil s/3\rceil$ and $60$ of side $h=\lceil s/6\rceil$. Its maps
  save $wx(2\lceil s/2\rceil-x)$.
* At a square step of side $d$ and rank $r$ put $v=\lceil s/d\rceil$.
  If $u$ paths are shared including their binary multiplicity, visit
  $r-4u$ children of side $v$. Use $u=0$ for the independent branch.
  The map saving is $wgv^2$, with $g$ the difference of the linear bills
  before the identical sharing rebate. All path multiplicities, products
  and rebates are checked unchanged.

The lowest $G/(ws^2)$ for $225\le s\le7168$ is $2243/961$, first at
real side 868 and side 434 in both complex modes. There are 276, 15
and 73 sides with tied root branches respectively through 7,168.
The check of $B$ starts at side two.

### Induction beyond 7,168

Prove the real case first at each larger side.

* Direct real stopping loses to the padded binary step with direct
  children of side $v=\lceil s/2\rceil$, since
  $(14v+8)v^2<(4v-3)(2v-1)^2$ for $v\ge18$.
  Direct Cartesian stopping loses to three real calls plus $5s^2$
  operations for $s>2$. Encoded stopping uses a split.
* Three real calls suffice for both complex inequalities. The rectangular
  rule has $x\ge225$ and $15x^2\ge s^2$, so its first group suffices.
* All 179 steps satisfy $2\le d\le1024$, $g\ge0$ and $r-4u\ge d^2$.
  Thus $v\ge8$ and isolated children supply $B$ by induction.
  For $d\le32$, $v\ge225$, so those children supply $G$ as well.
  For $d>32$ the verifier checks $16g\ge35d^2$ directly. That node's
  own map saving suffices even if $v<225$.

## Preserve the border and change individual leaves

The core has side $s\ge7n/8$, so $s\ge225$ for $n\ge257$. For
$231\le n\le256$ the verifier checks every allowed core $s\le224$
and tile $b\le n$. With $x=\lceil n/b\rceil,y=\lceil s/b\rceil$ and
$z=\lceil(n-s)/b\rceil$, there are $z(x^2+xy+y^2)$ tile calls, that
many merges less $x^2+z(x+y)$, and $wn^2$ assembly operations. Each
merge costs $wb^2$. Every such short-core bill exceeds the full square
price, by at least 202,813 real or 1,680,243 complex. Thus (1) applies
to the chosen core. Leave the border and exterior conversions alone.

Set $M=\lceil wn^2/16\rceil$. There are enough cubes since
$B\ge49wn^2/576$ and $B$ is integral. Replace exactly $M$ cubes by
the [seven-product binary formula](transported.md#give-both-sides-the-order-two-changes).
Each changes eight products and four additions to seven products and
fifteen additions. It costs ten extra operations overall and removes one
product. Group a cube's contributions before summing with other terms
at each output. This leaves the remaining merge count unchanged.
No changed leaf is on a shared path, so these choices are independent. The equal-price
control could also be offered arbitrary individual replacements of this
kind on unshared classical cubes. Without the map saving each would
increase the bill by ten, so the control minimum stays unchanged.

Consequently $R-R'=M$ and
$$
 C-C'\ \ge\ \tfrac{35}{16}w(7n/8)^2-10M
 \ \ge\ \tfrac{1075}{1024}wn^2-10
 \ \ge\ wn^2 .
$$
Counting just the linear gates, each cube adds eleven. Hence
$$
 L-L'\ge\tfrac{1715}{1024}wn^2-11M
       \ge\tfrac{1011}{1024}wn^2-11
       \ge\tfrac{63}{64}wn^2
$$
because $n\ge231$. More generally any integer between zero and $\lfloor49wn^2/576\rfloor$
may replace $M$ in the first inequality. This gives a choice of how much
of the linear saving to spend on removing products.
