# Total arithmetic against recursively tiled Strassen multiplication

**For every integer order from 4,096 onward**, explicit dense real
circuits save at least **19.14%** of the total arithmetic of the
standard Strassen family defined below. Against the 15-addition
Strassen–Winograd family the saving is **15.60%**. Granting the
reference a binary step with only 12 additions still leaves **10.80%**.
The reference chooses its own recursion, stopping orders, tiling and
padding. The theorem also covers Cartesian complex inputs and outputs.

| Every order from | Real 18 | Real 15 | Real 12 | Complex 18 | Complex 15 | Complex 12 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 12.27% | 8.52% | 3.42% | 7.06% | 3.05% | — |
| 1,024 | 15.59% | 11.94% | 6.97% | 9.85% | 5.93% | 0.62% |
| 2,048 | 17.15% | 13.54% | 8.64% | 11.26% | 7.38% | 2.12% |
| 4,096 | 19.14% | 15.60% | 10.80% | 13.60% | 9.82% | 4.68% |
| 6,144 | 20.95% | 17.49% | 12.79% | 18.21% | 14.62% | 9.75% |
| 8,192 | 22.62% | 19.22% | 14.62% | 20.49% | 17.00% | 12.27% |
| 12,288 | 25.57% | 22.30% | 17.87% | 22.71% | 19.31% | 14.71% |

Entries are guaranteed percentage reductions. The dash leaves a case
open. A variable real product, a real addition or subtraction, and a
fixed nonunit scale each cost one. Signs and copies are free. A fused
multiply-add counts as two. The [GPU comparison](balanced-strassen.md)
uses different circuits with large dense leaves. These percentages
describe exact arithmetic and give no bound on elapsed time.

## Reference family

Let $w=1$ for real data and $w=2$ for complex data. Set $b=2(2w-1)$.
Fix $c\in\{6,5,4\}$. The column header is $3c$, the number of block
additions charged per split. The reference can use any finite tree
of the following rules, with independent choices in the children.

1. A direct product at side $s$ pays at least $b s^3-ws^2$. Real dot
   products attain this. A conventional complex dot product pays
   $8s^3-2s^2$, above the allowed floor.
2. A split uses seven children at $u\ge\lceil s/2\rceil$ and pays
   at least $3cw u^2$ above them. The [standard sums](blocked_bench.py)
   use 18 additions and the [Winograd sums](arithmetic-cover.md)
   use 15. The 12-addition column permits a discount down to the
   internal charge of the [transported binary maps](transported.md),
   even dropping their external changes.
3. A complex product can instead use three real products at the same
   side and pay at least $s^2$ for conversion and assembly together.
   Both Cartesian Gauss and [three-point coordinates](eisenstein.md)
   satisfy this allowance.
4. A tiling partitions the $s\times s\times s$ cube of triples of
   indices into disjoint boxes with sides $x_i,y_i,z_i$. Compute
   each box by a full padded square child of side
   $v_i\ge\max(x_i,y_i,z_i)$. The middle index is contracted. Only
   the $x_i z_i$ useful outputs require merging, at total cost
   $w(\sum_i x_i z_i-s^2)$. Tiling can recur. This includes arbitrary
   choices of a square core with tiled borders.
5. Padding to a larger side and cropping are allowed at zero copy
   cost. Each padded call pays the full chosen bill at its padded side.

The comparison includes all trees satisfying these charges. Pruning
the interior of a padded call, sharing wires across independent
children below the stated overhead, or using a different rectangular
primitive can take an algorithm outside the family. The rank-48
formula belongs to the candidate's menu. No optimality of a
particular implementation of Strassen is assumed.

## A lower bound that survives tiling

Write
$$
 p=\frac{160}{57},\qquad
 q=\frac{46w(c-1)}{11b},\qquad
 \gamma=\frac{bq+w(c-1)}{q^{p-2}} .
$$
Here $2^p<7$. For $x\ge1$ put
$$
 \phi(x)=
 \begin{cases}
 b & x\le q,\\
 \gamma x^{p-3}-w(c-1)/x & x>q ,
 \end{cases}
 \qquad F(x)=x^3\phi(x)-wx^2 .
$$

**Claim.** Every reference bill at side $s$ is at least $F(s)$.

The choice of $q$ minimizes $(bx+w(c-1))/x^{p-2}$ over $x>0$.
Consequently $F(x)\ge\gamma x^p-cwx^2$ everywhere, with equality
above $q$. The two branches meet with the same derivative. For
$x>q$, $x^2\phi'(x)=w(c-1)-(3-p)\gamma x^{p-2}$ starts at zero
and decreases. Thus $\phi$ is nonincreasing, while $x\phi(x)$ is
increasing and at least $w$. It follows that $F$ is nondecreasing,
so padding preserves the claim.

Direct stopping satisfies it since $\phi\le b$. For a binary split
at $s\ge q$, the induction hypothesis gives
$$
 7F(u)+3cw u^2
 \ge 7\gamma u^p-4cw u^2
 \ge \gamma(2u)^p-cw(2u)^2=F(2u)\ge F(s).
$$
For $s<q$ evaluate the lower bound on the children at $s/2$ by
monotonicity, for $s\ge2$. The surplus over $F(s)$ is
$s^2[6w(c-1)-bs]/8\ge0$. At side one the seven child bills alone
suffice. For complex conversion, the definitions give
$\phi_2(s)=3\phi_1(3s/2)\le3\phi_1(s)$, so
$3F_1(s)+s^2\ge F_2(s)$.

For a tiled box suppress its index and first reduce the lower bound
to $v=\max(x,y,z)\le s$. Then
$$
 F(v)+wxz\ge\phi(s)xyz .
$$
Indeed $v^3-xyz\ge v(v^2-xz)$ and $v\phi(v)\ge w$. This pays the
difference between a full padded output and the useful part. Sum over
the boxes, use $\sum_i x_i y_i z_i=s^3$, and subtract $ws^2$ exactly
once. This proves the claim by induction on the tree.

## Explicit upper bound and extension to all larger orders

Let $U_w(n)$ be the cost of the following candidate.

* Through 16,384 take the sum of the linear and product columns of
  the [selected-pairs table](selected-pairs.tsv). Its [construction
  and recipe decoder](selected-pairs.md) use signed paths, changes
  of origin, shared lifts and torsor cycles. Different orders use
  different recipes.
* From 16,385 through 49,148 minimize $rU_w(m)+wa m^2$ over the
  [square steps](path_prices.py) of side $2\le d\le64$, rank $r$ and
  independent linear price $a$, where $m=\lceil n/d\rceil$. These
  are the closing and gauge options with no path rebate. Child sides
  are at least 257 and are strictly smaller than the parent.
* From 49,149 use the [balanced order-four formula](balanced-strassen.md)
  with $m=\lceil n/4\rceil$ and bill $48U_w(m)+410w m^2$.

The [integer verifier](strassen_bound.py) checks the table digest and
tests $U_w(n)\le(1-\delta)F(n)$ at each covered finite order. It uses
the largest listed reduction $\delta$ applicable there. All these
orders exceed $q$. Move the quadratic term to the left and take
57th powers of positive numbers. The right side then uses only
$\gamma^{57}=(bq+w(c-1))^{57}/q^{46}$ and $n^{160}$.

For the last step, $m\ge12{,}288$, so each child already has the
strongest reduction in its column. This is why the finite interval
continues through $4(12{,}288-1)$. Since $n\ge4m-3$ and $n\le4m$,
$$
 \frac{F(n)-48F(m)}{m^2}
 \ge\gamma m^{p-2}\big[(4-3/m)^p-48\big]+32cw.
$$
The verifier proves $\gamma>3w$, $m^{p-2}>800$ and
$(4-3/m)^p>48.9$ already using $m\ge4097$. Every listed $\delta$
is at most $0.26$. Hence $(1-\delta)(F(n)-48F(m))\ge410wm^2$,
which proves the required upper bound at $n$.

## Verification

Run sequentially from this directory. The first checks the signed
maps, the second replays both fields of the finite table, and the
third handles the new comparison and the induction constants.

~~~sh
python3 -B -S check_pairs.py
python3 -B -S select_pairs.py
python3 -B -S strassen_bound.py
~~~
