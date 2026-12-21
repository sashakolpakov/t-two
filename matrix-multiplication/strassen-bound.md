# Arithmetic against recursively tiled Strassen multiplication

**For every integer order from 4,096 onward**, explicit dense real
circuits save at least **19.31%** of the total arithmetic of the
standard Strassen family defined below. Against the 15-addition
Strassen–Winograd family the saving is **15.95%**. Granting the
reference a binary step with only 12 additions still leaves **11.28%**.
The reference chooses its own recursion, stopping orders, tiling and
padding. The theorem also covers Cartesian complex inputs and outputs.

[Proofs and printed circuit](../manuscript/balanced-products.pdf) ·
[TeX](../manuscript/balanced-products.tex) ·
[Exact comparisons](integer_depth.py)

| Every order from | Real 18 | Real 15 | Real 12 | Complex 18 | Complex 15 | Complex 12 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 12.59% | 8.68% | 4.27% | 7.58% | 3.64% | — |
| 1,024 | 15.92% | 12.10% | 7.79% | 10.38% | 6.53% | 0.83% |
| 2,048 | 17.49% | 13.72% | 9.48% | 11.79% | 7.73% | 2.35% |
| 4,096 | 19.31% | 15.95% | 11.28% | 13.92% | 10.83% | 4.92% |
| 6,144 | 21.52% | 17.97% | 13.04% | 18.47% | 14.91% | 10.60% |
| 8,192 | 23.24% | 19.42% | 15.20% | 20.80% | 17.94% | 12.50% |
| 12,288 | 25.93% | 23.03% | 18.09% | 22.91% | 19.74% | 15.16% |
| 49,149 | 27.32% | 24.47% | 19.61% | 24.39% | 21.28% | 16.80% |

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

## Keep the depth integral

Set $a=w(c-1)$. Define
$$
D(s)=\min_{j\in\mathbb Z_{\ge0}}\{bs^3(7/8)^j+as^2(7/4)^j\},
\qquad H(s)=D(s)-cws^2.
$$

**Every allowed tree costs at least $H(s)$.** The uniform-depth
formula provides a lower bound even when the tree is nonuniform.
Indeed the difference between successive terms in the minimum has
the sign of $6a\,2^j-bs$. Thus the first $j$ with $bs\le6a\,2^j$
minimizes the expression. At $s\ge16$ the minimizing depth increases
by exactly two when $s$ quadruples, so $D(4s)=49D(s)$.

Write $H(s)=s^3\phi(s)-ws^2$ with
$$
\phi(s)=\min_{j\ge0}\left[b(7/8)^j+
             \frac a s\big((7/4)^j-1\big)\right].
$$
Every branch decreases weakly, and every branch multiplied by $s$
increases. Consequently $\phi$ is nonincreasing and
$s\phi(s)\ge\phi(1)=b\ge w$ is nondecreasing. So is $H(s)$.

Induct on the finite tree. Depth zero covers direct stopping. Padding
is covered by monotonicity. At $s\ge2$, separating depth zero yields
$$
H(s)=\min\{bs^3-ws^2,\ 7H(s/2)+3cw(s/2)^2\},
$$
so any allowed split suffices by monotonicity. At one the children
alone suffice. The two fields satisfy
$\phi_2(s)=3\phi_1(3s/2)\le3\phi_1(s)$, giving $H_2(s)\le3H_1(s)+s^2$.

For each box put $v=\max(x,y,z)\le s$. Then
$$
H(v)+wxz=\phi(v)v^3-w(v^2-xz)\ge\phi(v)xyz\ge\phi(s)xyz
$$
by $v^3-xyz\ge v(v^2-xz)$ and $v\phi(v)\ge w$.
Sum over the boxes and subtract $ws^2$ once.

## One replacement without a circuit table

For the real split, stop and pad subfamily, a single 48-way step over
optimally stopped children already saves at least **1.62%** against
standard Strassen and **1.53%** against Winograd from order 4,096.
Section 5 of the [paper](../manuscript/balanced-products.pdf) derives
these numbers from $H$ and the 410-gate certificate alone. It allows
the reference and its children to choose the stopping depth. The larger
bounds above use the following additional circuit data.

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

The [integer verifier](integer_depth.py) uses the [table builder](strassen_bound.py),
including its digest check. For each starting order it maximizes
$U_w(n)/H(n)$ through 49,148. Multiplication of $D(n)$ by $8^j$
gives $7^j n^2(bn+a2^j)$, so all comparisons use integers.

Put $\lambda=205/16=410/(48-16)$ and $V(n)=U_w(n)+\lambda w n^2$.
For the entire band $12{,}288\le m\le49{,}148$, the verifier also
checks $V(m)\le\alpha D(m-1)$ with
$$
\alpha=(7419,7710,8206,7718,8036,8493)/10000
$$
in column order. For larger $n$ write $m=\lceil n/4\rceil$. Then
$$
 V(n)\le48V(m),\qquad D(n-1)\ge49D(m-1)
$$
because $n\le4m$ and $n-1\ge4(m-1)$. Thus for every $k\ge0$ and
$n\ge12{,}287\cdot4^k+1$ the ratio $V(n)/D(n-1)$ is at most
$\beta=\alpha(48/49)^k$. Indeed $m-1=\lfloor(n-1)/4\rfloor$,
so there are at least $k$ steps before reaching the checked band.
Since $\lambda\ge\beta c$, subtracting $\lambda w n^2$ gives
$U_w(n)\le\beta H(n)$. The first step alone covers all rows
through 12,288 beyond the finite check. Each further step improves
the bound. This argument concerns arithmetic. The measured GPU
schedules stop at large dense leaves.

## Verification

Run sequentially from this directory. The first checks the signed
maps, the second replays both fields of the finite table, and the
third handles the new comparison and the induction constants.

~~~sh
python3 -B -S check_pairs.py
python3 -B -S select_pairs.py
python3 -B -S integer_depth.py
~~~
