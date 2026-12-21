# Arithmetic against recursively tiled Strassen multiplication

**For every integer order from 8,192 onward**, a six-torsor
construction with a rank-48 extension saves at least **24.17%**
of the total real operations of the standard Strassen family
defined below. The savings against the 15- and 12-addition charges
are **20.41% and 16.27%**. These are arithmetic bounds. The measured
GPU schedules use different circuits.

[Proofs and printed circuit](../manuscript/balanced-products.pdf) ·
[TeX](../manuscript/balanced-products.tex) ·
[Cycle proof](cycle_bound.py) · [Larger circuit collection](integer_depth.py)

| Every order from | Real 18 | Real 15 | Real 12 | Complex 18 | Complex 15 | Complex 12 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 12.59% | 8.68% | 4.27% | 7.58% | 3.64% | — |
| 1,024 | 15.92% | 12.10% | 7.79% | 10.38% | 6.53% | 0.83% |
| 2,048 | 17.49% | 13.72% | 9.48% | 11.79% | 7.73% | 2.35% |
| 4,096 | 19.31% | 15.95% | 11.28% | 13.92% | 10.83% | 4.92% |
| 6,144 | 21.52% | 17.97% | 13.04% | 18.47% | 14.91% | 10.60% |
| 8,192 | 24.17% | 20.41% | 16.27% | 20.80% | 17.94% | 12.50% |
| 12,288 | 25.93% | 23.03% | 18.09% | 22.91% | 19.74% | 15.16% |
| 49,149 | 27.32% | 24.47% | 19.61% | 24.39% | 21.28% | 16.80% |

Entries are guaranteed percentage reductions. The dash leaves a case
open. A variable real product, a real addition or subtraction, and a
fixed nonunit scale each cost one. Signs and copies are free. A fused
multiply-add counts as two. The [GPU comparison](balanced-strassen.md)
uses different circuits with large dense leaves. These percentages
describe exact arithmetic and give no bound on elapsed time.

## Reference family and lower bound

For a rectangular product $(x,y,z)$ the middle dimension is contracted.
Let $w=1$ for real data and $w=2$ for complex data. Put $b=2(2w-1)$,
$c\in\{6,5,4\}$, $a=w(c-1)$. The column header is $3c$. A reference
tree may independently choose the following operations at every node.

1. A direct stop costs at least $bxyz-wxz$. This is exact for ordinary
   real dot products and grants a discount on ordinary complex products.
2. With $A,B,C$ the three rounded-up half sizes, a split uses seven
   children at least this large and pays at least
   $w[(c-1)(AB+BC+AC)+3AC]$ extra. The [standard schedule](blocked_bench.py)
   pays $(5,5,8)$ block additions across the three maps. Winograd pays
   $(4,4,7)$. We also report a discounted $(3,3,6)$ charge.
3. A complex node may use three real products of the same shape and
   pay at least $xz$ extra for conversion and assembly.
4. Partition the triples into disjoint boxes $(x_i,y_i,z_i)$, use a
   full rectangular child per box and pay at least
   $w(\sum_i x_i z_i-xz)$ for merging useful outputs.
5. Pad any dimensions and crop freely, paying the full padded bill.

Sharing transforms across children below those charges, special
rectangular identities and pruning inside a charged call can fall
outside the family. Both sides can separate rectangular edge strips.

For $r=7/8$, $u=7/4$ every reference cost is at least
$$
H(x,y,z)=\min_{j\in\mathbb Z_{\ge0}}
\left[bxyz\,r^j+\frac{a}{3}(xy+yz+xz)(u^j-1)\right]-wxz .
$$
Induct on the tree. Depth zero covers direct stopping. Each branch
increases in $y$. Once $y\ge1$ its coefficient of $x$ is at least
$wz(r^j+u^j-2)\ge0$ since $ru>1$. The same holds for $z$. This
covers padding and rounding each half up, starting with the contracted
dimension even if $y=1$. At exact halves the split charge plus seven
copies of the bound equals the same minimum restricted to $j\ge1$.
For a tiling, $(H+wxz)/(xyz)$ decreases weakly in each dimension.
Multiply the parent rate by each box volume, sum and subtract $wxz$
once. In complex conversion the volume coefficient triples and the
surface coefficient doubles, giving $H_2\le3H_1+xz$.

On squares write $H(s)=H(s,s,s)$ and
$$
D(s)=H(s)+cws^2=\min_{j\ge0}\{bs^3(7/8)^j+as^2(7/4)^j\}.
$$
The difference between successive terms has the sign of
$6a\,2^j-bs$. Take the first $j$ with $bs\le6a\,2^j$.
At $s\ge16$ the minimizing depth increases by exactly two when
$s$ quadruples, so $D(4s)=49D(s)$.

## The real guarantee from 8,192

The [new verifier](cycle_bound.py) uses a smaller construction than
the earlier circuit collection. It counts the [six-label cycle](cycle-eight.md)
directly from the eight block triples and their ordered omissions.
Each core has side $s=2t^2 k$ with $20\le t\le48$ and $4\le k\le16$.
The point products are classical $k\times k$ products. Each core
pays its full linear maps, odd-length scales and transposed output.

For an edge box set $E=T+xz$ where $T$ is its bill. The shift includes
merging when combining disjoint boxes. Let $a,b,c$ now denote floor
half sizes. Use the cheaper of direct multiplication and a standard
split of the even part with the remainder evaluated directly.
$$
 E(x,y,z)=\min\{2xyz,\ 7E(a,b,c)+5(ab+bc+ac)+2(xyz-8abc)\}.
$$
Skip the split if any half vanishes. For $s<n$, put $d=n-s$. The
core and the three boxes partitioning its complement cost
$$
 C(t,k)+s^2+E(d,n,n)+E(s,d,n)+E(s,s,d)-n^2.
$$
For $s\ge n$ use the full padded core bill $C(t,k)$. At each distinct
side keep the cheapest core. Choose the least bill $U(n)$ among the
four nearest distinct sides below $n$ and four nearest at least $n$.

[Exact checks](cycle-bound.json) cover every integer from 8,192 through
32,764. The worst ratios all occur at **8,255**, with the 8,192 core
and three edge products. The total is 293,705,264,469 operations.
For the three real columns the checks give
$$
 U(n)/H(n)\le(0.7583,0.7959,0.8373),\qquad
 \frac{U(n)+(205/16)n^2}{D(n-1)}\le(0.7600,0.7978,0.8395).
$$
Use the balanced order-four step on $m=\lceil n/4\rceil$ above the
checked band. Its shifted cost is at most 48 times the child value.
The shifted denominator grows at least 49-fold by $n-1\ge4(m-1)$.
After just one step each shifted ratio is below its corresponding
first bound. Subtracting $(205/16)n^2$ suffices since $205/16>c$.
This proves the uniform real row above. The earlier standalone
23.24% guarantee used the selected-pairs objective and was tightest
at 8,218. The revised construction pays **283,561,030,180** there
instead of 293,651,359,372.

### At the exact order 8,192

The reference minimum is attained with depth 10 and side-eight
leaves. The cycle has two useful realizations.

| Circuit | Classical leaf | Variable products | Linear work | Total |
|---|---:|---:|---:|---:|
| Standard | 8 | 144,627,327,488 | 234,616,753,984 | 379,244,081,472 |
| Winograd | 8 | 144,627,327,488 | 216,605,446,912 | 361,232,774,400 |
| Cycle with binary split | 8 | 114,579,981,824 | 162,150,494,272 | 276,730,476,096 |
| Cycle | 4 | 97,137,107,264 | 177,746,684,464 | 274,883,791,728 |

The side-eight construction uses $t=16$ and one standard split per
point. It commutes two sums on each input and the test through the
grid so they are formed once before expansion. It saves **27.03%**
against standard Strassen, including those shared sums. The proof
and seven forms appear in Section 8 of the [paper](../manuscript/balanced-products.pdf).
At $t=32$ with side-four leaves the saving is **27.52%** against
standard and **23.90%** against Winograd. Giving the reference the
12-addition discount leaves a **19.91%** guarantee at that order.

The side-four circuit saves at least **24.35%** against standard
Strassen at this order even for variable product prices from half
to eight times the addition price. Set $b=1+p$ for price $p$ in the
real lower bound. At $p=1/2$ and $8$ the optimal depths are 9 and
12. The same circuit meets the ratio at both endpoints. Against
each fixed reference tree the weighted cost difference is affine
in $p$, so the bound holds throughout the interval even when the
reference reoptimizes. A scalar price model omits memory and
instruction scheduling.

The [side-eight Metal comparison](cycle-gpu.md) charges extra additions
for padding and for regenerating one partial sum in three strips. Its
executed schedule saves **24.87%** in scalar arithmetic. The side-four
version remains untimed. The [large-leaf experiment](six-way.md) uses
1,024-side leaves at 8,192. Its exact cost reduction is **1.83%**.

## One replacement without a circuit table

For the real split, stop and pad subfamily, a single 48-way step over
optimally stopped children already saves at least **1.62%** against
standard Strassen and **1.53%** against Winograd from order 4,096.
Section 5 of the [paper](../manuscript/balanced-products.pdf) derives
these numbers from $H$ and the 410-gate certificate alone. It allows
the reference and its children to choose the stopping depth. The other
rows of the table use the additional circuit data below.

## Other bounds from the larger circuit collection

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

Run sequentially from this directory. The first two checks suffice
for the new real row at 8,192. They expand the printed order-four
circuit and verify the cycle and the integer inequalities.
The third reads the existing timings and checks the represented
operation counts. The remaining commands check the larger circuit
collection and its previous bounds.

~~~sh
python3 -B -S check_printed.py
python3 -B -S cycle_bound.py | diff -u cycle-bound.json -
python3 -B -S measured_counts.py | diff -u six-way/operations.csv -
python3 -B -S check_pairs.py
python3 -B -S select_pairs.py
python3 -B -S integer_depth.py
~~~
