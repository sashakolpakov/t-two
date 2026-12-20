# Exchanging two lifts in the matrix multiplication tensor

**For every real order $n\ge3,687$ and every complex order $n\ge3,656$, the combined circuit saves at least 0.01% of the arithmetic against the path-optimized control.** At 3,686 real and 3,655 complex the corresponding prices tie. The proof uses a change in the order of evaluation of tensor factors and the existing torsor grids. The second part of the proof has no upper cutoff.

| Minimum saving | Every real order from | Every complex order from |
|---:|---:|---:|
| 0.01% | 3,687 | 3,656 |
| 0.05% | 3,688 | 3,656 |
| 0.10% | 3,688 | 3,657 |
| 0.25% | 5,892 | 3,657 |
| 0.50% | 5,953 | 3,658 |
| 0.75% | 50,698 | 38,653 |
| 1% | 60,490 | 38,659 |
| 5% | 524,288 | 262,144 |

Both fields save at least **0.4% at every multiple of 128 from 3,456**, **0.75% at every multiple of 1,024 from 2,048**, and **2% at every power of two from 2,048**. These are sufficient bounds. The reported 5% starting orders in particular make no minimality claim.

## What is compared

Use the [179-step control](path_prices.py), including 28 pinned LITA bases, four-term path sharing at all depths, transported binary factors, classical stopping, the shortened Hopcroft–Kerr split, real conversion, the choice of internal complex coordinates and an optional tiled border. Include the new corner change below on **both** sides. Every method starts with the two dense input matrices and returns their product, using Cartesian coordinates at the complex interface.

Count one real operation per addition, subtraction, variable product or nonunit scaling. Copies and signs are free. Count a fused multiply-add as two. Charge both encoders, the decoder, all changes of coordinates, padding and output assembly. The comparison minimizes these prescribed bills. It gives upper bounds on matrix multiplication and a lower bound on this specific control's price. It makes no assertion of minimal tensor rank, numerical stability, memory traffic or device throughput.

The [finite table](double-lift.tsv) separates four menus. Each optimizes its own border.

* **Control** uses the recursion above.
* **With grids** also offers the [revised grid menu](aligned-maps.md), with the same corrected prices on ordinary outer steps and square point products.
* **With exchange** offers the control and the two-lift step below. Its bases and transported factors are already available consecutively in the control.
* **Combined** takes the cheaper core per side, including the side used for tiles. The [large-order proof](#beyond-the-finite-table) also allows repeated grids at sufficiently large orders.

| Real order | Control | With grids | With exchange | Combined saving |
|---:|---:|---:|---:|---:|
| 1,024 | 891,175,232 | 891,175,232 | 891,175,232 | 0 |
| 4,096 | 41,943,103,808 | 39,972,019,008 | 41,943,103,808 | 4.6994% |
| 13,312 | 1,064,187,448,176 | 1,064,187,448,176 | 1,046,261,309,952 | 1.6845% |
| 25,600 | 6,393,858,973,375 | 6,393,858,973,375 | 6,293,553,884,575 | 1.5688% |
| 50,176 | 40,814,195,448,852 | 40,814,195,448,852 | 40,506,930,117,339 | 0.7528% |
| 65,536 | 85,545,386,598,960 | 81,181,572,809,728 | 84,884,890,135,500 | 5.1012% |

At 25,600 the two winning real circuits have exactly **2,289,779,310,000 variable products** each. The exchange saves 100,305,088,800 linear operations. At 13,312 the separate optima trade arithmetic for products. The variable product count rises from 396,684,252,160 to 406,110,315,520 as the total operation count falls. Distinguish a fixed pair of levels, where reordering preserves all products, from a minimum over pairs and leaf choices.

## The common additive gauge

Write the [LITA](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py) base as $2D$, put $t=D-2$, and use the [signed lift and margins](transported.md#reuse-the-original-margins). A choice of potential on the vertices, modulo constants, acts additively on the entries. In the first slot put $\lambda_D=C_D$ and all ordinary $\lambda_i=0$, where $C_D$ is the closing column offset for block zero. For $\sigma=(1,-1,-1,1)$ use
$$
 Y'_b(i,j)=Y_b(i,j)+\sigma_b(\lambda_i-\lambda_j).
$$
Shift row margin $R_b(i)$ by $\gamma_b+2\lambda_i$ and column margin $L_b(i)$ by its negative, where $\gamma_0=-t(\rho_D-\lambda_D)$ and $\gamma_3=t\lambda_D$. The ordinary rows still carry the existing $-2g$ shift.

In a triangle the added differences telescope, including the mixed three-block forms because the negative sign on one edge compensates its opposite block sign. Ordinary edges only see paired margins, so the two constant shifts cancel. At the boundary, for example, $R_3(D)+L_3(i)-2Y_1(i,D)$ gains $2\lambda_D-2\lambda_D=0$. The two closing margins used in each center form also cancel. The [formal verification](corner_gauge.py) compares every boundary and center factor, both directions of the ordinary pair and every affected triangle type on independent symbols.

The advantage comes from reusing the weighted edges already needed for triangles. For example $Y'_0(i,D)=X_0(i,D)-\rho_i$ and $Y'_2(i,D)=X_2(i,D)$. With the shifted margins the four ordinary row and column formulas can read weighted entries directly. This saves $4D+1$ scales with two extra sums in the closing margins, a net **$4D-1$** operations in the first slot. At base 32 this takes the map bill from 104,873 to 104,810. At real order 256 the common control therefore falls from 20,324,672 to 20,320,640. The three extensions tie the new control there.

## Why exchanging the two lifts saves operations

A tensor product of two matrix multiplication identities gives the identity at the product order by writing each matrix index as a pair. In each of its three slots the two linear maps act on different index sets. The exchange does the expensive changes of coordinates while the *other* index set is still small.

### Where to split a map

For a base of order $a=2d$ and rank $r_a$, write each forward slot $s$ (left, right, test) as
$$
 \mathbb F^{a^2}\xrightarrow{F_{a,s}}\mathbb F^{K_a}
 \xrightarrow{S_{a,s}}\mathbb F^{m_a}.
$$
Here $\mathbb F$ is the real or complex field. Use the [four-term paths](path-sharing.md#a-path-and-a-change-of-its-paired-bases). There are $e_a=3(d(d-1)-1)$ disjoint paths, each having one repeated signed wire in each slot. Leave $u_a=r_a-4e_a$ isolated terms. Index the outputs of each forward map by the $m_a=u_a+3e_a=r_a-e_a$ groups produced by identifying those repeated wires. Other coincidences need no identification.

Bring the $d$ sums $Y_1(i,i)+g$ to the front and keep the boundary edges already scaled in the first slot. The interface has
$$
 K_a=4d(d+1)+3+d+2+2d+2+2(d+1)=4d^2+9d+9
$$
wires. These are the off-diagonal entries across the four blocks, three corners, the diagonal sums, $g$ and $2g$, the shifted ordinary rows, the two closing rows and all columns. The [dependency check](lift_prefix.py) traces every reference from the second stage to the first. It verifies that moving those gates forward respects the dependencies and leaves precisely these inputs to the remaining triangle, edge and center computations.

Let $L_{a,s}$ and $B_{a,s}$ be the counts for $F$ and $S$. The front costs $14d^2+41d+18$ in slot zero and $14d^2+37d+17$ in the other two. The back counts come from the remaining gates. For example at base 32, $K=1,177$, $m=13,463$, $L=(4,258,\ 4,193,\ 4,193)$ and $B=(27,120,\ 25,945,\ 25,945)$. A single shared step charges $\sum_s(L_{a,s}+B_{a,s})+m_a-a^2$. The dimension adjustment transposes the test map. In a linear circuit an addition has two inputs and a scale has one. Accumulating adjoints at fan-outs therefore changes the addition count by the output dimension minus the input dimension when every input is used. We may discard any unused intermediate gates.

### The exchange formula

Consider stages on different axes, of dimensions $x\to y$ and $x'\to y'$ and costs $c,c'$. The two bills are $cx'+yc'$ and $c'x+y'c$. For expanding stages the first order wins weakly precisely when
$$
 \frac{c}{y-x}\ \ge\ \frac{c'}{y'-x'}.
$$
The maps commute on the tensor product, so a swap changes only the bill. On all 84 maps, the ratio for a front is above ten and that for a back lies strictly between two and three. Thus every front precedes every back in the sorted order. Each base's dependency is respected. Sorting by adjacent exchanges gives a minimum even with more than two such axes at these fixed cuts.

For the two bases $a,b$ choose the cheaper order within each part in each forward slot, then transpose the whole test computation once. With slot subscripts suppressed inside the sum, the resulting charge is
$$
\begin{aligned}
 A={}&m_am_b-(ab)^2\\
 &+\sum_s\Big[
 \min(L_a b^2+K_aL_b,\ L_b a^2+K_bL_a)\\
 &\hspace{4em}+\min(B_aK_b+m_aB_b,\ B_bK_a+m_bB_a)\Big].
\end{aligned}
$$
The [exhaustive check](double_lift.py) also compares against all six legal interleavings in every slot of every unordered pair of the 28 bases, including equal pairs.

Apply $j$ [transported binary levels](transported.md#give-both-sides-the-order-two-changes), $0\le j\le8$. Put $Q=7^j$, $h=4^j$ and $D=2^jab$. The external changes commute to the beginning on the three forward maps and cost $3jD^2/4$. The two-base bill is replicated $h$ times. Each of the $m_am_b$ groups needs the internal binary maps, whose forward ratio is one. Across the three slots, including the test transpose, these cost $12\sum_{i<j}7^i4^{j-i-1}=4(Q-h)$ per group. Thus
$$
 A_j=hA+4m_am_b(Q-h)+3jD^2/4.
$$
The control can distribute those binary levels between the same two bases, at most four on each. For all 406 pairs and nine totals, the exchanged linear charge is strictly smaller than the consecutive shared charge with the same bases. The check covers $(28\cdot 5)^2=19,600$ distinct ordered placements. The control is free to select different bases, stop early or optimize children separately. Beating that minimum needs the comparison below.

### What is paid below the two bases

Let $C$ be a child circuit's real operation count and $R$ its real variable product count. Within a component containing $i$ path axes and at a fixed binary address, use one choice of child circuit. There are $4^i$ terms and $3^i$ signed groups in each slot. The two encoders and the decoder are thus needed $3^i$ times each. For the decoder, sum the raw products with signs in each test group before applying its linear map. This costs $(4^i-3^i)R$ merges. There are also $(4^i-3^i)R$ products beyond the $3^i$ copies of $C$. Hence the optimized cost here is
$$
 T_i(k)=\min_{\text{control children at }k}
 \left(3^i C+2(4^i-3^i)R\right).
$$
Different components may choose different minima. The pair sharing a wire can differ across slots, since each slot is indexed independently and the signed product incidence is retained. The counts follow by expanding
$$
 Q(u_a+e_a x)(u_b+e_b x)=\sum_{i=0}^2 h_i x^i.
$$
Indeed $\sum_i 4^i h_i=Qr_ar_b$ and $\sum_i 3^i h_i=Qm_am_b$. With width $w=1$ real or $2$ complex and $k=\lceil n/D\rceil$, the total in the chosen internal coordinates is
$$
 \boxed{w A_j k^2+\sum_{i=0}^2 h_i T_i(k)}.
$$
Complex products may also use the encoded coordinates with the same external conversion charge on both sides.

**Example.** At $n=25,600$, take $a=32$, $b=40$, $j=2$ and $k=5$. We get $A_j=85,201,734,532$ and $(h_0,h_1,h_2)=(12,092,347,008,\ 1,396,686,984,\ 39,946,221)$. The classical leaf has $C=225$ and $R=125$. The weighted leaf bill is 4,163,510,521,275 and the linear maps cost 2,130,043,363,300. Their sum reproduces the fourth row above.

The [dense product check](double_product.py) uses two order-ten bases and no binary levels. At order 100 it checks all 10,000 entries of one dense product modulo 65,521 against ordinary multiplication. It counts 1,219,720 and 1,094,154 input operations, 481,636 products, 75,867 merges and 1,489,923 output operations. The total 4,361,300 agrees with the formula. This test checks the construction. No optimality at order 100 is required.

## Checking all integer orders through 65,536

The [finite verifier](lift_comparison.py) recomputes the three internal price tables, checks each chosen pair and the weighted child costs, and computes the four menus above. It compares fractions by integer products. The TSV reports selected orders, including every multiple of 128 and both sides of each transition. The check itself includes all integers.

Write $f(s),z(s)$ for the monotone unpeeled control and combined prices. The [border rule](aligned-maps.md#coverage-and-the-last-ties) permits $\lceil7n/8\rceil\le s\le n$. If $f(s)-z(s)\ge\delta f(n)$ throughout that interval, keep the control's border and replace its core. This saves at least a fraction $\delta$ of the optimized control bill since the control can always choose $s=n$. A sliding minimum checks this sufficient condition. When needed, [interval subdivision](batch_only.py) uses either that same argument on a smaller interval or an unpeeled candidate at $n$ compared to a lower bound for the control with its border. For thickness $h=n-s$ a tile of side $b$ contributes at least $f(b)\max(1,h/b)/b^2$ per unit of long-side area. The three boxes have combined long-side area $n^2+ns+s^2$. Minimizing this lower bound over tile sides and rounding down is safe.

The remaining 97 real and 270 complex cases use [exact minimization](grid_isolation.py). The [direct border search](weighted_cover.py) also checks the failures at the endpoints and the sampled multiples of 4,096. At real order 3,686 the tie costs 31,576,008,941, and at complex order 3,655 it costs 91,549,559,852. Across the 512 multiples of 128 the combined price wins 493 times for real and 494 for complex, with last ties 3,328 and 2,944 respectively.

## Beyond the finite table

The [second verifier](grid_tail.py) proves a lower bound for the full specified control and compares explicit grid schedules against it. No exchange is needed in this part. Keep the corner change and arbitrary path depth in the control.

### A lower bound that survives path sharing

Put
$$
 W=\log_{32}(14180),\quad H=74/27,\quad c_1=2.75,\quad c_2=3.84,
 \qquad B_w(n)=w\big((1+w)n^W+c_wn^H\big).
$$
For every depth $i$ and either choice of complex coordinates, the unpeeled control satisfies
$$
 \frac{T_i(n)}{4^i}\ \ge\
 w\left((1+w)n^W+\left(\frac34\right)^i(c_wn^H-8n^2)\right). \tag{1}
$$
Here is an induction on $n$, simultaneously for all depths and first for real inputs at a given order.

* Every control plan obeys $2R\ge w(1+w)n^W$. A square step has $r\ge d^W$ for side $d$ and product count $r$. Sharing keeps all products. The rectangular split has $15(3^{-W}+4\cdot6^{-W})>1$, and three real multiplications give exactly the required complex leading coefficient. Direct multiplication satisfies the inequality since $W<3$. These facts prove the product bound by induction.
* Through $P=12,288$ the verifier checks (1) for $T_0$ directly. For any plan, its normalized weighted price is $(3/4)^i C+(1-(3/4)^i)2R$. Combining the two lower bounds proves (1) for all $i$ on this finite prefix.
* At a square step let $a$ count linear operations before the sharing rebate $b$, let $E$ be the number of paths after binary expansion, and put $v=\lceil n/d\rceil$. Independent children correspond to $E=b=0$. The weighted children are $(r-4E)T_i(v)+E T_{i+1}(v)$, and the maps cost $3^i w(a-b)v^2$. After division by $4^i$, the leading coefficient uses $r$ and the second part uses $\ell=r-E$. The right side of (1) is increasing from $P$ onward, so compare at $dv$. Since $r\ge d^W$, it suffices that
$$
 c_w(\ell-d^H)v^{H-2}\ \ge\ 8(\ell-d^2)-a+b.
$$
The verifier checks $\ell>d^H$ and this inequality with the smaller $c_1$ and $v=\lfloor P/d\rfloor+1$ for all 179 steps, with and without sharing.
* For a rectangular split take $x=\lceil n/3\rceil$ and $h=\lceil n/6\rceil$. The children contribute $15$ copies of the price at $x$ and $60$ at $h$. For $p=W,H$ the positive powers gain a factor at least $15(3^{-p}+4\cdot6^{-p})>1.1$. Since $x\le0.36n$ and $h\le0.18n$, the quadratic deficit is at most $32n^2$ after factoring out $w(3/4)^i$. The surplus $0.1 c_1 n^H$ covers the excess $24n^2$ for $n>P$. We can drop the positive rectangular map cost.
* A complex conversion pays for three real products and at least $4n^2$ operations of linear maps. After extracting $(3/4)^i$, the surplus $(3c_1-2c_2)n^H=0.57n^H$ covers the residual $4n^2$. For classical stopping, $C=w(2wn-1)n^2$ and $n^{3-W}>6$ suffice, using the same convex combination as on the finite prefix.

The numerical comparisons use $913/331<W<331/120$ by integer exponentiation. For rational $p$ the verifier bounds $10^4 n^{p-2}$ by consecutive integers and checks the defining inequalities after raising to the denominator power. Floating point only suggests starting values.

For $N=131,072$ and $n\ge N$, even the optimal control with border costs at least $B_w(n)-8wn^2$. To see this, its lower bound per unit volume
$$
 g_w(n)=\frac{B_w(n)-8wn^2}{n^3}
$$
decreases for $n\ge16$. Indeed $(1+w)(3-W)n^{W-2}+c_w(3-H)n^{H-2}>8$ there, as the verifier checks at 16. Also $g_w(N)<w$, and for smaller sides below 16 the finite core costs at least $w$ per unit volume. Each tile and the core, of sides at most $n$, therefore pay at least $g_w(n)$ per unit volume. Their padded volumes sum to at least $n^3$, and all assembly charges are nonnegative.

### Explicit upper bounds and the final scaling step

Use a base $(d,r,a)$ without transported levels and a [grid](live-fibres.md) for $p\in\{12,14,24\}$ simultaneous products at digit size $6\le t\le26$. It has side $q=t^3$, point count $R_g$ and map charge $A_g$ from [the grid count](live_fibres.py). For point side $1\le k\le256$, set $s=dqk$. Use the ordinary control price $F(k)$ in the selected internal coordinates. A feasible cost for side $s$ is
$$
 C_s=\lceil r/p\rceil\big(R_g F(k)+w A_g k^2\big)
       +wa(qk)^2+9\epsilon s^2 ,
$$
where $\epsilon=1$ for encoded complex coordinates and zero otherwise. The last group can be filled with zeros. All smaller sides can pad to $s$.

For $65,536\le n\le N$ the verifier uses the direct control tables and the same border subdivision as above. It verifies at least 1% real, increasing to 2% from 73,728, and at least 3% complex. In particular the power of two $N$ clears 2% for both fields.

Above that bridge set $D=32\cdot18^3=186,624$. The [interval table](grid-tail.tsv) covers every **real-valued** side in $[N,DN]$ using 563 real and 510 complex closed intervals. This matters when scaling an integer order down by a nondivisor. For an interval $[l,u]$ choose $j=0,1,2,3$ additional ordinary order-32 layers and a padded side $S=32^j s\ge u$. Since $104,810\le10(14,180-32^2)$, each such layer multiplies the adjusted charge $C_s+10ws^2$ by at most 14,180. The recorded check for saving $\delta$ is
$$
 C_S+10wS^2\ \le\ 14,180^j(C_s+10ws^2)\ \le\ (1-\delta)B_w(l).
$$
For $l\le n\le u$, monotonicity of $B_w$ and $10wS^2\ge8(1-\delta)wn^2$ imply $C_S\le(1-\delta)(B_w(n)-8wn^2)$. The certified savings are

| Scaled side | Real | Complex |
|---|---:|---:|
| $[N,2N]$ | 1% | 2% |
| $[2N,4N]$ | 3% | 5% |
| $[4N,DN]$ | 5% | 5% |

For $n>DN=24,461,180,928$, reduce the side by powers of $D$ until it lies in $[N,DN]$. Lift the padded circuit back once per division. A layer consists of one order-32 base followed by $\lceil 14,180/24\rceil=591$ groups of 24 simultaneous products at $t=18$. Its child count $\rho$ and linear price $a_*$ satisfy
$$
 \rho=253,358,437,684,728\le0.91 D^H,\qquad
 a_*=2,494,564,342,179,840\le10(\rho-D^2).
$$
In the complex case the layer uses Cartesian children, whose internal conversions have already been paid. The layer multiplies the adjusted cost by at most $\rho$ while $B_w(Dn)\ge D^H B_w(n)$. Even one repetition gives a ratio at most $0.91\cdot0.99<0.95$, and further repetitions preserve the bound. Only this last extension uses arbitrarily many grid stages.

## Reproduction

From this directory set `LITA_SOURCE` to a local copy of the [pinned generator](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py). The first command checks its digest. The remaining checks use the files in this repository alone. Run the checks in sequence.

```sh
python3 -B -S corner_gauge.py --source "$LITA_SOURCE"
python3 -B -S lift_prefix.py
python3 -B -S double_lift.py
python3 -B -S double_product.py
python3 -B -S lift_comparison.py
python3 -B -S grid_tail.py
```

The last two commands recompute the saved TSV files and require byte equality. The finite price check has no dependency on the proof for larger orders, and the latter uses no two-lift price.
