# A uniform saving over all product prices and large orders

**For every square order $n\ge131{,}072$, real or complex, torsor grids save at least 1% against the path-optimized no-grid control for every $0\le p\le q$, $q>0$.** Here $q$ prices a real product of input-dependent values and $p$ prices each addition, subtraction and fixed nonunit scale. Both sides may adapt to the order and the price. This includes counting only variable products and counting all arithmetic equally.

The control is precisely the [price-curve recursion](price-curves.md), with the 179 square steps, shortened maps and common corner change, [shared four-term paths](path-sharing.md), classical and rectangular rules, complex coordinate choices and an optimized tiled border. The verifier uses the default menu of [path_prices.py](path_prices.py) with both `closing=True` and `gauge=True`. The grid witnesses need no two-lift exchange. All costs are for one exact dense product with signs and copies free, Cartesian complex input and output, and padding charged. No speedup in elapsed time or claim about globally optimal circuits follows.

## A lower bound that survives sharing

Normalize $t=p/q$ and put $x=t/(1+t)$. If a circuit has $A$ linear operations and $R$ real variable products, write $F(n,x)$ for the minimum of $xA+(1-x)R$ in a specified internal mode at side $n$. In the [path recurrence](path_prices.py) the price at depth $k$ is
$$
 4^k(p+q)F\big(n,(3/4)^kx\big).
$$
Indeed four repeated copies retain $4R$ products and require $3A+R$ linear work before the parent rebate. This gives the change $x\mapsto 3x/4$ and explains why an intermediate price matters even at equal root charges.

Let $w=1$ for real matrices or $2$ for either complex mode. Take
$$
 W=\log_{32}14180,\qquad H=74/27,\qquad \nu_w=(1+w)/2.
$$
Use a continuous piecewise affine function $g_w$ of **$x$** through the points $g_w(x)=c_w x$ below and $g_w(0)=0$.

| $t$ | $1$ | $2/3$ | $1/2$ | $1/3$ | $1/4$ | $1/8$ | $1/16$ | $1/32$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $c_1$ | 2.75 | 3.11 | 3.42 | 3.94 | 4.38 | 5.51 | 6.22 | 6.99 |
| $c_2$ | 3.84 | 4.33 | 4.76 | 5.48 | 6.05 | 7.57 | 8.34 | 8.49 |

Each profile increases and is concave. In particular $g_w(3x/4)\ge3g_w(x)/4$. Throughout, $g_w(x)\ge2.75x$ and $3g_1(x)-2g_2(x)\ge0.04x$. We claim
$$
 F(n,x)\ \ge\ w\big[\nu_w n^W + g_w(x)n^H - 8x n^2\big]. \tag{1}
$$

At $x=0$ every recipe has at least $w\nu_w n^W$ variable products. A square of side $d$ has count $r\ge d^W$ even with path sharing, the rectangular branch has factor $15(3^{-W}+4\cdot6^{-W})>1.1$, and three real calls preserve the complex coefficient. The direct counts $w^2 n^3$ suffice. For $1\le n\le12{,}288$ the [checker](weighted_tail.py) verifies (1) at the eight other prices in all three modes with the full path optimization. Since a minimum of affine costs is concave, chords prove (1) throughout this prefix.

For larger sides use induction at **all** $x$ simultaneously, proving the real mode first. The [integer tests](grid_tail.py) for the equal-price induction apply as follows.

* For a square write $v=\lceil n/d\rceil$. Put $E=0$ without sharing and otherwise take the number of four-term paths times their transported binary multiplicity. The normalized children cost $(r-4E)F(v,x)+4EF(v,3x/4)$. Their leading coefficient is $r$, their profile coefficient at least $\ell=r-E$, and their negative quadratic coefficient exactly $\ell$. Let $a'$ be the linear charge after the parent rebate. The check for every step and both options is
  $$
    \ell>d^H,\qquad 2.75(\ell-d^H)v^{H-2}\ge8(\ell-d^2)-a'.
  $$
  It suffices to check the first possible $v=\lfloor12288/d\rfloor+1$. Multiplying by $xwv^2$ and using the profile floor proves (1) at $dv$ as a lower bound on the branch cost, hence also at $n$. The right side of (1) increases here since $n^{H-2}\ge100$.
* For the rectangular branch both positive terms gain a factor above $1.1$. The rounded sides $\lceil n/3\rceil,\lceil n/6\rceil$ are at most $0.36n,0.18n$. Thus the negative term costs at most $32wx n^2$ in magnitude, and the profile surplus alone covers the extra $24wx n^2$.
* Three real calls agree on the leading power and add at least $4xn^2$ for the coordinate rule. Their profile surplus of $0.04x n^H$ covers the remaining $4xn^2$. Direct stopping costs $w(wn^3-xn^2)$, enough since $n^{3-W}>6$ and $\nu_w+g_w(x)<3.5$.

### Retaining the tiled border

Divide (1) by $wn^3$. The resulting density decreases from side 16 onward. Indeed
$$
 \nu_w(3-W)n^{W-2}+g_w(x)(3-H)n^{H-2}
 > 0.24\cdot 8+2.75x\cdot0.255\cdot6 > 8x
$$
for $0\le x\le1/2$. At any target $n\ge N=131072$ this density is below $1/2$ since $n^{3-W}>10$. For $u<16$ the same prefix checks give $F(u,x)\ge wu^3/2$ by chords, using $u^{W-3}\ge1/2$ at $x=0$. Thus every allowed tile and the core have at least the target lower density. Together they cover at least $n^3$ scalar positions, with nonnegative assembly and exterior conversion charges.

Returning to the $R+tA$ normalization, the control including its border therefore costs at least
$$
 B(n,t)-8wt n^2,\qquad
 B(n,t)=w\left[\nu_w(1+t)n^W+(1+t)g_w\left(\frac{t}{1+t}\right)n^H\right].
$$
Here $B$ is increasing in side and piecewise affine in **$t$**, because $(1+t)(a+bx)=a+(a+b)t$.

## Fixed recipes over side and price intervals

For a circuit with padded side $S$, use the adjusted charge $R+t(A+10wS^2)$. A square layer $(d,r,a)$ with $a\le10(r-d^2)$ multiplies this by at most $r$. In particular the ordinary 32-layer has $r=14180$ and $a=104810$.

Each [witness row](weighted-tail.tsv) specifies a width, a closed interval $[l,h]$ of requested sides, and one tuple $(j,d,z,m,b,k)$ at each price knot. Reconstruct a tuple as follows.

1. Use the plain base of side $d$ with counts $(r,a)$ in the common menu. Group its products into $G=\lceil r/m\rceil$ batches of $m$ slots, filling any spare slots with zeros. The [pruned torsor grid](live-fibres.md) with digit size $\sqrt[3]z$ has counts $(r_g,a_g)$ for those slots. The combined identity has
   $$
   d_0=dz,\qquad r_0=G r_g,\qquad a_0=G a_g+a z^2.
   $$
2. [Transport](transported.md#give-both-sides-the-order-two-changes) $b$ binary levels across that whole identity. The two tensor factors commute as in the [mixed price witnesses](price-curves.md#four-families-of-witnesses). The new counts are
   $$
     d'=2^b d_0,\quad r'=7^b r_0,\quad
     a'=4^b a_0 + 4r_0(7^b-4^b)+3b4^b d_0^2/4.
   $$
3. Use $k=\lceil h/(32^j d')\rceil\le256$. Expand the selected knot's real or encoded control plan at $k$ into counts $A_k,R_k$. Set $s=d'k$ and $S=32^j s$. The inner complex circuit pays $9s^2$ to start and finish in Cartesian coordinates. Use $j$ ordinary 32-layers outside. An upper bound for the adjusted charge is $\widehat R+t\widehat A$, with
   $$
    \widehat R=14180^j r'R_k,\qquad
    \widehat A=14180^j\left[r'A_k+wa' k^2+(10w+9\mathbf1_{w=2})s^2\right].
   $$

The checker selects a tuple at each knot using a restricted search. Between consecutive knots take the cheaper of their two concrete affine recipes. Check both ends and the crossing, if present, against $0.99B(l,t)$. This proves the inequality on both affine pieces and on the whole side interval since $S\ge h$ and $B$ increases with side. No interpolation of plans is needed.

The 395 real and 355 complex order intervals meet end to end over $[N,DN]$, where $D=32\cdot18^3=186624$. This includes real side parameters, which avoids rounding losses in the next step. The [power bounds](grid_tail.py) use $913/331<W<331/120$ and directed integer rounding of $10^4 n^{\alpha-2}$ for the relevant exponent $\alpha$. All inequalities, including the crossings, are checked by integer or rational comparisons.

## Extension to arbitrary larger orders

Use the side-$D$ identity from step 1 with $d=32$, $m=24$, $z=18^3$. Its counts satisfy
$$
 \rho=253358437684728\le0.91D^H,\quad
 a_D=2494564342179840\le10(\rho-D^2).
$$
For a requested side above $DN$, divide by $D$ until the resulting real parameter lies in the verified band. Choose a witness there, then add one $D$-layer for each division. At each extension the adjusted charge grows by at most $\rho$, while $B$ grows by at least $D^H$. This permits multiple grid stages. At the final padded side $S\ge n$ the actual cost is at most
$$
 0.99B(n,t)-10wt S^2\le0.99\big[B(n,t)-8wt n^2\big].
$$
The right side is at most 99% of the reoptimized control, including when $t=0$.

## Reproduction

Run `python3 -B -S weighted_tail.py` from this directory to verify the induction, regenerate the schedules and compare their bytes with [weighted-tail.tsv](weighted-tail.tsv). Add `--intervals` to print the table. The computation uses scalar counts and never allocates a matrix of the target orders.

For a shorter check, run `python3 -B -S weighted_replay.py`. This [second calculation](weighted_replay.py) reads the stored choices, expands each outer order-32 layer at its actual cost, and adds the quadratic allowance just once at the final size. It checks continuity of coverage and 15,789 price endpoints and interior crossings across 750 order intervals. It shares the leaf recursion and directed power bounds with the full verifier and assumes the control lower bound proved above.
