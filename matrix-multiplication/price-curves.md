# How much does the price of multiplication matter?

**At each of the six orders $2,048$, $4,096$, $8,192$, $16,384$, $32,768$ and $65,536$, a torsor grid saves at least 2.84% on real matrices and 0.79% on complex matrices, for every relative price of a real variable product from one through infinity.** A circuit may depend on the price. The same optimized control gets to change its circuit too.

Give every addition, subtraction and fixed nonunit scale price $p$ and every real product of two input-dependent quantities price $q$. Take $0\le p\le q$ and $q>0$. These limits include equal arithmetic prices and counting only variable products. The normalization $t=p/q\in[0,1]$ gives a linear operation price of $t$ and a product price of one. Signs and copies are free. The complex interface is Cartesian, and conversion is charged. This is a statement about exact circuits. It does not model memory, numerical error, GPU throughput or the timing of a fused multiply-add.

| Order | Real guarantee for all prices | Complex guarantee for all prices | Product-only guarantee in both fields |
|---:|---:|---:|---:|
| 2,048 | 2.98% | 0.79% | 7.75% |
| 4,096 | 3.26% | 0.79% | 5.94% |
| 8,192 | 2.98% | 2.28% | 11.48% |
| 16,384 | 2.84% | 3.24% | 26.49% |
| 32,768 | 3.78% | 4.20% | 20.37% |
| 65,536 | 5.01% | 12.37% | 19.62% |

Entries round down. The control is the [179-step recursion with shared paths](double-lift.md#what-is-compared), including all 28 LITA bases, the common corner change, binary basis transport, shortened maps, rectangular splits, classical stopping, both complex coordinate systems and the optional tiled border. It has no grid or two-lift exchange. The witnesses here use grids alone with classical leaves of order at most eight. They need neither the exchange nor a tiled border. This small set need not attain the best equal-price result in the [larger comparison](double-lift.tsv).

### Why reoptimization matters

At real order 4,096, equal prices select a control plan with 17,431,644,160 variable products and 41,943,103,808 total operations. A single cyclic grid with leaf side eight gives 16,368,568,832 variable products and 39,972,019,008 total operations. When linear operations become free, the control can reach **9,651,475,200** products. Keeping the first grid would lose. Two 24-row grids with one transported binary level give **9,078,049,232** products. The 5.94% guarantee compares with that freshly minimized control.

| Real order | Minimum products in control | Products in grid witness |
|---:|---:|---:|
| 2,048 | 1,405,833,732 | 1,296,864,176 |
| 4,096 | 9,651,475,200 | 9,078,049,232 |
| 8,192 | 67,480,019,136 | 59,731,268,496 |
| 16,384 | 441,229,145,400 | 324,311,845,968 |
| 32,768 | 2,851,206,632,000 | 2,270,182,921,776 |
| 65,536 | 19,770,520,684,032 | 15,891,280,452,432 |

The complex columns of the product-only test would have exactly three times these real counts. The optimized control can use three real products and free coordinate changes. Conversely each of its complex rules costs at least three times its corresponding real product count by induction, including the direct rule, sharing and the border. The complex grid witnesses use exactly three real products at each scalar leaf. The [earlier product-only search](weighted-sections.md) offers additional specialized circuits. The counts above serve the price comparison and make no claim of a record or minimum tensor rank.

## Four families of witnesses

Describe a square identity by $(d,r,a)$, its side, number of child products and linear charge. A [transport of $j$ binary levels](transported.md#give-both-sides-the-order-two-changes) on a whole identity gives
$$
 (2^j d,\ 7^jr,\ 4^ja+4r(7^j-4^j)+3j4^jd^2/4).
$$
The external basis changes act on different tensor factors from the whole identity, so the formula still applies when that identity contains several different grids.

* **Cycle.** Use a [single revised cyclic grid](aligned-maps.md#shared-addresses-and-unused-fibres) with digit size 16 or 32 and up to four binary levels.
* **Weighted.** Split by the [order-four identity](aligned-maps.md#the-order-four-maps) of rank 48, costing 276 linear operations. Send the 48 products to two [weighted grids](weighted-sections.md#one-change-of-section) of 24 rows each with digit size 8, 13, 14 or 16. Apply up to four binary levels to the resulting identity.
* **Aligned.** Use the [aligned split](aligned-maps.md#moving-the-common-basis-changes-before-the-split) with 14 rows at digit size eight, zero marked digits and one to four binary levels.
* **Mixed.** Of the 16 disjoint [left-factor relations](triple_sharing.py) in the order-four identity, put 14 triples into three aligned 14-row grids of side $8^3=512$. Send each of the six remaining products to a single cycle of side $2\cdot16^2=512$. All 48 products now have the same side. Transport zero to four binary levels across the whole composition, including both types of grid.

For the mixed construction the three aligned grids together have $(r,a)=(1,135,559,880,\ 7,486,868,228)$, including the reuse of the third left transform. Each cycle has $(r,a)=(31,969,861,\ 145,014,882)$. The resulting side is 2,048 and
$$
 \begin{aligned}
 r&=1,135,559,880+6\cdot31,969,861=1,327,379,046,\\
 a&=276\cdot512^2+7,486,868,228+6\cdot145,014,882=8,429,309,264.
 \end{aligned}
$$
For example, when a product costs 16 additions this circuit costs $a+16r=29,667,374,000$ at real order 2,048. The two nearest control samples in normalized price are $t=0$ and $1/8$. Interpolating them at $1/16$ and scaling back by 16 gives a control lower bound of $8\cdot1,405,833,732+19,647,162,545=30,893,832,401$.

For any of the 39 identities set $k=\lceil n/d\rceil$ and discard offers with $k>8$. With $A$ counting linear operations and $R$ real variable products, the charges are
$$
\begin{array}{c|cc}
 &A&R\\\hline
 \mathbb R & ak^2+r(k^3-k^2) & rk^3\\
 \mathbb C & 2ak^2+r(3k^3+k^2)+9n^2 &3rk^3.
\end{array}
$$
The complex circuit converts the two original inputs before padding and converts the result after cropping. The outer maps are real and act on each coordinate. At each leaf use [the three-point coordinates](eisenstein.md#a-three-point-tensor-with-four-additions), paying for three classical real products of side $k$ and four extra matrix additions. This explains $3(k^3-k^2)+4k^2$ in the complex linear count.

## Proof for the entire price interval

Let $C=A+R$. At depth $i$ in the [shared-path recursion](path-sharing.md#the-cost-of-one-path), the charge for a plan is
$$
 p3^i A+\big(q4^i+p(4^i-3^i)\big)R
 =p3^i C+\big((p+q)4^i-2p3^i\big)R.
$$
Each path retains four groups of products, uses three copies of the linear work and adds one merge per product. This gives the formula by induction. At $i=0$ it gives $pA+qR$. All parent linear charges and rebates use the coefficient $p3^i$, including the rectangular and coordinate changes. At the external interface and the border the coefficient is $p$.

The [integer optimizer](path_prices.py) minimizes this charge at each sampled price. The same [exact tiled border search](grid_isolation.py) applies with linear width $wp$ for $w=1,2$. The [96 samples](price-controls.tsv) include the selected core and tile. For example at complex order 65,536 and $(p,q)=(1,4)$ the best control uses a core of 65,520 and tile side 16. Freezing the unpeeled choice throughout would give the control a disadvantage.

Normalize each sample by dividing its bill by $q$. The exact control minimum as a function of $t=p/q$ is
$$
 H(t)=\min_{\pi}\{R_\pi+tA_\pi\}.
$$
This is concave since each plan is affine. For consecutive samples $x<y$ and $x\le t\le y$ it follows that
$$
 H(t)\ \ge\ L(t)=\frac{(y-t)H(x)+(t-x)H(y)}{y-x}.
$$
Even a control plan optimal only between the two samples obeys the bound.

Split the sampled interval again at every switch of the least costly witness among the 39 identities. For each resulting $[u,v]$, retain **one fixed circuit** with counts $A,R$. The verifier checks at both $s=u,v$ that
$$
 R+sA\le(1-\delta)L(s).
$$
Both sides are affine on this interval, so the same inequality holds throughout. No interpolation of different candidate circuits is used. The [132 rational intervals](price-intervals.tsv) record the endpoints, control lower bounds, chosen circuit, leaf side, operation counts and guaranteed fraction saved. For each field and order they meet without gaps from zero to one. The crossing points, chords and margins use exact fractions.

The smallest certified complex margins occur between endpoint prices, near $q/p=5.8944$ at 2,048 and $q/p=2.4472$ at 4,096. Looking just at pure product counts and equal-price arithmetic would miss these cases. The [uniform price theorem](weighted-tail.md) covers every integer order from 131,072, giving at least 1% for both fields. Together the two results cover every power of two from 2,048. At equal prices the [two-lift proof](double-lift.md) gives stronger margins and the [free-origin construction](zero-section.md) reaches smaller orders.

## Reproduction

From this directory the full command recomputes all control samples and interval witnesses. The quick command takes the saved control prices as input and checks the second part only.

```sh
python3 -B -S price_curves.py
python3 -B -S price_curves.py --quick
```
