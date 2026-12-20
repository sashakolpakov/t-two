# How the product price changes the starting order

Write $p>0$ for the price of an addition, subtraction or fixed nonunit scale and $q\ge p$ for the finite price of a real variable product. Let $t=q/p$. For one dense matrix multiplication the normalized bill is $C+(t-1)R$, where $C$ counts all real operations including the $R$ products. Complex inputs and outputs are Cartesian. Signs and copies are free.

**If a product costs twice an addition, the construction saves arithmetic at every real order from 30 and every complex order from 8.** In particular the real 44 and 45 ties at equal prices no longer occur. Both sides can change their plan at every price. The comparison uses the same [179-step control with a tiled border](double-lift.md#what-is-compared) as the [finite-price theorem](finite-prices.md).

The following sufficient conditions are strict except in the first row. Every row covers all larger integer orders too. None asserts optimality of the threshold.

| Condition on $t$ | Every real order from | Condition on $t$ | Every complex order from |
|---|---:|---|---:|
| $t\ge1$ | 46 | $t\ge1$ | 12 |
| $t>1313/1225$ | 38 | $t>33/25$ | 10 |
| $t>181/112$ | 30 | $t>31/16$ | 8 |
| $t>1123/441$ | 22 | $t>3$ | 6 |
| $t>929/196$ | 14 | $t>21/4$ | 4 |
| $t>979/98$ | 7 | $t>11$ | 2 |
| $t>145/14$ | 5 | | |
| $t>85$ | 3 | | |

The large price of 85 in the last row comes from order 4. One alternative has 48 products and 241 linear operations against 49 products and 156 linear operations. The comparison in this row alone says little about nearly equal operation prices.

## A coupled split at orders 44 and 45

Start with two binary factors on blocks of side $u=2k+1$. In the three remaining matrix indices choose $k$ pairs and one singleton each. On boxes with three pairs use [the coupled binary tensor](mixed-binary.md). A box with a singleton and two pairs needs four products. For some parent terms all four raw matrix entries are already available. The [exact wire calculation](offcenter.md) finds 14, 14 and 16 such parent terms in the three slots. For each other parent term in a slot use the inverse basis change on the opposite vector, sharing its $k$ additions across all pairs on the other axis. Boxes with at least two singletons are classical.

At $n=4u$ the product and operation counts are
$$
\begin{aligned}
 R' &=49(u^3-k^3),\\
 C' &=2R'-n^2+3\cdot41(u^2-4k^2)+(326+326+327)k^2\\
    &\qquad +(3\cdot49-14-14-16)k .
\end{aligned}
$$
The term $R'-n^2$ in the decoder reverses the forward test. Subtracting the two-level cost $49D(u)+156u^2$ for $D(u)=(2u-1)u^2$ gives
$$
 C'-C=487k^2+103k-98k^3,\qquad R'-R=-49k^3 .
$$
This accounts for three different limits in the real table. At $k=3,4,5$ the sides are $28,36,44$. Extending each circuit by one classical row and column adds exactly the same bill to both plans. At 44 the difference in normalized price is $440-6125(t-1)$. It vanishes at $1313/1225$ and is negative at every greater price. At twice the linear price the saving against this particular plan is 5,685 linear-price units.

## Why the control can reoptimize

The [core induction](finite-prices.md#finite-check-and-induction-on-order) discards a control pair only with a replacement saving at least $n^2/32$ operations at no greater product count. This already works at every $t\ge1$. It also handles any border with such a replacement at its core or its repeated tile. For each real side from 3 to 45 and complex side from 2 to 11, enumerate the remaining public core bills together with **every** combination of unresolved cores and tiles in the [border formula](finite-prices.md#the-border-and-the-constant). Above these ranges the earlier theorem applies.

For competitors use the padded binary and incomplete-block bills of that induction, the coupled split just derived at $28,36,44$ and one revised square step on classical real children. For the last choice of side $d\le n$, count $r$ and linear price $a$, take $v=\lceil n/d\rceil$. The pair is
$$
 (a v^2+rD(v),\,rv^3).
$$
This step uses the first 179 rows of the [revised menu](practical_orders.py), with the original pinned terms. For complex data one may convert this real pair $(c,z)$ to $(3c+5n^2,3z)$. For real data we also extend any smaller real competitor at side $s$ by the ordinary remainder $(D(n)-D(s),n^3-s^3)$. All cross terms outside the leading cube use classical products and include the merges into the original entries.

For each remaining control pair $(C,R)$, a competitor with equal $R$ and smaller $C$ settles the entire price range. Otherwise take the minimum over competitors with $R'<R$ of
$$
 1+\frac{C'-C}{R-R'}.
$$
For every price strictly above this minimum the selected competitor is cheaper. Maximize these minima over all remaining control pairs and all orders from each proposed start to the end of the finite range. This proves the table without assuming continuity of the optimizing plan or testing a price grid.

Run the standard-library checker in this directory.

~~~sh
python3 -B -S small_premiums.py
~~~

It checks the earlier induction, counts the exposed parent directions directly, compares exact rational crossings and verifies each bound and the last order attaining it. These are claims about priced arithmetic. A product-to-addition price on real hardware would require a separate model.

## Small orders outside these guarantees

Order one over the reals already costs one multiplication. A strict arithmetic saving there is impossible. The [Cartesian scalar obstruction](tiny-complex.md) explains the equal-price ties through complex order 11 within two restricted families. The [face calculation](offcenter.md) gives a sharp obstruction at 44 under its retained tapes and independent faces. Neither result rules out improvements by other matrix circuits.
