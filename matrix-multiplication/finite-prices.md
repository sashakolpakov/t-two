# A saving at every finite product price from real order 46 and complex order 12

**Theorem.** Let $C$ count all real arithmetic operations and $R$ the variable products among them. For every repeated-child plan of the [179-step control](double-lift.md#what-is-compared) there is an exact circuit with counts $C',R'$ satisfying

$$
 R'\le R,\qquad C-C'\ge \frac{49}{2048} n^2
$$

at every real order $n\ge46$ and every complex order $n\ge12$. Both complex arguments and the result use Cartesian coordinates. The theorem includes odd orders and boundaries between preferred block sizes. There is no upper cutoff.

A linear operation is an addition, subtraction or fixed nonunit scale. Signs and copies are free. Give each linear operation price $p$ and each product of two input-dependent quantities price $q$, with $0<p\le q<\infty$. A fused multiply-add incurs both charges. The bill is $pC+(q-p)R$. Applying the theorem to a control minimizer at that price proves a saving of **at least $49pn^2/2048$** against the reoptimized control. This comparison alone gives no strict reduction when counting products alone.

The control can choose classical stopping, a rectangular split, 179 square steps including the 28 LITA bases and their binary extensions, independent or shared four-term paths, real or complex coordinate rules and one tiled border. Its [recursion](path_prices.py) uses the shortened closing maps and common corner potential. A repeated-child plan uses the same child circuit for repeated calls of one kind. Shared paths and ordinary calls can use different plans. This convention suffices for price comparison even if one allows different choices in identical slots. At a fixed price, replacing every repeated call by a minimizer for that kind of call realizes the same minimum. The simultaneous two-count assertion above is for the repeated-child convention.

## Which steps can be improved immediately?

We first require a saving of $n^2/32$ in $C$ with $R$ nonincreasing, before allowing the tiled border. At a square step of side $d$, take $v=\lceil n/d\rceil$. A saving of $d^2/32$ linear operations in its maps saves at least $wd^2v^2/32\ge n^2/32$ at the parent, where $w=1$ for real and $2$ for complex data.

* At a pinned LITA base $b=2D$ the [four closing sums](closing-sums.md) save $9D-24$ operations. For $5\le D\le32$ this exceeds $b^2/32$. All child tensors, signed directions and path rebates are unchanged. In particular a shared optimization inside a child can simply be retained.
* At sides 3 through 8 the [shared maps](small-shared.md) and [order-four circuit](four-reuse.md) lower the control's linear charges from $92,276,1049,2290,3736,14352$ to $62,241,464,761,1539,3458$. The product counts remain $23,48,93,153,249,336$. For these and the LITA bases, appending $j$ transported binary axes multiplies the saving by $4^j$ and the side by $2^j$.
* For $j$ pure binary levels, $3\le j\le5$, [coupled changes of basis](mixed-binary.md) save $2\cdot4^{j-3}=(2^j)^2/32$. They choose the same index permutations across the three slots of each local tensor. A shared intermediate in each input produces two required forms. This is the step that changes the real order-128 result.
* The [rectangular basis change](hk-gauge.md) at $x=\lceil n/3\rceil$, $y=\lceil n/2\rceil$ changes $22xy+21x^2$ to $20xy+22x^2$ per coordinate. The saving $x(2y-x)\ge x^2\ge n^2/9$ leaves the 15 rectangular products and all inner merges intact.

The [checker](finite_prices.py) compares all 179 old and revised square rows, including path counts, multiplicities and rebates. Only two distinct square rules remain unchanged. Their triples of side, product count and linear charge are $(2,7,15)$ and $(4,49,156)$. Neither has shared paths.

Write $D(t)=(2t-1)t^2$ for direct real multiplication. For real $n\ge14$ let $k=\lfloor n/2\rfloor\ge7$. Use one binary level on the leading cube of side $2k$ and do every remaining contribution classically. The difference
$$
 D(2k)-7D(k)-15k^2=(2k-12)k^2\ge n^2/32
$$
comes with a saving of $k^3$ products. The classical remainder costs $D(n)-D(2k)$ including merges. At the same orders, replacing direct Cartesian arithmetic by three direct real calls plus $5n^2$ linear work saves $(2n-4)n^2$ operations and $n^3$ products. In [Eisenstein coordinates](eisenstein.md) the control uses three real calls or recurses.

## Finite check and induction on order

Keep a set of pairs $(C,R)$ in each coordinate mode. It contains all core bills for which we have yet to exhibit a replacement saving $n^2/32$ with at most $R$ products. The set can include redundant or suboptimal plans. A discarded child of an unchanged square rule can be replaced in every copy. This saves $rv^2/32\ge n^2/32$ for either remaining triple $(d,r,a)$. Three real calls likewise propagate the saving. The steps already improved at their own maps need no child test.

Thus the following list suffices in increasing order, computing real before complex at each side.

1. Include direct $(w(2wn-1)n^2,w^2n^3)$ through order 13 in the real and Cartesian modes.
2. In the two complex modes include $(3C+\ell n^2,3R)$ from every remaining real pair at side $n$, with $\ell=5$ Cartesian and $\ell=4$ encoded.
3. For $n>1$ and each unchanged square rule include $(rC+wav^2,rR)$ from the remaining pairs at $v=\lceil n/d\rceil$ in the same mode.
4. Merge identical pairs. Remove a pair only when a concrete circuit in the same coordinates meets both inequalities with margin $n^2/32$.

Here are the circuits used for the fourth step. Take $1\le j\le4$, $k=\lceil n/2^j\rceil$, $s=2^jk$, and set
$$
 E=\frac{3js^2}{4},\quad I=4(7^j-4^j)k^2+7^jD(k),\quad P=7^jk^3.
$$
A padded real circuit costs $(E+I,P)$ less $2\cdot4^{j-3}k^2$ linear operations for $j\ge3$. A complex circuit costs $(2E+\ell s^2+3I,3P)$. The latter uses the uniform binary maps. The [three-real change of coordinates](zero-section.md) lies between their external and internal maps, which act on matrix indices independently of the scalar coordinate.

In real and Cartesian coordinates also use [the incomplete-block circuits](binary-fringe.md). Take $(i,j)$ in $\{(0,1),(0,2),(1,1),(2,1)\}$ with $t=n/2^i$ integral and $s=2^jk\le t$ for positive integer $k$. Write $h=t-s$. Their exact bills use
$$
\begin{aligned}
 E_* &= 3(in^2+j(2^is)^2)/4,\\
 I_* &= 4(7^i-4^i)t^2 + 7^i\big[4(7^j-4^j)k^2+7^jD(k)\\
 &\qquad +D(t)-D(s)+3(3^j-2^j)kh\big],\\
 P_* &=7^i(7^jk^3+t^3-s^3).
\end{aligned}
$$
The real bill is $(E_*+I_*,P_*)$ and the Cartesian bill is $(2E_*+5n^2+3I_*,3P_*)$. Finally, at real side 47 we also extend the side-46 alternatives by a unit classical rim costing $(D(47)-D(46),47^3-46^3)$.

The integer check through side 208 gives the following results.

| Internal coordinates | Number of sides with remaining pairs | Last such side |
|---|---:|---:|
| Real | 23 | 44 |
| Cartesian | 11 | 11 |
| Eisenstein | 38 | 52 |

For $n>208$ both unchanged rules have $53\le v<n$. The three lists are therefore empty by induction, again taking real first. At a public complex interface we add $9n^2$ to the encoded arithmetic bill, combine the two lists and retest in Cartesian coordinates. The last public core sides with remaining pairs are **44 real and 11 complex**.

## The border and the constant

For core side $\lceil7n/8\rceil\le s<n$ and tile side $1\le b\le n$ put
$$
 x=\lceil n/b\rceil,\quad y=\lceil s/b\rceil,\quad z=\lceil(n-s)/b\rceil,\quad
 L=z(x^2+xy+y^2),\quad M=L-x^2-z(x+y).
$$
The three rectangular pieces have $L$ tile calls and $M$ tile merges in total. The bill is
$$
 (C_s+LC_b+w(n^2+Mb^2),\ R_s+LR_b).
$$
Replacing the core suffices whenever possible since $s^2/32\ge49n^2/2048$. Replacing the tile everywhere also suffices since $Lb^2\ge x^2b^2\ge n^2$. If neither is covered, then $s\le44$ real or $s\le11$ complex. This leaves only $46\le n\le50$ real and $n=12$ complex within the claimed ranges. The checker tries all remaining core and tile pairs at those sizes. **All 170 real and 16 complex border bills** admit an explicit whole-side alternative with the stronger $n^2/32$ margin. This proves the theorem.

For any fixed positive $p/q$ the relative saving can also be bounded away from zero uniformly in order. Below 131,072 the control costs at most $(p+q)w^2n^3$ by direct arithmetic. Above that finite range use the [1% grid theorem](weighted-tail.md). Taking the better available circuit gives the conservative relative bound
$$
 \min\left\{0.01,\frac{49p}{2048\cdot131071\,w^2(p+q)}\right\}.
$$
The next comparison gives appreciably larger bounds when $p=q$. The [small-order price proof](small-premiums.md) extends the ranges to real 30 and complex 8 at $q=2p$.

## Equal prices at practical sizes

The [equal-price comparison](practical_orders.py) recomputes every order from 1 to 4,096 for each field. It keeps the same control. On the other side it includes all the map improvements above and 140 additional steps with a [free origin](zero-section.md). Forming the ordinary path sums first lets the [shared lift](shared-lift.md) recover the margins and use the potential $\lambda_D=(c_D-e_D)/2$ to identify two closing entries. This saves another $78D+10$ linear operations at base $2D$ with the same signed outputs as the zero section. The [closing translation](orbit-share.md) saves another $5D+3$ at the same product count. Restoring the six terms that free the origin can increase the number of products relative to the pinned control.

Through side 256 the program also tries incomplete blocks, [cropped binary words](binary-fringe.md) and internal Cartesian conversion as separate choices at the core and tile. It also tests [translated incomplete layers](cropped-maps.md) at these small sides and inserts each of the 56 alternative LITA maps between the external and internal binary stages through total side 4,096. Both sides may pad a core to a larger tested order and incur its full cost. Each independently minimizes the same tiled-border formula. To skip an interval of tile sizes, [the search](grid_isolation.py) bounds the counts of calls and merges from below at its largest tile and bounds per-tile charges from below at its smallest. For thickness $h=n-s$ the [density bound](batch_only.py) uses $hf(b)/b^3$ for $b\le h$ and $f(b)/b^2$ for $b>h$, where $f$ is the core price. Multiplication by $n^2+ns+s^2$ gives a lower bound on tile work from the formula for $L$. All pruning bounds are rounded down. The program independently scans borders through 256 and at multiples of 256, expands the chosen plans into arithmetic and product counts, and checks all overlapping control costs against [the earlier table](double-lift.tsv).

| Field | Orders checked before the 0.05% guarantee | Smallest relative saving in this interval | Where |
|---|---:|---:|---:|
| Real | 46 to 3,687 | $1152/9288517$ | 193 |
| Complex | 12 to 3,655 | $71491/222478961$ | 3,145 |

For every larger order the [grid and exchange bound](double-lift.md) gives at least 0.05% against the same control. Taking the better of the two constructions gives **at least 0.0124% at every real order from 46 and 0.0321% at every complex order from 12**. At every power of two from 2,048 the earlier bound is at least 2% in both fields. The [complete table](practical-orders.tsv) reports the new comparison alone so the two effects can be inspected separately.

The new comparison alone saves at least 1% at 117 real and 116 complex orders through 256. It ties at real orders 1 through 25, 28, 29, 32, 33, 36, 37, 44 and 45, and at complex orders 1 through 11. These are ties of the selected menus. They place no lower bound on unrestricted matrix multiplication.

Two examples explain the tradeoff.

* Real 128 uses $7^4\cdot8^3=1{,}229{,}312$ variable products on each side. The coupled circuit costs $7^4D(8)+(9348-8)8^2=2{,}902{,}720$, saving 512 additions.
* At real 256, keeping the pinned order-32 base and using the closing sums saves $120\cdot8^2=7{,}680$ operations at fixed product count. At equal prices the free origin, shared lift and closing translation save 152,000 total operations with 3,072 extra products. The theorem can choose the first circuit even when the table chooses the second.

## Reproduction

Run the following from this directory with Python's standard library.

~~~sh
python3 -B -S finite_prices.py
python3 -B -S practical_orders.py
~~~

The first checks the square replacements, local binary and rectangular identities, induction and border cases. The second checks the exact finite minima and the saved table byte for byte. It records every side through 4,096 in each field. The separate [small-map](small-shared.md#reproduction), [order-four](four-reuse.md), [closing-sum](closing-sums.md), [shared-lift](shared-lift.md#verification), [closing translation](orbit-share.md) and [cropped map](cropped-maps.md) checks substantiate the local constants. The two price programs use those constants without downloading the original tensor catalogues. These are exact operation bounds. They do not measure floating-point error, traffic or GPU time.
