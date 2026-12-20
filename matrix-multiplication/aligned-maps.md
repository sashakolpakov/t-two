# What the torsor grids save after the other circuits catch up

At real order **4,096**, adding grids to the optimized recursion takes the price from **41,944,136,000** to **39,972,019,008** real operations, a **4.7018%** reduction. The previous grids with all the same recursion improvements already cost **40,000,939,968**. Improving those grids accounts for the last **0.0723%** of their cost.

For the comparison with the previous grids, strict improvement holds at **every real order from 50,449 through 65,536** and **every complex order from 38,101 through 65,536**. Each immediately preceding order ties, even if the reference has no grids. The [integer comparison](grid-isolation.tsv) also records smaller orders and every multiple of 128 through 65,536. The finite endpoint is a limit of this check.

## Three prices for a single product

Use the same real arithmetic units for all three prices. Count one per real addition, subtraction, product or fixed nonunit scale. Signs and copies are free. Charge both parts of a fused multiply-add. Include the maps on both inputs, the output transpose, padding, conversions and assembly. A complex product starts and ends in Cartesian coordinates. Each alternative can optimize its own single tiled border. All calculations concern exact dense products. These are constructive upper bounds for specified circuits. They give neither minimum tensor rank nor measured speed, memory use or floating-point accuracy.

1. **No grids** uses the full [path recurrence](path-sharing.md#optimizing-a-child-when-a-product-can-cost-more-than-one) with the shorter maps below. It includes classical stopping, 179 square steps including 28 LITA bases, the rectangular split, both complex coordinate systems and conversion to real products.
2. **Original grids** adds the [existing menu](cycle_prices.py), mixed groups, aligned triples, partial lanes, ordinary recursion above a grid and the basis precomposition below. At most one grid stage occurs on a path. Square point prices come from the same no-grid recurrence. Both grid versions use the same rectangular point rules.
3. **Revised grids** keeps these choices and uses [grid reuse](grid-reuse.md), the new cycle projection and the new weight rule. The allowed digit lengths, cut sizes, binary depths and group sizes agree. The unshifted odd cuts can discard more points. A fixed grid size need not have a fixed number of products.

No side uses the specialized panel borders. The first percentage in each pair divides by the no-grid price. The second divides by the original-grid price. Each compares directly to the revised price.

| Order | Real vs no grids | Real vs original grids | Complex vs no grids | Complex vs original grids |
|---:|---:|---:|---:|---:|
| 1,024 | 0 | 0 | 0 | 0 |
| 2,048 | 2.987370% | 0.122379% | 3.341516% | 0.082723% |
| 4,096 | 4.701770% | 0.072301% | 4.906531% | 0.048595% |
| 8,192 | 5.229434% | 0.039128% | 2.298422% | 0.026310% |
| 16,384 | 3.594692% | 0.023248% | 3.989960% | 0.011874% |
| 32,768 | 4.451641% | 0.010334% | 4.922102% | 0.007076% |
| 65,536 | 5.105315% | 0.006115% | 12.378449% | 0.000462% |

### How far the 1% saving persists

For **every integer order** in each interval, in **both fields**, the revised circuits cost at most 99% of the no-grid price. These 7,265 orders also strictly improve the original grids. At each adjacent order within the tested range at least one field falls short of 1% against the no-grid price.

| Power of two | First order | Last order checked with a continuous 1% saving | Number of orders |
|---:|---:|---:|---:|
| 2,048 | 2,022 | 2,064 | 43 |
| 4,096 | 3,698 | 4,654 | 957 |
| 8,192 | 8,162 | 8,248 | 87 |
| 16,384 | 16,135 | 16,504 | 370 |
| 32,768 | 32,264 | 33,024 | 761 |
| 65,536 | 60,490 | 65,536 | 5,047 |

The final interval reaches the end of the table. For example, the 4,096 interval includes both 4,095 and 4,097. At 3,697, the complex price is 93,982,347,585 versus 94,818,484,530 without grids, just 0.882% lower. At 4,655 it is 176,900,983,019 versus 178,593,837,741, a 0.948% reduction.

## Keeping an odd cycle in its original coordinates

Use the [six-label construction](cycle-eight.md#ordered-digit-pairs) with point $p=(p_0,\ldots,p_5)$, label groups $\{2s,2s+1\}$ and slots $s=0,1,2$ for left, right and test. Every row in slot $s$ omits one coordinate in group $s$ and one outside it. A leaf requires each of its four active coordinates to differ from $s$. A star sums the leaves omitting a particular coordinate of group $s$.

For odd $t$ the weight is $w_0=-(t+1)$ and $w_i=1$ otherwise. At any retained point some left leaf survives. All zero positions must therefore lie on its omission edge. At most one is inside group zero and at most one is outside. Consequently
$$
 \prod_{j=0}^5 w_{p_j}
 =w_0^{[0\in\{p_2,p_3,p_4,p_5\}]}
  w_0^{[0\in\{p_0,p_1\}]} .
$$
Apply the first factor to the left input and the second to the right. Each flag is independent of both coordinates of its own group. Thus a projected star can choose the scaled or ordinary copy at its address, even when the omitted coordinate changes. Each transformed block serves both orientations. Four blocks per input suffice, giving at most $8(t+1)^4$ scales for the copies. The [shifted version](cycle_shift.py) allowed $20t(t+1)^3$ translations and $12(t+1)^4$ copy scales.

The one-axis section and its normalized dual are unchanged. Slot zero has no nonunit ratio. Each other slot needs at most one nonunit scaling per fibre, since the exceptional zero occurs either as a digit or as the sum index. The integer fixtures clear denominators in each of six pairings and check $(t+1)^6$ times the answer at odd $t$. The priced maps use the normalized dual.

### Shared addresses and unused fibres

For a cut deleting $X\times Y$ with $|X|=a, |Y|=b$, put $z=t-1$, $u=z-a-b$ and $q=2(t^2-ab)$. For $u>0$ the support check [enumerates](cycle_projection.py) the three exceptional symbols, $X,Y$ and the remaining ordinary class on each label. Their multiplicities are $1,1,1,a,b,u$. Since no coordinate is translated, every ordered digit pair can be checked against the deletion. Completing a projected address with an unmarked ordinary symbol introduces no forbidden pair or exceptional value.

The [two-address identity](grid-reuse.md#the-4096-example) saves one addition whenever a positive and negative pair use the same two wires. In the representative star these are the addresses $(i,j,j,k,l)$ and $(j,k,l,i,i)$ with $i,j$ ordinary. Both omit the same center. After rotating to slot $s$, the variable pair $k,l$ occupies the two other groups in turn. For the odd right slot exclude zero among $k,l$ so both addresses read unscaled copies. In the left slot the two other groups contain the same zero flag at both addresses. The test has no flag. For $e=1$ in the odd right slot and $e=2$ elsewhere set
$$
 J_e=u^2((z+e)^2-e)
 +\sum_{h\in(u+a,u+b)}(h^2-u^2)((h+e)^2-e).
$$
Here the sum counts both classes even if $a=b$. The first term has unmarked $i,j$ and allows all eligible $k,l$ except a repeated exceptional value. Otherwise allow only one marked class throughout. Both stars together save $2J_e$ per slot. At $u=0$ the allowed even cuts keep the [earlier conservative bound](partial_lanes.py) and use only all-$X$ or all-$Y$ addresses, saving $2(a^4+b^4)$ per slot.

For each block take the union of all reads from both orientations before deleting pairs. Trace this set backward through the four axes. Each required sum needs the exceptional copy and all $z$ ordinary copies, using $z$ additions. Each ordinary symbol on a free axis has multiplicity $z$. Using axes numbered from zero, the forward orders are $(1,2,0,3)$ in the two inputs and $(0,3,1,2)$ in the test. The [backward count](cycle_prune.py) gives, per block,
$$
 \begin{aligned}
 \text{full sums}&=15+28z+18z^2+4z^3,\\
 \text{required sums}&=2+20z+17z^2+4z^3 .
 \end{aligned}
$$
This enumeration is symbolic in $z$ because the read condition only distinguishes the three exceptions from an ordinary digit. Zero filling a cut can only shrink the needed set. Four blocks thus save $4z(13+8z+z^2)$ additions in each slot. This saving occurs inside the transforms, before the address sums. Retain the full scale allowance. The test transpose adds $R-q^2$ where $R$ is the retained point count.

At $t=16$, $q=512$ and point side eight, $R=31,969,861$ is unchanged. Reused sums save 24,796,800 additions, and the four-axis pruning saves $3\cdot4\cdot15(13+8\cdot15+15^2)\cdot64=4,124,160$ more. The bill is
$$
 960R+64(37,769,055+37,769,055+69,476,772)=39,972,019,008 .
$$
At odd $t=13$ and point side five the same computation gives $225\cdot10,423,600+25(12,749,824+12,796,732+22,944,936)=3,557,597,300$ for real order 1,690.


## Shared changes in the comparison

### A rectangular lower bound for the given forms

In the [Hopcroft–Kerr formula](hk_maps.py), the left and right maps each have four copies of coordinates and eleven other target directions. Each of the eleven requires a first new wire. With signs and copies free a circuit with binary sums needs at least eleven additions per map, even with arbitrary scalar rescalings. Writing $a,b,c,d,e,f$ for that map's six inputs, the left map shares $a+b,c+d,a+b+f,c+d+e$. The right map shares $a+c,b-e,a+c-d,b-e-f$. Each then takes seven further additions. The fixed output map uses 21 additions. All 324 tensor coefficients are checked.

For $x=\lceil n/3\rceil$, $y=\lceil n/2\rceil$ and real width $w=1$ or $2$ this changes $w(34xy+21x^2)$ to $w(22xy+21x^2)$. Each of the 15 rectangular products still pays its additional $wx^2$ merge when realized as one square and four half-size squares. The lower bound concerns separate encoders for this specific list of directions.

### Reusing the boundary of a LITA base

At base $2D$, set $t=D-2$. On the first input the margins and triangles have already produced $8D+2$ edge entries with factor $-t$. Keep this factor through the boundary. In each slot write $b,c,f$ for the corresponding three edge entries, $b',c'$ for their partners and $g$ for the origin, all in the slot's common scale. Retain
$$
 v=b'-f-g,\quad r=c'-f-g,\quad x=v+(c+f),\quad z=r+(b+f).
$$
Both parenthesized sums are already available. The tail reuses $-2b$ and $2b'$. In the first center map scale the three shared forms by the common magnitude $t^3/8$ before their four signed combinations. The [explicit circuit](preweighted_boundary.py) charges the boundary $129D+33$ additions and $31D+20$ scales, and the center 59 additions and 30 scales. Compared with the path recurrence before center reuse this saves $22D+86$ operations. The 77 from [center reuse](grid-reuse.md#the-center-and-the-smaller-orders) are included.

Each of the 28 pinned sizes is checked on independent formal entries, margins and the output adjoint against the [LITA source](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py). At real order 256 a base of side 32 with children of side eight saves $(22\cdot16+86)64=28,032$ operations. All three current prices already include this change.

### The order-four maps

The [48-term tensor](https://fmm.univ-lille.fr/4x4x4_tensor.mpl.bz2) admits [sixteen disjoint relations](triple_sharing.py) $uL_i+vL_j=L_k$. Multiply $L_i,L_j$ by $u,v$ and compensate on their right partners, preserving every trilinear summand. For 15 of these triples defer one of the three left rows. Compute the other 33 rows with proportional sums shared and then recover the deferred rows by one addition each. The [left map](four_left.py) gives the precise choice in each triple. The [partner rewrites](four_right.py) replace six right sums and ten test sums and remove unused gates. The right pays five extra inverse scales. The complete bill is
$$
 85+(68+10+5)+(69+7)+(48-16)=276.
$$
The last term transposes the test map. The previous prices were 328 for separate children and 338 when alignment was required. The check covers every tensor coefficient, every relation, the transpose and two full small grids.

### Moving the common basis changes before the split

Pad to $4v$ with $v=2^j qk$ for $1\le j\le4$, digit capacity $q$ of a 14-row grid and point side $k$. Use 14 triples on three aligned grids, carrying $j$ binary levels. On the two remaining triples, one binary split gives $6\cdot7=42$ terms of side $h=v/2$. Applying the same binary map in each of the three positions of a relation preserves the relation. Hence these terms also form 14 triples and can use the same grid with $j-1$ binary levels.

Each of the $j$ external changes acts on an inner binary axis. The order-four circuit acts on the 16-block axis. They commute by the tensor product identity $(A\otimes I)(I\otimes B)=A\otimes B$. The test contraction obeys the transposed identity, with the same input and output dimensions. So move each change before the split on all three slots. In scalar units before multiplying by $w$, the old and new external costs are
$$
 3(42jv^2/4+42(j-1)h^2/4+6h^2),\qquad
 3\cdot16jv^2/4 .
$$
Their difference is $(219j-27)v^2/8$. The first six splits retain $6\cdot12h^2$ of internal work. To check the price independently, let $R,A$ be point count and map charge of the untransported group of three grids. Write $B_i=4^i A+4R(7^i-4^i)$. The resulting point count and linear charge are
$$
 R(7^j+7^{j-1}),\quad
 w\big[(276+12j)v^2+72h^2+(B_j+B_{j-1})k^2\big].
$$
The [two calculations](aligned_maps.py) agree on 1,088 choices for **each** grid menu. Both menus receive this saving.

For example, at real order 32,768 take $q=512,j=1,k=8$. The revised grid gives $9,084,479,040\cdot960+51,381,923,956\cdot64=12,009,543,011,584$. At 65,536 use $j=2$ to get $63,591,353,280\cdot960+314,591,775,952\cdot64=81,181,572,809,728$. At complex order 65,536 a different circuit uses two weighted 24-row grids at $t=14$, padded to point side six. Its bill including exterior conversion is
$$
 2[54,443,278,576(3\cdot396+4\cdot36)+2\cdot36\cdot531,021,404,043]
 +2\cdot276\cdot16,384^2+9\cdot65,536^2=221,690,807,386,032 .
$$

## Coverage and the last ties

Among the 512 multiples of 128 from 128 through 65,536, the revised grids are strictly cheaper at 458 real and 448 complex orders against either of the two controls. All the remaining prices tie. For multiples of 1,024 there are seven real ties at 1,024, 13,312, 19,456, 25,600, 33,792, 38,912 and 50,176. The first four are also the only complex ties. On the 16 multiples of 4,096 the smallest savings against the no-grid control are **3.2374%** at real order 12,288 and **2.2984%** at complex order 8,192, rounded down. Against the original grids the respective minima are **0.006115%** and **0.000462%**, both at 65,536.

The [finite verifier](grid_isolation.py) first checks that both exterior core price arrays $f,z$ are nondecreasing and $z\le f$ at every integer. Here $f$ is either control and $z$ is the revised price. Each may also tile a border of thickness $h=n-s$ with $7n/8\le s<n$ and common tile side $1\le b\le n$. Write $a=\lceil n/b\rceil$, $l=\lceil s/b\rceil$ and $u=\lceil h/b\rceil$. The reference bill is
$$
 f(s)+wn^2+P f(b)+wM b^2,\qquad
 P=u(a^2+al+l^2),\quad M=(u-1)a^2+u(a+l)(l-1).
$$
The three rectangular products for the border have $P$ tiles and $a^2+u(a+l)$ outputs, so the difference gives $M$ additions of whole tiles. The $wn^2$ term assembles the result. For the unpeeled choice use $f(n)$ alone.

For a fixed $h$, the point products cost at least
$$
 (n^2+ns+s^2)\min_b \left(\max(1,h/b)\frac{f(b)}{b^2}\right).
$$
The [density computation](batch_only.py) rounds this lower bound per unit area down, using a prefix minimum of $f(b)/b^3$ and a suffix minimum of $f(b)/b^2$. Even allowing sides up to 65,536 here preserves the lower bound. For any remaining interval of tile sizes $[L,H]$, use $P(H),M(H)$ and $f(L),L^2$ to lower bound the cost. The counts decrease weakly with tile side while unit costs increase weakly. Bisect whenever the interval can still improve the incumbent. Singleton intervals give exact bills. The independent [tile scan](weighted_cover.py) checks the transition orders and all multiples of 4,096.

If the best reference core has $z(s)<f(s)$, keeping its border already gives strict improvement. Thus a tie requires at least one optimal reference core among the core ties. For each order in descending order, discard a tied core when even its lower bound exceeds $z(n)$. If any remain, minimize both prices exactly. The search starts at the smaller of 65,536 and $\lfloor8s_{\max}/7\rfloor$ where $s_{\max}$ is the last tied core. This covers all higher orders in the finite range by the core restriction. These are the final ties for both controls.

| Field | Last tied core | Last tied full order | Core used there | Tile | Equal price |
|---|---:|---:|---:|---:|---:|
| Real | 58,752 | 50,448 | 50,400 | 48 | 41,869,799,742,807 |
| Complex | 38,080 | 38,100 | 38,080 | 20 | 56,363,207,537,239 |

A tied core can lose after border optimization. At 58,752 real, the revised circuit uses a core of 58,560 and a tile of 192 at total cost 61,594,308,019,468. Conversely a tied core can extend a tie to larger orders as the complex row demonstrates.

### Certifying the 1% intervals

Use the no-grid core prices $f$ and revised core prices $z$. For a fixed order $n$, [the interval check](batch_only.py) splits the possible reference core sides into intervals $[a,b]$. On each interval there are two sufficient tests.

* If $100(f(a)-z(b))\ge f(n)$, reuse the reference border. The cost reduction is at least one percent of even the unpeeled reference bill.
* Write $p(h)$ for the nondecreasing lower bound per unit area described above, with $p(0)=0$. The reference costs at least $B=f(a)+(n^2+na+a^2)p(n-b)$. If $100z(n)\le99B$, use the revised unpeeled circuit.

Bisect inconclusive intervals. When neither test resolves a singleton, minimize both border prices exactly for that order. Check each adjacent failure by the same procedure. These are integer inequalities throughout.

For the second comparison, let $x$ denote the original-grid core price with common maps. The verifier checks $z(s)\le x(s)\le f(s)$ and that $z(s)=x(s)$ implies $x(s)=f(s)$ for every side in range. If the full prices of the two grid versions tie, copy an optimal original-grid recipe to the revised side. Every core and tile it uses must tie, so the no-grid side can match its full price. Consequently a strict saving against the no-grid side implies a strict saving against the original grids here. The percentages need separate denominators.

## Combined improvements against the earlier reference

The [second table](aligned-costs.tsv) retains the [earlier matched control](grid-reuse.md#matched-comparison) unchanged. Its 300 rows include all 164 earlier reference prices. The first reuse column where available comes from the earlier grid table, which excluded the separate small-order center correction. The revised column now includes all the improvements above. For example, the 7,012,501,504 operations saved at 32,768 real consist of 1,241,139,200 from grid reuse, $62\cdot8192^2$ from the aligned order-four circuit and $24\cdot8192^2$ from moving the basis changes. Only the first of these distinguishes the two current grid controls.

For this earlier control, [the unbounded proof](grid-reuse.md#why-the-gain-persists-when-both-sides-use-grids) still applies by retaining all earlier choices, including its separate large rectangular construction. Thus the **combined** savings hold at all real orders from 228 and complex orders from 148 with uniform fraction at least $1/12,335,637,786,441,787$. This tiny bound has no practical significance by itself. It does not extend the new comparison with common maps beyond 65,536.

For the finite bounds below, exclude the separate large rectangular construction, minimize the border through 1,024 and thereafter use the smallest core gap in $[\lceil7n/8\rceil,n]$ divided by the unpeeled reference price at $n$. This works because the revised circuit can retain every tile of a chosen reference border. The [sliding minimum](aligned_comparison.py) checks each integer and rounds the fraction down to parts per billion.

| Through order | Combined from 228 real | Combined from 148 complex |
|---:|---:|---:|
| 1,024 | 0.0640511% | 0.1727006% |
| 2,048 | 0.0640511% | 0.0628523% |
| 4,096 | 0.0491726% | 0.0330502% |
| 8,192 | 0.0271429% | 0.0197783% |
| 16,384 | 0.0175100% | 0.0125657% |
| 32,768 | 0.0136233% | 0.0036102% |
| 65,536 | 0.0034481% | 0.0003674% |

## Reproduction

Use standard-library Python 3.11 or later in this directory. Supply local copies of the linked Lille data and LITA generator. The source loaders check their hashes. The last two commands rebuild both cost tables from the formulas and compare them with the saved files. No dense matrix of the listed large orders is allocated.

~~~sh
python3 -B -S hk_maps.py
python3 -B -S cycle_prune.py
python3 -B -S cycle_alias.py
python3 -B -S cycle_weights.py
python3 -B -S four_right.py --source "$LILLE_FOUR"
python3 -B -S four_left.py --source "$LILLE_FOUR"
python3 -B -S preweighted_boundary.py --source "$LITA_SOURCE"
python3 -B -S aligned_maps.py
python3 -B -S aligned_comparison.py
python3 -B -S grid_isolation.py
~~~
