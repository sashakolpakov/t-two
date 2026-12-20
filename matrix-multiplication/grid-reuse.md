# Reusing sums inside a product of torsors

**For every real order $n\ge228$ and every complex order $n\ge148$, the revised circuits have strictly lower arithmetic cost than the reference with the same grids.** The guarantee is uniform in $n$. The proof has two parts. Sharing sums across different addresses on the same grid and sharing child maps along [four-term paths](path-sharing.md) suffice from 496 real and 148 complex. A separate reuse of the common origin in the LITA center extends the real interval down to 228.

The comparison is for one exact dense product. One real addition, subtraction, product or nonunit scale costs one. Copies and signs are free. Both sides pay for padded sizes, all output assembly and any complex coordinate conversions, with Cartesian input and output. These are upper bounds for two specified families of circuits. The question of how few scalar products suffice remains open. Nothing here measures elapsed time, memory traffic or floating-point error.

## Matched comparison

The reference is the independent column of the [previous equal-grid control](path-grid-control.tsv). Its standalone recursion uses the [179 square steps](path_prices.py), including the 28 pinned LITA bases with both previous map reductions, classical stopping, Hopcroft–Kerr splitting and conversion to three real products. It can also use the [grid catalog](cycle_prices.py) with one grid stage on a path, standalone point prices, mixed groups, aligned triples, partial lanes and ordinary recursion above the grid. The same finite grid list is available at every order. Point sizes and ordinary recursion depths are unbounded. Both sides have the same exterior conversion and [tiled border](weighted_cover.py). Neither uses specialized panel or cycle borders.

The first revision uses paths and cheaper grid maps. It keeps the capacities, ranks, outer charges and grid choices. The [164 recorded comparisons](grid-reuse.tsv) isolate this change. All 128 legacy sample prices on the reference side agree exactly. The other 36 rows include less regular orders and larger powers of two. The separate center change is used only through 496 in this report. The large rectangular construction below is needed for the unbounded proof and is excluded from the measured arithmetic table.

| Order | Real reference | Real revised | Saved | Complex reference | Complex revised | Saved |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 896,231,168 | 891,688,256 | 0.506891% | 2,646,800,640 | 2,630,969,280 | 0.598132% |
| 2,048 | 5,908,092,784 | 5,901,893,584 | 0.104927% | 17,480,629,840 | 17,468,231,440 | 0.070927% |
| 4,096 | 40,000,939,968 | 39,976,143,168 | 0.061991% | 119,028,225,856 | 118,978,632,256 | 0.041665% |
| 8,192 | 274,883,791,728 | 274,783,509,456 | 0.036482% | 802,024,465,120 | 801,825,960,800 | 0.024750% |
| 16,384 | 1,815,221,618,048 | 1,814,824,609,408 | 0.021871% | 5,228,371,513,600 | 5,227,750,944,000 | 0.011869% |
| 32,768 | 12,016,555,513,088 | 12,015,314,373,888 | 0.010329% | 35,089,501,215,232 | 35,087,018,936,832 | 0.007074% |
| 65,536 | 81,216,971,236,352 | 81,212,006,679,552 | 0.006113% | 221,719,749,048,704 | 221,718,724,673,456 | 0.000462% |

On the 64 multiples of 128 through 8,192, paths alone won 18 real and 23 complex comparisons. Paths plus grid reuse win 62 real and 63 complex comparisons. Center reuse breaks the real 256 tie, bringing both counts to 63. Order 128 still ties in both fields. See the [sharp lower bound for the fixed binary maps](binary-obstruction.md) for a limitation of rescheduling those maps.

## The 4,096 example

At $t=16$ the [six-label cycle](cycle-eight.md) has capacity $2t^2=512$. Each of the 31,969,861 points multiplies matrices of side eight. The reference pays 960 operations per point and $64(2\cdot37,919,685+69,627,402)$ for the maps. In the first star of slot zero, suppress the omitted label. At one address the positive pair reads
$$
 (i,j,j,k,l)\quad\longmapsto\quad
 B_0(j,l,k,i)+B_6(j,k,l,i).
$$
At $(j,k,l,i,i)$ the negative-orientation pair reads the **same two wires**. Both use the same transformed blocks $B_0,B_6$. The equality is entrywise for every input. Compute the sum once and route it to both addresses, taking a common sign if needed. The subscripts encode the block bits with the ignored bit set to zero.

Take $i,j$ ordinary and $k,l$ arbitrary among the 17 allowed symbols except for a repeated exceptional symbol. This gives $15^2(17^2-2)=64,575$ pairs per star. Six stars and $8^2$ real entries per block save exactly
$$
  6\cdot64,575\cdot64=24,796,800
$$
additions, the full real difference in the table. Each point multiplication is unchanged.

### Signs, cuts and distinct uses

Keep every positive orientation positive. On a negative orientation $c$, give slot $s$ sign $(-1)^{x_s(c)}$ where $x_s$ is its own bit. The sign is constant on that half of the star. The [wire checker](cycle_alias.py) enumerates all $8^3$ triples and checks the coefficient of every surviving partition against the old signs. It also checks the two wire indices symbolically at each of the six stars. Both address maps above are injective in $(i,j,k,l)$. A star can use a saved pair on both halves, which are separate additions even if their addresses coincide.

For a cut deleting $X\times Y$ with $|X|=a, |Y|=b$, put $u=t-1-a-b$. When $u>0$, complete the omitted coordinate with an unmarked ordinary symbol. If $i,j$ are unmarked, the two possible marked positions $k,l$ are in one group, so they cannot create a deleted ordered pair in the leaf. Otherwise admit at most one marked class among the four symbols. Excluding repeated exceptional symbols leaves the other slots live. The count per star is
$$
 J=u^2((t+1)^2-2)
   +\sum_{h\,\in\,(u+a,u+b)}(h^2-u^2)((h+2)^2-2),
$$
where both terms are counted even when $a=b$. At $u=0$ take all four symbols and the anchor in $X$ alone or $Y$ alone, giving $a^4+b^4$ uses. None of these has a deleted pair, so the discount is disjoint from the previous pruning.

Even cycles save $2J$ in each slot, with the saturated count substituted if necessary. For odd cycles only the test slot uses the alias, leaving translated leaves alone. Before any translation the first slot always uses the lower active map. Its digits and summation point avoid the exceptional weight at zero. This removes the old allowance of $4((t+1)^4-t^4)$ scales there. All translation costs remain charged. For a transposed test map a saved addition carries over because the difference between the forward and reverse addition counts is fixed by the input and output lengths.


## The other grids

The [address calculation](live-fibres.md#exact-reverse-dependencies) applies to a row with three omitted labels per slot. On the six active axes of a slot write $X$ for sum positions and $Y$ for exceptional copies. The remaining positions are ordinary. There are $z=t-1$ choices for an ordinary digit. With $j\in X$, the needed inputs are the two signatures
$$
 (X\setminus\{j\},Y),\qquad (X\setminus\{j\},Y\cup\{j\}).
$$
The first represents an entire ordinary fibre. The second supplies its initial summand. The signed copies are those of the one-axis maps, including the signs in the normalized dual section. We use the following schedules.

**Projected grids with 12 or 14 rows.** Three axes can sum. The other three are copies. Choose an axis order separately for each of the eight exceptional patterns on the copy axes. These slices use disjoint data, so their orders need never agree. The [schedule](grid_alias.py) tries the six orders at $t=8$ and fixes the selected orders at every length. Trace the two dependencies backwards as sets, deduplicating each sum. When forming $j$, count ordinary inputs with $(X\setminus\{j\})\cup Y$ fixed exceptional. This is exact for the support test used here. Replacing a digit by the exceptional digit preserves admissibility, so earlier sums have that completion whenever any completion exists. The exceptional term on $j$ itself is available whenever the fibre is live. Each surviving ordinary input costs one addition. Using the uncut terminal support throughout may overcharge a cut.

The two active index triples are counted independently. For a triple with $f$ free positions start with $z^f$. If both distinguished positions are free, subtract the following forbidden choices as appropriate.

* An ordinary square cut of width $a$ removes $a^2 z^{f-2}$. On the rectangular variant use width two for the contracted triple and one elsewhere.
* The special cut with $c$ colors removes $(2c-1)z$ for $f=3$ and zero for $f=2$.
* The hybrid removes $3z$ for $f=3$ and one for $f=2$.

Keep the smaller saving against either old price when both are available. For the hybrid take the smallest saving over all slots to allow the old slot sorting. For unmarked grids the resulting reductions are $2z^2+14z^3+10z^4$ per slot at 12 rows and $(8,10,10)(z^3+z^4)$ at 14 rows. All cut choices are checked separately.

**Three aligned grids.** When the third left input is a sum of the first two, the reference forms it again at the point level. At least $pq^2$ point sums can be replaced by existing copies for $p$ rows of untransported capacity $q$. In row $i$, set the three omitted coordinates of slot zero to the symbols excluding that slot. This isolates the row since the omission triples are distinct. The other six coordinates can take the copy values of any two admitted words. Both partner slots see admitted words too, with an all-exceptional word in the third position. Their row $i$ survives. Distinct rows or word pairs give distinct points. The third raw array and its external basis changes were already paid for. If the per-slot reductions are $d_0,d_1,d_2$, the total reduction after $b$ binary factors is
$$
 4^b(2d_0+3d_1+3d_2+pq^2).
$$

**Weighted grids of 23 and 24 rows.** The [pivot rule](weighted_pivots.py) works with all six sum axes. Process signatures in decreasing $|X|$, then increasing mask pair. Choose $j\in X$ introducing the fewest new input signatures, breaking ties by label. Emit the sums in reverse order. Each needs $z^{7-|X\cup Y|}$ additions. The decreasing dependency size proves that every required input is available. For odd lengths apply this only to slot zero and remove its unnecessary $p((t+1)^6-t^6)$ scale allowance for the same reason as on the cycle.

**Centered grid of 24 rows.** A negative sum takes $t-1$ additions and a free sign. Save one operation per such fibre on all six axes of slot zero and the last three axes of slot one. On zero-based axis $j$ the multiplicity is $24(t+1)^jt^{5-j}$. The correction forest also repeats pair sums. Prescale each test leaf once per positive correction degree, retaining the existing grouped scaling charge. Identify nodes only when they omit the same two labels and have identical children, requiring equal scaling degree on the test side. The enumeration in [grid_alias.py](grid_alias.py) saves another $(14,14,4)(t+1)^7$ operations in the three slots.

The [catalog check](grid_transfer.py) pairs each record with its original by capacity, point count and tag. Every combined map cost decreases strictly. For rectangles both the combined input charge and the output charge are individually nonincreasing.

## A rectangular point of arbitrary size

Let $T(i,j)$ be the [old rectangular price](broad_cover.py) of an $i\times j$ by $j\times i$ product in any of the three internal modes. Their real widths $w$ are $1,2,2$. For $i\ge137$ and $i\le j\le2i$ we can save at least
$$
 (T(i,j)+5wij)/4000.
$$

Pad the shape to $(4x,4y,4x)$ with $x=\lceil i/4\rceil$, $y=\lceil j/4\rceil$. Transport both external binary changes before either internal map. Each input uses $4+4+3(4+7)=41$ additions per address. The transposed test takes $41+49-16=74$. Hence the price is $49T(x,y)+w(82xy+74x^2)$. The [verifier](rectangle_transfer.py) checks the $16^3$ block coefficients and an uneven padded shape. It checks 27,948 integer shapes at $137\le i\le272$ in all three modes, allowing transport above or below conversion to real products.

For larger $i$ put $m=\lceil i/2\rceil$ and $l=\lceil j/2\rceil$. Direct real arithmetic loses to one padded binary step. Direct Cartesian arithmetic loses to conversion. For a winning binary branch, $m\ge137$ and $m\le l\le2m$. For a conversion apply the real result at the current size. The two inequalities
$$
 35ml\ge 8ml+7m^2+5ij,\qquad
 15ij\ge 2ij+3i^2+10ij
$$
pay for the next map and preserve the allowance. This proves the induction.

For a partial lane the reference uses a direct real product or three such products with conversion. Replacing each real product by one binary step changes $(2j-1)i^2$ to $(14m+8)ml$. Here the same saving claim holds with denominator 64. For $Q$ the grid capacity, $i=\lceil n/(3Q)\rceil$ and $j=\lceil n/(2Q)\rceil$, so $j-1\ge i$ throughout this large-size case. The shorter lane also qualifies. The verifier proves the polynomial inequalities on all four parity classes by checking the mixed forward differences at the origin in nonnegative excess variables. The polynomials have degree at most three in each variable, so the 16 binomial coefficients per polynomial certify the entire quadrant.


## Why the gain persists when both sides use grids

Write $F$ for the reference standalone core price, $H$ for the standalone price after exterior conversion and optional border, $G$ for the grid-enabled reference and $Y$ for the revised price. The last two also include conversion and border. In this section a revised circuit can use the rectangular point improvement. We will show
$$
 K(G-Y)\ge H-G,\qquad K=12,347,985,772,213.
$$
The idea is to pay for the entire possible advantage of using a grid out of a fixed multiple of the new saving on that grid. This avoids assuming that an optimal reference ever chooses a particular grid.

### Replacing one grid

For a grid of cost $I$ with $p$ products to be done, let $B$ be the charge for doing those products independently with $F$. Count $3p$ products for an aligned triple of $p$-row grids. Let $R$ count all point products after transport. Put $Q$ equal to the outer digit capacity after transport, $h=\lceil\log_2 Q\rceil$ and $\Delta$ equal to the reduction in the combined map charge at unit side and width. Use the matching revised entry of cost $I'$.

For a square grid of side $v$, $B=pF(v)$. With $k=\lceil v/Q\rceil$, padding to $2^h k$ and applying $h$ ordinary binary steps gives
$$
 F(v)\le7^h F(k)+5w(7^h-4^h)k^2,\qquad
 wk^2\le F(k)\le 4wk^3.
$$
The first bound sums the 15-addition maps. Padding is allowed, and the standalone recurrence is nondecreasing by induction on size, with real conversion evaluated first. The lower bound follows by the same induction using $r\ge d^2$ on square steps and $15(\lceil k/3\rceil^2+4\lceil k/6\rceil^2)\ge k^2$ on the rectangular step. Direct arithmetic gives the upper bound, using three real products for encoded data.

* If $k<7,425$, save at least $w\Delta k^2$. Thus $B/(I-I')\le p7^h(4\cdot7,424+5)/\Delta$.
* Otherwise [path sharing at square points](path-sharing.md#paths-alone-above-the-checked-range) saves at least $0.009 R F(k)$. Thus $B/(I-I')\le6p7^h/(0.009R)$.

For the Hopcroft–Kerr branch put $x=\lceil n/3\rceil$, $l=\lceil n/6\rceil$. Each of its 15 rectangular products has an independent fallback at $F(x)+4F(l)+wx^2$. Thus $B\le6pF(x)$. The contracted capacity $Q'$ satisfies $3Q\le4Q'\le4Q$. The point shape $i=\lceil x/Q\rceil$, $j=\lceil n/(2Q')\rceil$ has $i\le j\le2i$.

* For $i<137$, the nonincreasing input and output charges give $I-I'\ge w\Delta i^2$, hence $B/(I-I')\le6p7^h(4\cdot136+5)/\Delta$.
* For $i\ge137$, each point price is at least $F(i)$. Indeed, at $j=i$ the old rectangle recursion uses a subset of the standalone options and it is nondecreasing in $j$. Direct short lanes also have contracted side at least $i$. The rectangular lemma therefore gives $B/(I-I')\le36p7^h\cdot4000/R$.

The [integer calculation](grid_transfer.py) takes the maximum of the ceilings over 14,435 ordinary square records, 2,525 aligned triples, 13,928 rectangular records and 195 partial variants. It gives the stated $K$, including the widest transported choices. Each replacement thus satisfies $K(I-I')\ge B-I$.

### Assembling the replacements

Take a minimizing reference recipe. For each occurrence of a grid use the corresponding revised circuit and retain all outside maps. Independent children can retain their costs. To bound $H$, replace the same occurrences by their independent fallbacks. Unused padded rows can be discarded. The following details ensure the resulting charge bounds a legal standalone recipe.

* For a pair of side $v$ split at $m=\lceil v/2\rceil$, the outside charge $30wm^2$ plus $14F(m)$ covers $2F(v)$ by the binary recurrence. Three paired groups use $90wm^2$ and 42 children. This also covers the paired real products inside a conversion to three real products.
* In a rectangular step retain the outer maps, charging the extra $wx^2$ once for each fallback product. This restores the ordinary Hopcroft–Kerr bill. For the aligned four- and five-way steps the outside maps already cover their standalone equivalents. The same applies to the original outer square maps above grids. Mixtures partition the child slots, so the fallback inequalities add.
* Ordinary steps above those groups only sum child charges and nonnegative common maps. The same choices of padding, exterior conversion, border width and tile size remain feasible. A cheaper standalone choice can only lower $H$.

Consequently summing the replacement inequalities gives $K(G-Y)\ge H-G$. We also have $Y\le(1-\delta)H$ with $\delta=1/1000$ for every real $n\ge496$ and every complex $n\ge148$, by the [standalone path theorem](path-sharing.md#what-is-proved). Substituting $H\le G+K(G-Y)$ gives
$$
 \frac{G-Y}{G}\ge \frac{\delta}{1+(1-\delta)K}
 =\frac{1}{12,335,637,786,441,787}.
$$
This very small bound proves a positive fraction uniformly over all remaining orders. The finite bounds below are substantially stronger. There is no change of asymptotic exponent asserted here.


## The center and the smaller orders

In each of the three maps keep four boundary wires, up to sign,
$$
 x=Y_0(D,D)-g,\qquad v=Y_3(D,D)-g,\qquad
 z=Y_2(D,D)+g,\qquad 3g.
$$
Here $D$ is half the LITA base side. With $t=D-2$, $h=(t+1)/(t+2)$, form $X=x+hz$ and $V=v+hz$. The two cyclic triples use these wires and a shared origin in their first factors. The four remaining factors before scaling have the form
$$
 m\pm(x-v)\pm\big[x+v+(X+V)/h\big],\qquad
 m=3g+\frac{2t^2+t+1}{3(t+2)}z .
$$
The bracket expands to $(1+1/h)(x+v)+2z$. Form the two inner signs once each, then apply the two outer signs. The [coefficient check](center_origin.py) gives the full two triples and the output weights. It compares every factor with the [pinned source](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py) on independent formal entries and margins for all 28 bases, including the adjoint through the four existing wires.

The reference charges 78 additions and 96 scales. Each new slot costs 20 additions and nine scales with ten extra scales in the first slot. This is $3(20+9)+10=97$ operations, saving 77. The transpose adjustment is unchanged. For one standalone outer LITA base with $b$ transported binary factors and point side $v$ the saving is $77w4^bv^2$. The children may still use paths. The [small-order check](center_cover.py) adds just this option to each core or tile before minimizing the same border. It covers all integers through 496. At real order 256, $b=0$ and $v=8$ save 4,928, taking 20,352,704 to 20,347,776. At 495 the winning border keeps the core of side 494 with unit tiles. It saves 13,013 operations.

The final ties through 496 are 227 real and 147 complex. From the next integer through 496 the savings are at least 88,897 and 1,402,865 parts per billion respectively. This completes the smaller interval needed by the uniform theorem. It also shows exactly where the improvement depends on the extra center calculation.

## Bounds at intermediate integers

The [finite check](grid_reuse.py) computes both core tables through 65,536 and minimizes both border prices exactly through 1,024 on the claimed ranges. For larger $n$ write $f,z$ for the exterior reference and revised core prices. Retain the optimizing reference border. Its core has side $\lceil7n/8\rceil\le s\le n$. Every tile can keep its previous price. Since $G(n)\le f(n)$, the fraction saved is at least
$$
 \min_{\lceil7n/8\rceil\le s\le n}(f(s)-z(s))/f(n).
$$
A sliding minimum checks every interval. The table gives cumulative lower bounds rounded down, including the smaller interval supplied by the center check. The bound at an endpoint is generally smaller than the saving at that particular order.

| Through order | From 228 real | From 148 complex |
|---:|---:|---:|
| 1,024 | 0.0088897% | 0.1402865% |
| 2,048 | 0.0088897% | 0.0265920% |
| 4,096 | 0.0088897% | 0.0144493% |
| 8,192 | 0.0088897% | 0.0082224% |
| 16,384 | 0.0014528% | 0.0009631% |
| 32,768 | 0.0008194% | 0.0005245% |
| 65,536 | 0.0003976% | 0.0002708% |

## Reproduction

Use standard-library Python 3.11 or later from this directory. Set `LITA_SOURCE` to the local copy of the linked, hash-checked generator. The three map checks exercise the address identities, cut rules, signatures and literal contractions. The transfer check covers the rectangular induction and all catalog records. The last two checks regenerate price tables from the recurrences. The final command checks the saved table byte for byte.

```sh
python3 -B -S cycle_alias.py
python3 -B -S grid_alias.py
python3 -B -S weighted_pivots.py
python3 -B -S grid_transfer.py
python3 -B -S center_origin.py --source "$LITA_SOURCE"
python3 -B -S center_cover.py
python3 -B -S grid_reuse.py
```

The argument uses the [standalone path bound](path-sharing.md#why-the-improvement-persists) with its own reproducible checks. The finite table and grid constants above do not require building a dense matrix at any of the reported large orders.
