# Grouping the input forms saves arithmetic at every order above 32

**Theorem.** For any integer $n>32$ choose the unique $m$ with $32^m<n\le32^{m+1}$ and set $k=\lceil n/32^m\rceil$. Use $m$ levels of the pinned [LITA-32 maps](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md) followed by the paired scalar leaves in [the matched experiment](matched.md). Group leaves by a common input and interpolate the translated corrections as described below. The resulting schedule saves **more than one real operation in 2,000** against evaluating all leaves independently. This uniform lower bound includes linear maps, balancing and recovery. The bounds at the practical orders we tested are larger.

| Order | Leaf width | Independent real operations, upper bound | Real operations removed, lower bound | Fraction removed, rounded down |
|---:|---:|---:|---:|---:|
| 2,048 | 2 | 61,645,452,832 | 394,363,320 | 0.639% |
| 3,072 | 3 | 157,703,610,672 | 928,236,612 | 0.588% |
| 4,096 | 4 | 313,337,848,128 | 1,686,570,992 | 0.538% |

Both schedules do the same unpruned work on matrices padded to $32^m k$ and use identical orientations and balancing factors. Where the padding is excessive, the [refinement below](#limiting-padding-at-practical-orders) preserves the same guarantee while limiting the increase in side length to **6.25% for every order from 512 up**. The theorem concerns an explicit pair of schedules. It gives no guarantee against the fastest choice of blocking, a library GEMM or a different decomposition.

We use ordinary complex arithmetic. A complex product costs six real operations, a sum or difference costs two, and multiplication by a fixed real constant costs at most two. Signs can be folded into coefficients. Scales and their squares are fixed by the tables before any input arrives. Memory references, indexing and scheduling are outside this model. The [GPU implementation](matched.md) used compensated arithmetic and a separate correction pass. **The grouped schedule has no measured time.**

## Schedule and counting argument

Write $R=14180$, $D=R^m$ and $h=\binom k2$. In each tuple of components from the [incidence graph](retained-advantage.md#minimum-number-of-endpoints-at-every-depth) choose the smaller side, breaking ties to the right. Orient multiplication by $(XY)=(Y^{\mathsf T}X^{\mathsf T})^{\mathsf T}$ if necessary so the selected endpoint supplies the second operand. Let $C_m$ be the number of distinct selected lines, $B_m$ the number of correction sets required after the [trace translations](retained-advantage.md#a-common-trace-direction-in-the-last-nine-terms), and
$$
S=D-C_m,\qquad q=C_m-B_m.
$$

1. Form the selected input once per line. The [exact table check](matched_tables.py) gives ratios $\pm1$ on a common line. They remain signs under tensor products. Fold each member's sign into its own reciprocal balancing factor. Its other operand is formed normally. Each of the $S$ skipped final forms has at least two entries in its sparse row. Thus we save at least $2Sk^2$ real operations in additions alone.
2. A singleton group outside all trace positions can use its own scaled corrections. For all other groups compute the $h$ pure products on the unscaled representative, except for the missing values. Reconstruct each missing value once before its first use. Apply the squared balance factor once per correction per consuming leaf. This costs at most $2rh$ operations if $r$ leaves use such groups.
3. At any of the ten final isolated positions of one tensor coordinate, the remaining coordinates determine the orientation. Thus the seven sources of the trace relation use the same side as the missing term. Fill one coordinate at a time. For a tuple with several missing coordinates use the values filled at previous steps. There are exactly $qh$ reconstructed values. The [interpolation formula](matched.metal) uses six complex sums or differences and at most three real rescalings per value, hence at most 18 real operations.

Writing $\Delta$ for independent cost minus grouped cost, the $S+q$ saved sets of $h$ products give
$$
\Delta\ge 2Sk^2+h\left[6(S+q)-2r-18q\right].
$$

## Bounding the reconstruction cost at every depth

Either side has $L=13463$ distinct lines. Choosing a side for the whole tuple gives $C_m\le L^m$. Choosing according to the first component alone gives $C_m\le13224L^{m-1}$, since at the first level the smaller sides sum to 13,224. Therefore
$$
S\ge R^m-L^m\ge717mL^{m-1},\qquad S/D\ge956/R.
$$

At most $2S$ leaves belong to groups of size at least two, since a group of size $a\ge2$ has $a\le2(a-1)$. At any one fixed isolated position the group count is $C_{m-1}$, with $C_0=1$. The last ten positions cover the trace supports, and only one position can be the missing term. A union bound over coordinates gives
$$
r\le2S+10mL^{m-1},\qquad q\le mL^{m-1}.
$$
Substituting gives $\Delta\ge S(2k^2+bh)$, with $b=2-32/717$. This bound pays even for a separate rescaling at every special consumer.

## Charging the entire independent circuit

The two inputs together with output reconstruction have $T=175713$ sparse entries per level. This counts the lift and adjustment twice for the inputs and once transposed for the output, plus the three final tables. Each entry takes at most four real operations. Their contributions across the levels sum to at most
$$
4Tk^2\sum_{j=0}^{m-1}R^j1024^{m-1-j}\le \frac{4T}{R-1024}Dk^2.
$$
Per leaf allow $4k^2$ for both input scales and $8k^2$ for the final product and sum at each output. For each unordered pair allow six for its pure product. Within each row that pair uses one product and seven sums or differences, costing 20. Hence the independent total $F$ satisfies
$$
F\le D\left[Ak^2+(20k+6)h\right],\qquad A=12+\frac{4T}{R-1024}.
$$

Put $x=k^2/h=2k/(k-1)\ge64/31$ since $2\le k\le32$. The function $(2x+b)/(Ax+646)$ increases because $1292>Ab$. Consequently
$$
\frac{\Delta}{F}\ge\frac{956}{R}\frac{2x+b}{Ax+646}
\ge\frac{222398891}{423470268615}>\frac{1}{2000}.
$$

For the table at depth two the exact counts are $S=26083982$, $q=26447$, $r=50813836$. The skipped row widths sum to 68,559,540. Replacing $2Sk^2$ by $2(68559540-S)k^2$ counts every saved row addition after its first term. The resulting lower bound is $84951116k^2+54558856h$. Use the finite two-level sum in the denominator. [The checker](traffic.py) recomputes the sparse widths, the depth-two counts and the uniform bound over all 31 possible leaf widths.

**Which part helps?** The dominant saving in the table comes from reusing repeated linear forms. Isolate the effect of a trace relation by keeping the same unscaled correction slots and comparing each recovered value to direct evaluation. The six complex sums alone cost 12 real operations. Direct evaluation costs six. Thus trace interpolation reduces the multiplication count while increasing ordinary arithmetic by at least $6qh$ in this comparison. At 4,096 this is at least 952,092 extra real operations. The [separate whole-tile construction](whole-tiles.md) isolates a case where elliptic interpolation itself saves both products and additions.

## Limiting padding at practical orders

Keep the original schedule if it expands the order by at most $1/16$. Otherwise, for $n\ge512$, let $s$ be the smallest power of two with $32s\ge n$. The case $n=512$ already needs no padding. Thus $s\ge32$ in the fallback case, $16s<n\le32s$, and the unique representation $s=2^j32^m$ has $m\ge1$ and $0\le j\le4$. Use $j$ outer Strassen levels followed by $m$ LITA-32 levels with $k=\lceil n/s\rceil$. Then $sk-n<s<n/16$. For example,

| Actual order | Original padded order | Revised padded order | Strassen levels | LITA-32 levels | Leaf width |
|---:|---:|---:|---:|---:|---:|
| 1,025 | 2,048 | 1,088 | 1 | 1 | 17 |
| 2,050 | 3,072 | 2,176 | 2 | 1 | 17 |
| 4,097 | 5,120 | 4,352 | 3 | 1 | 17 |
| 8,193 | 9,216 | 8,704 | 4 | 1 | 17 |

Each Strassen level uses seven products and 18 block additions or subtractions, five per input and eight for output assembly. The grouped schedule acts independently within each of the $7^j$ copies, so the savings multiply by $7^j$. The extra real operations for the outer maps are
$$
36\,1024^m k^2\sum_{i=0}^{j-1}7^i4^{j-1-i}
=12\,1024^m k^2(7^j-4^j).
$$
After division by $7^jDk^2$ the extra cost is bounded by $12\cdot1024/R$. Thus the same proof works with $A$ increased by $12\cdot1024/R$. The resulting fraction still exceeds $1/2000$. The guarantee applies to both schedules using the revised padding. It does not assume that decreasing padding always decreases total work.
