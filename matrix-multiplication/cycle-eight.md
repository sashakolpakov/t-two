# Eight block products on six cyclic torsors

The [comparison across orders](cycle-savings.md) measures the extra contribution of this cycle separately from other batching methods.

**One real matrix product of order 4,096 can be evaluated in 40,000,939,968 operations.** The [matched unbatched price](batch-only.md#identical-arithmetic-and-recursion-choices) is 42,310,023,936. This saves 5.46%. At 2,048 this construction saves 3.76% and at 1,536 it saves 0.17%. These counts include the linear maps. They give no execution time guarantee.

Each slot of classical two-by-two multiplication reads only four distinct blocks in its eight terms. We exploit that repetition by arranging eight additional contractions that cancel in four pairs. This permits each column of omissions to form the edges of $K_{2,4}$. Two partial sums then suffice at each point. The [earlier six-label construction](weighted-sections.md#a-single-product-with-two-surviving-cross-terms) had fewer point products but lacked these three simultaneous two-label covers.

## Ordered digit pairs

Use the trilinear form $\sum A_{ih}B_{hj}Z_{ij}$ with no conjugation. Slots $s=0,1,2$ denote $A,B,Z$. Give the row, contracted and column indices two blocks apiece. Encode their block bits by $c=(c_0,c_1,c_2)=(j_{\rm block},i_{\rm block},h_{\rm block})$. Slot $s$ ignores bit $s$. Set
$$
 \epsilon=(-1)^{c_0+c_1+c_2},\qquad
 x_s=\bigoplus_{r\ne s}c_r .
$$
Thus $x$ has even parity and $c\mapsto(\epsilon,x)$ is a bijection onto two orientations and four even words.

Use six labels $(g,b)$ with $g\in\mathbb Z/3$ and $b\in\mathbb F_2$. For each $c$ put
$$
 U_s=(s,x_s),\qquad V_s=(s+\epsilon,1-x_{s+\epsilon}).
$$
The omission list $O_s(c)$ is $(U_s,V_s)$ in positive orientation and $(V_s,U_s)$ in negative orientation. Its order fixes which digit goes first. These lists partition the labels. The active lists in the left, right and test slots are respectively
$$
 (O_1,O_2),\qquad (O_2,O_0),\qquad (O_1,O_0).
$$
Thus $O_1$ indexes rows, $O_2$ the contracted dimension and $O_0$ columns. Each slot has one omission in its own pair of labels and one outside. For a fixed orientation the two bits specifying those endpoints range independently over four possibilities. Reversing orientation gives the other four edges of $K_{2,4}$.

For negative orientation multiply the left and right leaves by $(-1)^{x_1}$ and leave the test alone. All positive-orientation signs are positive. Each diagonal has sign one.

## Sections and cancellation

On every label take the same [weighted sections](weighted-sections.md#one-change-of-section) on a torsor of $t+2$ points. Choose origins identifying all six copies with $0,\ldots,t+1$. For even $t$ use $w_y=(-1)^y$, for odd $t$ use $w=(-(t+1),1,\ldots,1)$. Both have total weight zero. When slots $r<h$ are active, enumerate the points outside $\{r,h\}$ in increasing order as $v_i$. Use the normalized maps
$$
 P_i=e_{v_i}-(w_{v_i}/w_h)e_h,\qquad D_i=e_{v_i}/w_{v_i}-e_r/w_r
$$
in slots $r,h$ respectively. The omitted factor is one. Both maps have weighted mean zero and their weighted pairing is $\delta_{ij}$. Thus a label omitted twice or three times kills a term in the trilinear expansion. A diagonal gives its ordinary block product. The remaining terms use a partition of the six labels.

For a partition the three foreign endpoints must visit the three label pairs once each. The only derangements of three objects are the two cycles. Thus all selected leaves have the same orientation $\epsilon$. Write $a_s$ for the chosen own endpoint bit of slot $s$. Its selected row must have $x_s=a_s$ and $x_{s+\epsilon}=a_{s+\epsilon}$, so that the foreign endpoint is complementary. Even parity determines its third bit. Even $a$ gives the diagonal. For odd $a$ the selected rows have
$$
 x^{(s)}=a\oplus e_{s-\epsilon},
$$
where $e_i$ is a bit vector. There are four such words and two orientations per word.

Fix an odd $a$. In slot $s$, switching orientations flips precisely bit $s$ of the selected row code. This preserves the input or test block read there. For the internal digits apply the **single permutation**
$$
 \sigma_a(g,b)=(g-1,b\oplus a_g\oplus a_{g-1}\oplus1)
$$
to every label in the positive term. For its row in slot $s$, write $x^+=a\oplus e_{s-1}$ and $x^-=a\oplus e_{s+1}$. In every list $h$,
$$
 \sigma_a(h,x^+_h)=(h-1,1-x^-_{h-1}),\qquad
 \sigma_a(h+1,1-x^+_{h+1})=(h,x^-_h).
$$
These are exactly the ordered negative lists. The partner slots, digit positions, weights and section maps match under this relabeling. The two unsigned contractions agree entry by entry. The two negative-orientation leaves in slots zero and one have opposite $x_1$ bits, so their signs multiply to $-1$. This cancels the paired contractions.

The argument allows ordinary matrix blocks in place of entries. The left and right operands always multiply in that order. In particular the point matrices may have formats $i\times j$ and $j\times k$ for a multiplication of format $(2t^2i,2t^2j,2t^2k)$.

## Arithmetic count

Let $D_s$ be the labels whose value is $s$. A slot survives if $D_s$ fits in an edge of its $K_{2,4}$. Keep points surviving in all three slots. Each label has three exceptional values and $z=t-1$ ordinary values. For each star of four leaves with a common own endpoint, sum only its live leaves at a projected address. The star omits that endpoint, so fill it once with an ordinary value for counting. This preserves the star and can only help all other slots. Add the two stars when both survive.

Enumerating $4^6$ patterns gives these coefficients in ascending powers of $z$.

| Quantity | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Retained points $R$ | 16 | 168 | 372 | 312 | 114 | 18 | 1 |
| Star and final sums per slot $H$ | 0 | 104 | 364 | 376 | 146 | 22 | 1 |
| Points using a nonunit weight for odd $t$, $W$ | 16 | 168 | 344 | 248 | 68 | 6 | 0 |

**Each slot needs only four block transforms.** In each ordered index position the omitted slot is fixed, which fixes the two active slots and hence the map. Different occurrences change the destination labels and the final sign. Transform each distinct block once. Each axis extends $t$ digits to $t+1$ supported values by $t-1$ additions and [at most one scaling](section-total.md#what-one-weighted-grid-costs) for odd lengths. The difference of fourth powers sums the fibre counts. The charge for each input is
$$
 L=H+4(t-1+(t\bmod2))((t+1)^4-t^4).
$$
The [transposition count](projected-grid.md#project-the-occupied-points-before-forming-sums) for the test gives $Z=L+R-4t^4+(t\bmod2)W$. All $4t^4$ test entries are required because the multiplication outputs span the full matrix space. Delete unused wires before transposing.

For $t=16$, $R=31{,}969{,}861$, $L=37{,}919{,}685$, $Z=69{,}627{,}402$. With point side eight the direct price is
$$
 960R+64(2L+Z)=40{,}000{,}939{,}968.
$$
At this digit length the earlier two-cross-term support used 31,967,560 points. This construction spends 2,301 extra point products to obtain the two-star maps.

## Moving the section zeros

At odd digit length, one coordinate in each label has weight $-(t+1)$. The preceding circuit pays up to one scaling at every retained point containing such a coordinate. A change of section moves these scalings to precomputed copies of the leaves. It reduces this part of the charge from order $t^5$ to order $t^4$. At real order 16,640 this is enough for a strict saving.

**Change of representatives.** Only on the two labels $(0,0),(0,1)$, interchange the prescribed zeros of the left and right slots. For an active factor $f$ in input slot $s$, replace it by $f-f(1-s)\mathbf1$. Keep omissions and test factors unchanged. Since the weights sum to zero, the new factor still has weighted mean zero. For any two mean-zero functions $f,g$ and any constants $a,b$,
$$
 \langle f-a\mathbf1,g-b\mathbf1\rangle_w=\langle f,g\rangle_w .
$$
This suffices for the full tensor. A term with a label omitted at least twice vanishes by the same mean-zero test as before. If any label has three active factors, some other label must have at least two omissions, since there are six omissions in total. All remaining terms use one weighted pair on each label, so their values agree individually with the original terms. In particular the mixed contractions still cancel. There is no requirement that the changed sections themselves commute with the permutations.

**Paying on leaves.** The zero tests now interchange values 0 and 1 on two labels. This bijection of physical addresses preserves the point count $R$ and projected addition count $H$. A label at value zero now forces an omission by the right slot if it is in group 0 and by the left slot otherwise. In both cases it belongs to a different group from the slot forced to omit it. Each omission edge has only one such foreign endpoint. At a retained point each input slot is therefore responsible for at most one nonunit factor.

If a slot is responsible for a factor, every live edge in that slot must contain the specified foreign endpoint. Each of its two stars has at most one surviving leaf. Use the copy of that leaf scaled by $-(t+1)$, paying the usual final addition if both are present. When the slot has no factor, keep the usual star sums. This accounts for the full product of point weights even when two slots each have a factor. No additional projected sums are needed.

**Charge.** Start with the original four transformed blocks per slot. Translating an axis uses at most $t$ subtractions per fibre. Of the $t+2$ values, one becomes zero and the old zero becomes a signed copy of the pivot. There are $(t+1)^3$ relevant fibres. The eight left leaves each use one affected axis. Four right leaves use one and four use two. Precompute a scaled copy of all eight left leaves. The right slot can be responsible for a weight only on group 0. A live right leaf there must omit that label, so only the four right leaves with an omission in group 0 need a scaled copy. If $L$ is the original input charge, the new three charges are
$$
 L'=L+8t(t+1)^3+8(t+1)^4,\qquad
 M'=L+12t(t+1)^3+4(t+1)^4,\qquad
 Z'=L+R-4t^4 .
$$
For $t=29$ this gives $(R,L',M',Z')=(868893104,983459820,983351820,1836779800)$. Use one [transported binary step](cycle-savings.md#transport-and-placement-inside-a-product) and point side five. Put $q=2t^2$. This covers side $2q\cdot5=16820$, with padding included. The full real bill is
$$
 7R\cdot225+25\big[4(L'+M'+Z')+12R+3q^2\big]
 =2{,}009{,}745{,}898{,}300 .
$$
The original circuit at these same parameters cost 2,022,285,631,100. The optimized unbatched reference at 16,640 costs 2,014,826,699,000. The change therefore saves **0.252171% against the reference**. The [checker](cycle_shift.py) enumerates all 4,096 exclusion patterns, verifies all 10,092 one-label pairings of the digit columns at $t=29$, and directly contracts dense integer examples at orders 18 and 50 using the translated sections and scaled leaves.

## Direct verification

Run the [checker](cycle_eight.py) with standard-library Python.

~~~sh
python3 -B -S cycle_eight.py
python3 -B -S cycle_shift.py
~~~

The first script enumerates all $8^3$ mixed choices, verifies the four permutations and signs, and counts the projected sums. It separately evaluates the raw tensor on integer matrices, sharing each block transform and accumulating the transpose directly. At $t=2$ it tests all $8^6=262144$ coefficients. Four left entries at a time and all right entries are encoded by powers of a radix exceeding twice the coefficient bound $8^3R+1$. Equality of the resulting integers implies coefficientwise equality by reducing successively modulo the radix. At $t=3,4$ it checks every output of a dense integer product of order 18 and 32 respectively. The odd-length test clears the common denominator $(t+1)^6$. Removing the cancellation signs must fail the order-18 test.
