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

## Direct verification

Run the [checker](cycle_eight.py) with standard-library Python.

~~~sh
python3 -B -S cycle_eight.py
~~~

It enumerates all $8^3$ mixed choices, verifies the four permutations and signs, and counts the projected sums. It separately evaluates the raw tensor on integer matrices, sharing each block transform and accumulating the transpose directly. At $t=2$ it tests all $8^6=262144$ coefficients. Four left entries at a time and all right entries are encoded by powers of a radix exceeding twice the coefficient bound $8^3R+1$. Equality of the resulting integers implies coefficientwise equality by reducing successively modulo the radix. At $t=3,4$ it checks every output of a dense integer product of order 18 and 32 respectively. The odd-length test clears the common denominator $(t+1)^6$. Removing the cancellation signs must fail the order-18 test.
