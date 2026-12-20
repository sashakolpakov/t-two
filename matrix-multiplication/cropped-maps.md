# Translating an incomplete binary layer inside a LITA step

At real order 3,920, the [179-step control](double-lift.md#what-is-compared) charges 39,108,358,107 real operations. A side-40 LITA step between the external and internal maps of a restricted binary tensor gives **37,552,214,022** operations. It also lowers the variable product count by **2,234,513,232**. The total saving is 3.9791% at unit prices.

The change with the largest effect here is eliminating repeated linear forms after restriction. The choice of translation makes a smaller additional contribution. The first three rows hold the base, its paths and the binary depth fixed. All three omit the zero products.

| Real 3,920 | Arithmetic bill | Variable products |
|---|---:|---:|
| Full padded forward maps, shortened product list | 40,018,621,062 | 14,978,555,550 |
| Reuse restricted forms with all origins zero | 37,552,674,822 | 14,978,555,550 |
| Translate the middle index by 15 | 37,552,214,022 | 14,978,555,550 |
| Optimized control | 39,108,358,107 | 17,213,068,782 |

The last translation saves 460,800 linear operations. It is the common change on the two appearances of the middle index that permits those savings while preserving the contraction. In other examples the translation can also change the number of surviving products.

## The restriction

Let $G=(\mathbb Z/2)^j$ act by translation on the labels of one binary layer. Use their binary digits as addresses $0,\ldots,m-1$, where $m=2^j$. For a side $t=km+v$ use $k$ full layers and, if $v>0$, one further layer with $v$ labels. On the last layer of each of the row, middle and column indices choose a separate origin $s_i$. Retain
$$
 S_i=\{a\mathbin{\mathrm{xor}}s_i:0\le a<v\}.
$$
Use the same ordered set on both occurrences of an index. The program orders each set numerically. The slots use pairs (row, middle), (middle, column), (row, column).

This is a tensor restriction. Extend each matrix by zero in the omitted positions and restrict the test to the wanted output entries. Each of the three maps on indices is injective and the two copies agree. In the trilinear expansion exactly the original triples of actual indices survive. The coefficient of each remains one, so the result holds for arbitrary inputs. Matching the label of the shared index is essential.

Use the [binary formula](transported.md#give-both-sides-the-order-two-changes) on the $j$ bits. For each pair of layers and each slot there is a list of $7^j$ signed final linear forms. Record its nonzero positions as a bit set. For each triple of layers take the intersection of its three sets. Its cardinality is the number of products needed on that triple, since a nonzero simple tensor has three nonzero factors. Write $P$ for the sum of these cardinalities. Identical full layers count with their full multiplicities.

## Charging the linear maps

Process the external transformations in decreasing order of bit significance, then the internal transformations in the same order. Each new sum in a local stage is one of its outputs. For example the left slot goes from $(a,b,c,d)$ to $(a,b,d,s)$ with $s=c+d$, then to
$$
 (a,b,b-u,d,s,u,d-u),\qquad u=s-a .
$$
All stages operate on different fibres of a tensor product. Restricting the inputs preserves coefficients in $\{0,1,-1\}$ because the maps on each bit, including the composed map, have coefficients in this set. The checker represents a wire with coefficient vector $z$ by $\sum_i z_i4^i$. This is injective since the highest differing digit dominates all possible lower differences. Absolute values identify exactly a wire and its negative. Zero and signed copies incur no arithmetic charge. A distinct new wire costs one addition or subtraction on first use, and the indicated local order supplies its operands.

In each slot $s$ let $E_s$ be the charge for the external maps, $B_s$ the number of distinct nonzero outputs at their interface and $I_s$ the internal charge starting from the interface alone. Let $T_s$ count distinct nonzero final forms. All counts include copies on different pairs of layers. Denote the sums by $E,I,T$ and put $B=\max_s B_s$. For the two input slots and test let $\ell=(1,1,2)$ and use $H=\sum_s\ell_sB_s$, $J=\sum_s\ell_s T_s$.

When used alone the real binary circuit can keep every external intermediate. Let $F$ count the union of new forms in both stages, per slot and layer pair, excluding the raw inputs. With Cartesian complex data one can instead put the three-real conversion at the interface, paying one sum per input direction and two per test direction. The complete bills are
$$
 C_\mathbb R=F+2P-t^2,\qquad
 C_\mathbb C=2E+H+3I+6P-2t^2.
$$
The second uses $3P$ variable products. Transposing the test changes the number of additions by its output count minus its input count, by reversing the graph and summing at fan-outs. Removing unused gates only lowers the bill.

## Inserting an outer multiplication

Take one pinned or free LITA step of side $d$ with $r$ terms, linear price $a$ including its standalone transpose and $e$ [four-term paths](path-sharing.md). At $n=dt$ the matrix indices are pairs of an outer and a binary-layer index. For the test slot use trace order on the outer pair and ordinary output order on the inner pair. This is a wire permutation.

1. Do the external binary changes on each outer address, paying $d^2 E$.
2. At each distinct interface form, apply the outer map of that slot. External forms and outer maps act on different index sets and commute. If the three outer forward charges are $A_s$, their sum is $a-r+d^2$. The cost $\sum A_s B_s$ is at most $(a-r+d^2)B$.
3. Each path has one equal pair up to sign in each slot. The sign is constant across all interface forms, so the entire internal map is needed only $M=r-e$ times per slot. The pair can differ between slots. Reuse does not eliminate any of the $rP$ products. Charge $MI$ forward operations.
4. Transpose the assembled test once. Each signed parent use still contributes to the appropriate final product before transposition. The term count in this correction is $rP$ for real data or $3rP$ for complex data.

Put $L=d^2E+(a-r+d^2)B$. The resulting upper bills are
$$
\begin{aligned}
 C_\mathbb R &= L+MI+2rP-n^2,\\
 C_\mathbb C &=2(L+MI)+6rP-2n^2\\
 &\quad+\min\{M(I+H),\,MJ,\,MT+9n^2\}.
\end{aligned}
$$
The first complex choice puts the three-real conversion after the outer maps, so that the internal circuit runs three times. The second does the conversion after the internal maps. The third uses [Eisenstein coordinates](eisenstein.md) with the full Cartesian entry and exit price. It needs one sum per distinct final form in each slot. All three charge the same products. No internal reuse of wires from before the outer map is credited.

In the opening example $d=40,t=98,j=4$ with six full layers and two labels left. The [shorter free-origin maps](orbit-share.md) give $(r,a,e)=(26370,189093,1140)$. The translated charges are
$$
 (E,B,I,P)=(27939,9604,237321,568015).
$$
All three $B_s$ equal $98^2$. At zero shift $E=28227$ with the other three values unchanged. The full-map upper bill instead uses $E=3\cdot112^2$, $B=112^2$ and $I=3(7^4-4^4)7^2$.

## Finite comparison

Use the same border, padding and arithmetic conventions as the [finite-price comparison](finite-prices.md). The [order checker](practical_orders.py) considers $2^j<t\le256$ with an incomplete last layer. For $j=1,2,3$ it tests every origin triple. At depth four it tests the Cartesian cube of $\{0,5,10,15\}$. At depth five it tests only zero. For each $t,j$ discard an outer option only if another has no greater values of $E,B,H,I,J,T,P$. All these coefficients in the cost formulas are nonnegative. Try all 28 pinned bases and all 28 free bases through total order 4,096. A minimum over the tested choices is an upper bound for unrestricted circuits.

In [the complete bills](practical-orders.tsv), a shift entry gives the depth and three offsets. A lift entry also gives the zero-based row number of the revised square menu first, then for complex data a final code 0, 1 or 2 in the order of the minimum above. A pad entry prefixes the charged side. The table records every integer order through 4,096 in both fields.

Run the checks with the standard library.

~~~sh
python3 -B -S cropped_maps.py
python3 -B -S practical_orders.py
~~~

The [map checker](cropped_maps.py) verifies each binary factor on coordinate inputs, compares unshifted counts with the previous support recurrence and tests dense integer Cartesian trilinear contractions through depth five. It also runs an exact rational order-30 trace contraction with the free order-ten maps between the two stages and 18,200 products. The order checker verifies the table and its minima. These tests support the algebraic proof. The numbers are arithmetic charges and give no timing or stability guarantee.
