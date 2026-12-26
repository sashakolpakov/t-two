# When do two sparse factors admit seven-product substitutions?

The decisive feature is overlap. Two inner indices must have at least two common input rows and two common output columns. This condition can hold throughout a sparse product, even when the output is sparse too. It can also fail everywhere at the same input density.

Assume independent entries in each allowed block of $A$ and $B$, arbitrary support patterns and the full product $C=AB$. Count each scalar addition, subtraction and multiplication once. Copies and signs are free. All identities use exact arithmetic.

## A certificate from the two supports

At block side $k$, write $I_h$ for the rows present in column $h$ of $A$ and $J_h$ for the columns present in row $h$ of $B$. Each $h$ contributes one path $(i,h,j)$ to every destination in $R_h=I_h\times J_h$. The path count $N$ and number $d$ of structurally reachable output blocks are

$$
N=\sum_h |I_h|\,|J_h|,\qquad d=\left|\bigcup_h R_h\right|.
$$

For an inner pair $e=\{h,g\}$ put $p_e=|I_h\cap I_g|$ and $q_e=|J_h\cap J_g|$. Any two common rows and two common columns give a **cube** of eight paths. Pair the common rows disjointly, do the same for the columns and cross the two lists. For any matching $F$ of inner indices this constructs

$$
m_0=\sum_{e\in F}\left\lfloor p_e/2\right\rfloor\left\lfloor q_e/2\right\rfloor
$$

path-disjoint cubes. Within one pair the rectangles share no cell. Across pairs the inner indices differ. Repeated reads and common destinations are allowed.

### The exact capacity of one pair

For common dimensions $p,q$ the largest number of disjoint rectangles of size two by two is

$$
W(p,q)=
\left\lfloor\frac{\min\{p\lfloor q/2\rfloor,q\lfloor p/2\rfloor\}}{2}\right\rfloor .
$$

Each row participates in at most $\lfloor q/2\rfloor$ rectangles and each rectangle uses two rows. Counting columns gives the other bound. The grid above attains the minimum if either dimension is even.

When both are odd, the upper bound exceeds the grid count by $t=\lfloor(\min(p,q)-1)/4\rfloor$. Reserve one row and one column as pivots. From the remaining rows and columns take $t$ groups of four on each side, pairing the groups in order. Each paired group together with the pivots gives a five by five square. Inside it label rows and columns modulo five, with pivot row $0$ and pivot column $3$. Use the five rectangles

$$
\{s,s+1\}\times\{s,s+2\},\qquad s=0,1,2,3,4.
$$

Row $i$ uses four distinct columns $i-1,i,i+1,i+2$. Thus each square avoids the pivot cell, the only possible intersection between squares. Tile the nonpivot grid by row and column pairs respecting the groups, omitting the four rectangles in each selected four by four group. Five replace four each time, attaining $W$.

Hence $\sum_{e\in F}W(p_e,q_e)$ is exact for a fixed matching if arbitrary rectangles are allowed. Let $M$ be the maximum over all path-disjoint cubes, even when an inner index has several partners. Then

$$
\max_F\sum_{e\in F}W(p_e,q_e)
\ \le M\le\
\left\lfloor\frac12\sum_h W(|I_h|,|J_h|)\right\rfloor
\ \le\lfloor N/8\rfloor .
$$

Indeed the cubes through $h$ use disjoint rectangles of $R_h$, and each cube is counted twice. These bounds concern independent substitutions only. The [tridiagonal and nested masks](../structured-cubes.md) admit additional arguments for global optimality.

## Arithmetic for independent cubes

For clarity, take the two inputs of one cube in row-major order as $(x,y,z,w)$ and $(u,v,s,t)$. The seven signed products are

$$
\begin{aligned}
P_1&=(x+w)(u+t), & P_2&=(z+w)u, & P_3&=x(v-t),\\
P_4&=w(s-u), & P_5&=(x+y)t, & P_6&=(z-x)(u+v),\\
P_7&=(y-w)(s+t).
\end{aligned}
$$

Expansion gives the four outputs in row-major order as

$$
(P_1+P_4-P_5+P_7,\ P_3+P_5,\ P_2+P_4,\ P_1-P_2+P_3+P_6).
$$

Using $m$ cubes leaves $N-m$ block products. Forming inputs separately costs ten additions per cube. Twelve output contributions replace eight, and each nonempty destination saves one addition by taking its first term directly. Thus the block addition count is $N-d+14m$. With classical dot products each block product costs $k^2(2k-1)$ scalar operations, so

$$
C_{\rm paths}=k^2(2kN-d),\qquad
C_{\rm independent}=C_{\rm paths}-m k^2(2k-15).
$$

At $k\ge8$, even the grid alone certifies savings of $m_0 k^2(2k-15)$. Smaller tiles can still benefit from reuse.

This extends the mask argument in [*Choosing which blocks to multiply*](../../../manuscript/harmonic.tex) to two arbitrary supports. Its tradeoff proposition assigns the signed formulas $\Phi=N+24m$ and the equilateral formulas $\Phi=N+128m/9$. Here $\Phi$ sums the products of squared Euclidean norms of the three coefficient vectors at each gate. The scalar counts above use the signed formulas. The coefficient score alone gives no deterministic rounding guarantee.

## Sharing transforms in block sparse row storage

Suppose each stored block is a full square of side $2k$. Let $a,b$ count the participating blocks in the two inputs, $T$ the supported block paths and $D$ the reachable output blocks at this scale. Each path is a whole cube of side-$k$ tiles. Thus $N=8T$, $d=4D$ and $m=T$ attains the upper bound.

**Shared transform cost.** Form the seven left and right input tiles once per participating block. At each destination accumulate each of the seven products over all its inner indices, then apply the four output formulas once. Linearity of those formulas permits this interchange. The exact costs are

$$
\begin{aligned}
C_{\rm paths}&=16Tk^3-4Dk^2,\\
C_{\rm shared}&=14Tk^3+[5(a+b)+D]k^2,\\
C_{\rm paths}-C_{\rm shared}&=k^2[2Tk-5(a+b+D)].
\end{aligned}
$$

The first line counts $T$ classical products of side $2k$ and $T-D$ block sums. In the second line, the products cost $7Tk^2(2k-1)$. In units of tile additions, the input transforms cost $5(a+b)$, accumulation costs $7(T-D)$ and recovery costs $8D$. Relative to independent cubes the reduction is $5(3T-a-b-D)k^2$, nonnegative since $a,b,D\le T$. These counts assume the first term of each sum needs no addition to zero.

### A connected example with sparse output

Use $q\ge3$ groups cyclically. Allow $h-i\in\{0,1\}$ in $A$ and $j-h\in\{0,1\}$ in $B$ modulo $q$. Independent permutations of the row, inner and column labels preserve the counts, with the same inner permutation in both inputs. Each row reaches offsets $0,1,2$ with multiplicities $1,2,1$. Consequently

$$
a=b=2q,\quad T=4q,\quad D=3q.
$$

The inputs each have density $2/q$ and the output has structural density $3/q$. The $32q$ classical tile products become $28q$. Sharing saves $qk^2(8k-35)$ scalar operations against paths, a fraction $(8k-35)/(64k-12)$, positive from $k=5$. At fixed $k$ the costs both grow linearly in $q$.

## An unstructured control and the bounded-degree limit

At the finer tile scale the cycle has $n=2q$ and four tiles per row in each input. As a control, independently choose a uniform $r$-element subset of $n$ columns for each row of each input. Setting $r=4$ matches the cycle's row degrees. For any fixed $r$ we have $N=nr^2$ and $d\le nr^2$, so both inputs and the output remain sparse.

Fix two rows, two inner indices and two columns. Each of four independent rows must contain a specified pair, an event of probability $\binom{r}{2}/\binom{n}{2}$ per row. Summing over all choices, the expected number of candidate cubes is

$$
\binom{n}{2}^{3}\left(\frac{\binom{r}{2}}{\binom{n}{2}}\right)^4
=\frac{\binom{r}{2}^{4}}{\binom{n}{2}}=O(n^{-2}).
$$

This also bounds the probability of even one cube. At $n=8192$ and $r=6$, the [scalar sparse control](csr_control.py) therefore has probability below $0.00151$ of admitting a cube per draw. Permuting intact dense blocks would preserve their internal cubes.

If **all** row and column degrees of both supports are bounded by a constant, the certificate can also be built in linear work for $n$ indices per axis. Enumerate inner pairs incident to each row of $A$ and each column of $B$. There are $O(n)$ such occurrences. Two stable counting sorts on the integer endpoints group them by pair and recover both intersections. Bucket the positive weights $W$ by their bounded integer values and greedily take disjoint pairs in descending order. This gives at least half the maximum matching weight, since each choice excludes at most two edges of an optimal matching, each of no greater weight. The guarantee compares matchings. A packing that reuses an inner index with distinct partners may admit additional cubes.

## A limit on every exact bilinear algorithm for the random scalar model

The absence of a cube only rules out one substitution. There is a stronger obstruction when entries are independent **scalars**, the supports are fixed and all reachable outputs are requested.

Let $R$ be the bilinear rank of this sparse product, $N$ the number of scalar paths, and $d$ the number of distinct reachable scalar outputs. Then

$$
d\le R\le N.
$$

Indeed each reachable output is a nonempty sum of coordinate monomials $A_{ih} B_{hj}$. Different outputs involve disjoint sets of monomials, so these $d$ bilinear forms are linearly independent. An algorithm with $R$ products expresses them all in the span of those $R$ products. This is the output flattening bound. Computing the paths separately gives the upper bound. In particular a product with no collisions has rank exactly $N$.

For the independent row-uniform model above, the expected number of reachable entries is

$$
\mathbb E d=n^2\big[1-(1-r/n)^r\big].
$$

Given the $r$ inner neighbors of a fixed row, each of the corresponding independent rows of $B$ misses a particular column with probability $1-r/n$. Equivalently, an output reached $s$ times contributes $s-1\le\binom{s}{2}$ to the excess paths. Each pair of contributing rows of $B$ has expected intersection $r^2/n$. Summing over the $n\binom r2$ pairs gives

$$
0\le\mathbb E\frac{N-R}{N}
\le\mathbb E\frac{N-d}{N}\le\frac{\binom{r}{2}}{n}.
$$

Thus for $r=o(\sqrt n)$ the possible fractional saving in bilinear products goes to zero in expectation and in probability, by Markov's inequality. In the two observed CSR supports the bound $(N-d)/N$ is 523/294912 and 540/294912, respectively. This bound alone allows up to 0.184% savings. The [collision argument below](#a-sharper-obstruction-for-the-two-measured-scalar-supports) reduces the limit to zero for both masks. This statement concerns independent data over a field. It places no comparable limit on savings from better storage, indexing or scheduling.

The contrast also holds at **matched scalar degrees**. Fix a block half-width $k\ge5$ and let $n=2kq$ grow in the connected example. Each row of either input contains $r=4k$ scalar entries. The shared circuit removes one eighth of the classical multiplications at every $q$ and saves a positive fraction of all operations. Independently randomizing the scalar supports at that same row degree makes the expected possible fractional product saving tend to zero. The total density alone cannot predict which regime applies.

## Transferring the dense D2 versus HS2 comparison

The same reuse argument applies to any fixed bilinear block formula. Suppose each nonzero block has side $L=su$. Let a formula of outer size $s$ have $R$ products and map costs $\alpha,\beta,\gamma$ per position for the left input, right input and output. Assume the linear forms can be stored and reused for every participating block. In exact arithmetic the shared schedule costs

$$
C=2RTu^3+(\alpha a+\beta b+(\gamma-R)D)u^2 .
$$

Indeed we can accumulate the $R$ products for each destination before applying the output map, since that map is linear. Products and their accumulation cost $RTu^2(2u-1)+R(T-D)u^2$. The three remaining charges are incurred per distinct participating input block or reachable output block. This formula makes no restriction on the support beyond the block structure. A different memory budget can force recomputation.

For $L$ divisible by 80, take the two fixed outer formulas of Proposition 25 in the [manuscript](../../../manuscript/harmonic.pdf#page=63). The [counter](check_sparse.py) reads all four archived CUDA plans and separates the costs of the two input maps. The split HS2 strips together give one full product per gate, with the right input prepared once.

| Formula | $s$ | $R$ | $\alpha$ | $\beta$ | $\gamma$ |
|---|---:|---:|---:|---:|---:|
| D2 | 20 | 3,990 | 11,309 | 10,856 | 11,946 |
| HS2 | 8 | 343 | 465 | 465 | 744 |

Substitution gives

$$
C_{\rm HS2}-C_{\rm D2}
=\frac{L^2}{6400}\big(2191TL-134444a-127196b-87196D\big).
$$

Since $a,b,D\le T$, this is at least $TL^2(2191L-348836)/6400$. Thus for **every** pair of block supports with at least one path, D2 has strictly smaller arithmetic cost at every compatible block side $L\ge160$. One isolated path gives the dense comparison exactly. For the connected cycle the bracket reduces to $q(8764L-784868)$. This is a circuit count with classical leaves. The sparse GPU trials in this directory measure the smaller seven-product formula against direct sparse paths. They do not measure sparse D2 or HS2.

## A sharper obstruction for the two measured scalar supports

For both irregular scalar supports, **the exact bilinear rank equals the number of paths**. The same conclusion holds for the outer cycle when each block counts as an indivisible operand. The result allows arbitrary linear combinations before and after the products. The key is to eliminate entire inner-index blocks after eliminating the singleton outputs.

### A criterion using collisions

Let $N$ count paths and $d$ count reachable outputs. A singleton output has just one path. All other outputs are collisions. Let $s$ count singletons. For each inner index $h$ let $E_h$ be the collision outputs reached through it, and put $c_h=|E_h|$. Write $U=\{h:c_h\ge3\}$. Then

$$
 R \ \ge\ s+\sum_{h:\ c_h\le2} c_h+
 \left|\bigcup_{h\in U}E_h\right|.
$$

Since $N=s+\sum_h c_h$, disjointness of the $E_h$ **among the surviving indices in $U$ only** suffices for $R=N$.

**Proof.** In the coefficient tensor, the row coordinates $A_{ih}$ and column coordinates $B_{hj}$ split the two input spaces into corresponding blocks indexed by $h$. The entry at that pair of coordinates is the output basis vector $e_{ij}$. Pairs with different inner indices give zero.

1. Every reachable output has a nonempty set of monomials disjoint from those of every other output. The output vectors in any rank decomposition therefore span the reachable output space. Choose $s$ of them whose projections onto singleton coordinates form a basis. Project the output space onto the collision coordinates along those chosen vectors. This kills at least $s$ terms and fixes every collision basis vector. Only the entries at former singleton positions can change. The blocks indexed by $h$ remain separate.
2. Consider a remaining block with $c_h=1$ or $2$. Its output flattening has rank at least $c_h$, because the entries at the retained positions are distinct basis vectors. At least one input flattening has rank at least $c_h$. For one position this follows from nonvanishing. For two, input ranks of one on both sides would force the tensor into a product of two lines and the output space, giving output rank at most one.
3. On that input side choose $c_h$ surviving rank-one terms whose factors project independently onto the local block. Such factors exist because the local flattening image lies in the span of the projected factors. Project along the chosen factors onto a complement containing all other input blocks. This kills those terms and fixes the other blocks. Discard the entire $h$ block on the opposite input side. All changes to the $h$ block then vanish, even if the first projection mixed input coordinates. Repeat for each such index. Discard blocks with $c_h=0$ without charging anything.
4. The remaining output flattening has rank at least the number of distinct surviving collision basis vectors. Adding this to the terms already killed proves the bound. Direct evaluation gives $R\le N$.

For exact separated bilinear circuits using binary additions or subtractions, rank $N$ also implies optimal arithmetic cost $2N-d$. Prune unused gates. If $r$ product gates remain, start their output circuit with $r$ separate components. Each binary addition joins at most two components. Copies, signs and unary scalings join none. Every remaining component reaches an output, so at most $d$ components remain. At least $r-d$ output additions are necessary, giving cost at least $2r-d\ge 2N-d$. Direct paths attain this with no input additions.

### The two measured CSR supports

The [certificate](rank_certificate.py) regenerates both masks, verifies them against the original records, and counts the collision cells. The two residual sets for seed 81413 use different output coordinates even though some cells share column labels.

| Seed | Singletons $s$ | $c_h=1$ | $c_h=2$ | $c_h=3$ | Distinct surviving cells | Rank | Minimum arithmetic |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 81411 | 293,866 | 911 | 66 | 1 | 3 | 294,912 | 295,435 |
| 81413 | 293,833 | 947 | 63 | 2 | 6 | 294,912 | 295,452 |

No index has more than three collision outputs. These equalities assume independent input values and every reachable output requested. They concern two specific masks. The [measured reuse of CSR metadata](diagnostics.md#reusing-irregular-scalar-csr-supports) can save elapsed time with exactly the same products.

### The permuted block cycle

For $q\ge3$ each row reaches offsets $0,1,2$ modulo $q$. The outer offsets give $2q$ singletons. Each of the $q$ inner indices touches two distinct middle-band outputs. Thus $R=2q+2q=4q$, including the $q=16$ case with exactly **64** whole-block products. Any formula using scalar linear combinations of whole blocks and ordinary block products specializes to this scalar tensor by substituting scalar multiples of the identity. The lower bound does not extend to programs that split or mix entries within the blocks. The [signed and D2 counts](depths.md) exploit precisely this freedom.

If $q=2$, the two outer offsets coincide and the singleton argument fails. A full two-by-two product admits seven products. The checker includes this counterexample to an unrestricted interpretation.

## The degree-two criterion

Suppose all row and column degrees of both input masks are at most two, every allowed value is independent, and all reachable outputs are requested. The exact bilinear rank equals the path count **if and only if there is no full two-by-two-by-two box**.

Each inner index $h$ covers a rectangle of at most two rows by two columns. Any collision in it uses one other inner index. Two such collisions in the same row have the same partner because that row of the left input has degree at most two. The same holds for two collisions in one column by the right input's column degree. Three cells in a two-by-two rectangle connect all four row and column labels, so the fourth must collide through the same partner. This gives a full box. Without any box every $c_h\le2$ and the substitution bound gives equality with the path count. With a box, seven products replace eight.

### Identical degrees and collision counts, different ranks

Represent each row of $A$ and each column of $B$ by an unordered pair of inner labels. For $q\ge6$, the following two choices have exactly two entries per row and column in both inputs.

* Give both lists the edges of the same $q$-cycle. There are $4q$ paths, $2q$ singletons and $q$ double outputs. No box is present. The rank is $4q$.
* In both lists use the edge $\{0,1\}$ twice. Complete the first list with the cycle $2,3,\ldots,q-1$ and the second with $3,2,4,\ldots,q-1$. The cycles share $q-4$ edges. The repeated edge contributes four double outputs. The multiplicity counts are unchanged. Elimination charges $4q-8$ terms and leaves a single ordinary order-two tensor intact. Its real rank is seven by the lower bound cited in [the paper](../../../manuscript/harmonic.pdf). The total rank is $4q-1$.

At $q=16$ both support pairs have 64 paths and 48 outputs. Their ranks are 64 and 63. This is a product count, and at scalar width one the additions of Strassen's formula outweigh the product saved. No direct-sum rank assumption is needed.

The [degree-two check](degree_two.py) enumerates all 70,485 valid support pairs of square orders one through three, expands the signed formulas where a box occurs and checks both examples at each order six through 32.
