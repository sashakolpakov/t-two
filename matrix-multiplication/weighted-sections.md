# Three distinct zeros on a weighted grid

**For every integer order $n\ge 7{,}680$, one dense complex matrix product admits a bilinear algorithm using fewer than $0.99\,n^{\omega_L}$ multiplications**, where $\omega_L=\log_{32}14180$. The factor improves to $0.92$ from 16,384 and $0.80$ from 65,536. This also beats the fully charged recursive family defined [below](#which-recursions-does-this-beat). The proof covers gaps between convenient block sizes.

A [separate total-arithmetic proof](section-total.md) charges the linear maps and compares the weighted grid against earlier batches. The change of metric matters even at order 4,096.

Two comparisons answer different questions.

* The uniform bounds compare a complete construction with a recursive reference including rectangular formulas. They include gains from earlier work.
* To isolate the effect of changing sections, give both sides the earlier batches, the same block sizes and the same rectangular options. At order 4,096 the reduction is 1.540%. At 4,608 this search gives a tie. There is no uniform claim against the earlier batches.

Every count here charges one multiplication of an input-dependent linear form of $A$ by one of $B$. Addition, fixed scaling, data movement and memory are outside the count. These are upper bounds for exact arithmetic. They do not establish a minimum rank, a total-arithmetic saving or GPU throughput.

## One change of section

[Solomonik and Bläser, §5.4](https://arxiv.org/pdf/2610.26563v2#page=12) use padding and a weight of total mass zero to kill replicated coordinates. Our [two-exclusion grid](sparse-grid.md) gives different zeros to two partners when the third slot is always active. Here a quotient construction permits **three** distinct zeros even when every slot can omit a given label. The zero assigned to a slot stays fixed as its partner changes.

Let $T$ be a cyclic torsor of $t+2$ points. Choose one common origin and name the points $0,\ldots,t+1$. Set $m=t+1$ and take $w=(-m,1,\ldots,1)$. Write
$$
 \langle f,g\rangle_w=\sum_{x\in T}w_x f(x)g(x),\qquad
 H=\{f:\langle f,\mathbf 1\rangle_w=0\}.
$$
This is a bilinear pairing, with no complex conjugation. Since $\sum w_x=0$ and all weights are nonzero, the radical of the restriction to $H$ is exactly $\langle\mathbf 1\rangle$. The quotient has dimension $t$. Each class has a torsor of representatives under addition of constants. Prescribing value zero at a point selects a unique representative. Changing the representative preserves every pairing in $H$.

Number the slots $A,B,Z$ by $0,1,2$, where $Z$ is the output test matrix. On a given label in a given row, two slots $r<h$ are active. Let $v_a$ enumerate $T\setminus\{r,h\}$ in increasing order. Write $e_v$ for a point indicator. With common scale $\lambda=m$, use
$$
 P_a=e_{v_a}-\frac{w_{v_a}}{w_h}e_h,\qquad
 D_a=\frac{\lambda}{w_{v_a}}e_{v_a}-\frac{\lambda}{w_r}e_r.
$$
Use $P$ in slot $r$, $D$ in slot $h$, and the constant $\mathbf1$ for an omission. Both active maps have integer entries. The $P$ map has its only zero row at $r$, the $D$ map at $h$. Direct substitution gives
$$
 \sum w_xP_a(x)=\sum w_xD_a(x)=0,\qquad
 \langle P_a,D_b\rangle_w=\lambda\delta_{ab}.
$$
Indeed the two supports can meet only at the digit point. For **even $t$** take instead $w_x=(-1)^x$ and $\lambda=1$. The same formulas now need only signs, sums and copies, without a final division. This applies, for example, to the 24-row cores at 2,048, 4,096 and 16,384. It does not make their additions free in an implementation.

## Why the tensor contracts correctly

Use $3\ell$ labels, each with its own copy of $T$. A row partitions them into three sets $U,V,W$ of size $\ell$, omitted in $A,B,Z$ respectively. Its ordered index groups are $(V,W)$ for $A$, $(W,U)$ for $B$, and $(V,U)$ for $Z$. Thus the diagonal trilinear form is $\sum_{i,k,j} A_{ik}B_{kj}Z_{ij}$ on matrices of order $q=t^\ell$. Use consistent digit orders for the two occurrences of each index.

Apply the corresponding tensor product of the one-label maps to each matrix. Add the encoded rows separately in each slot. Multiply the three sums at each point and sum using the product of the label weights. Expand by the three row choices.

* A label omitted three times contributes $\sum w_x=0$.
* A label omitted twice contributes the weighted mean of a single active map, also zero.
* Otherwise the three omissions partition the labels, since their sizes sum to $3\ell$. On a diagonal choice each label pairs the two maps of one row. The result is $\lambda^{3\ell}$ times the desired contraction.

The independent supports in [weighted_sections.py](weighted_sections.py) have no other partitions. The checker enumerates all triples. Dividing by $\lambda^{3\ell}$ and transposing the test map gives the outputs. Only the two input forms need to be multiplied at each retained point. The inputs may be arbitrary linear forms furnished by an outer tensor. No independence assumption on their values is needed.

With unequal digit lengths $t_j$, use the maps and weights separately on each label. The normalization becomes $\prod_j\lambda_j$. Each of the three index sizes is the product of the digit lengths in its group. A common permutation of slots just permutes the three omission families for counting purposes.

### A single product with two surviving cross terms

For $\ell=2$, split each index into two blocks of size $t^2$. The following eight rows compute **one** product of order $2t^2$. The code $c+2b+4k$ selects $A_{bk},B_{kc},Z_{bc}$, so slot $s$ ignores bit $s$.

| Row | $U$ | $V$ | $W$ | Code |
|---:|---:|---:|---:|---:|
| 0 | 01 | 23 | 45 | 0 |
| 1 | 02 | 14 | 35 | 1 |
| 2 | 12 | 34 | 05 | 2 |
| 3 | 03 | 15 | 24 | 5 |
| 4 | 13 | 25 | 04 | 3 |
| 5 | 34 | 05 | 12 | 4 |
| 6 | 25 | 04 | 13 | 6 |
| 7 | 45 | 01 | 23 | 7 |

Among $8^3$ choices, only the diagonals and $(2,6,1),(4,5,3)$ survive the omission test. Across these two triples the respective codes differ by $1,2,4$. The permutation $\sigma=(2\ 3)(4\ 5)$ of labels carries all three masks of each source row to those of the corresponding target row. Order digits increasingly except in target rows $4,5,3$, where the ordered lists are the images of the source lists. Hence the ordered digits, partner slots, maps and weights all agree after one relabeling. Negate the $A$ and $B$ factors of row 2. All diagonal signs are positive and exactly one of the two extra terms changes sign. This proves cancellation.

## Counting products and the scope of the minimum

For each slot $s$ take the family $\mathcal H_s$ of all subsets of its omission sets. At a grid point let $D_s$ be the labels set to the point named $s$. Slot $s$ has a structurally present row precisely when $D_s\in\mathcal H_s$. The three exceptional sets are disjoint. Every unmarked coordinate has $t-1$ choices. This gives the charge
$$
 G(t)=\sum_{\substack{D_s\in\mathcal H_s\\D_s\ \text{pairwise disjoint}}}
 (t-1)^{3\ell-|\bigcup_s D_s|}.
$$
For unequal lengths use $\prod_{j\notin\cup_sD_s}(t_j-1)$ in the summand. The empty product is one.

For fixed masks and grid length, this count is minimal under the rule that each active row in a slot can exclude at most one point per label and a point is skipped only if some slot has no present row. Fix all coordinates but one. If a slot already has no rows, the fiber is empty. Otherwise a slot can remove at most one value, and only if every remaining row uses this label actively. Aligning their zeros within each slot and making the three slot zeros distinct attains that maximum simultaneously on every fiber. Repeat for each label. Cancellations among present rows and alternative circuits are outside this argument.

The coefficients in ascending powers of $t-1$ are as follows.

| Rows | Coefficients |
|---:|---|
| 6 | 6, 93, 232, 216, 89, 16, 1 |
| 8 paired | 10, 150, 363, 312, 114, 18, 1 |
| 23 | 23, 909, 4692, 8979, 8499, 4481, 1379, 247, 24, 1 |
| 24 | 24, 1004, 5054, 9453, 8792, 4574, 1394, 248, 24, 1 |
| 28 | 28, 1517, 8561, 16968, 15460, 7480, 2044, 320, 27, 1 |
| 29 | 29, 1647, 9076, 17653, 15866, 7599, 2061, 321, 27, 1 |

The 12-, 13- and 14-row polynomials agree with the [two-cover](projected-grid.md) and [sparse](sparse-grid.md) counts. For 24 the difference between the [previous shortened](shortened.md) charge and this charge has coefficients $(2092,7814,11154,7735,2740,468,30)$, strictly positive for every $t\ge1$. For 23 versus shortened and 28, 29 versus [centered](centered.md), the respective first **losses** are at $t=41,45,85$. In each difference the coefficients of degrees zero through six are positive, degree seven is negative, and higher terms vanish. Dividing by $(t-1)^7$ gives a strictly decreasing function for $t>1$. Integer evaluations on either side of each crossing suffice.

### What changes on six labels

Retain the first two [paired-support restrictions](paired-six.md#scope-and-finite-optimality), including distinct projections and pairing by ordered coordinate permutations with the same block arguments. Replace the section options and correction rule with the weighted grid and the structural test above. The old lower bound concerned a different circuit, with explicit correction grids on $t+1$ points per coordinate.

The [same support enumeration](six_supports.c) filters 15,719,584 normalized sets down to 1,088 by necessary conditions on the masks and cube assignment alone. The [new checker](weighted_sections.py) compares every resulting polynomial coefficientwise with the displayed eight-row polynomial. All dominate it and 224 equal it. The filter can keep infeasible sets. One attaining assignment was proved above, so the lower bound on this larger set is sharp under the stated restrictions.

For the following finite comparison take $F(0)=0$, $F(1)=1$. For $n\ge2$ minimize over $r_d F(\lceil n/d\rceil)$ for all [square bases](order-cover.md#a-finite-construction), $F(n-1)+n^3-(n-1)^3$ and, for $s=n-2>0$, $F(s)+H(n,n)+H(n,s)+H(s,s)$. Here the [Hopcroft–Kerr](https://epubs.siam.org/doi/10.1137/0120004) count for format $(a,2,b)$ is $H(a,b)=\lceil(3ab+\max(a,b))/2\rceil$.

| Order | $F(n)$ | Weighted eight rows | Saving |
|---:|---:|---:|---:|
| 242 | 4,251,392 | 4,289,810 | −0.904% |
| 338 | 10,668,848 | 10,422,082 | 2.313% |
| 392 | 15,502,860 | 15,514,808 | −0.077% |
| 450 | 22,686,154 | 22,519,178 | 0.736% |
| 512 | 31,593,040 | 31,967,560 | −1.185% |
| 2,048 | 1,405,833,732 | 1,517,758,088 | −7.961% |
| 8,192 | 67,480,019,136 | 82,262,662,408 | −21.907% |

Thus the answer at 338 changes even with rectangular remainders included. This route cannot sustain the advantage by itself. Its leading term is $t^6=n^3/8$ while $F(n)=O(n^{\omega_L})$ by padding to a power of 32.

## Which recursions does this beat?

Take as primitives the [square menu](order_cover.py) (sizes 2 through 8, even sizes through 64 and odd sizes through 31), classical multiplication and Hopcroft–Kerr for arbitrary positive sides, including permutations of all formats. Allow arbitrary padding, full tensor compositions, and splits of an index box into independently charged subboxes covering every monomial. An outer formula of rank $r$ applied to equal-size blocks incurs the prices of all $r$ child products. Their internal algorithms may differ. Circuits sharing products between children, pruning rank terms after padding, and simultaneous-product formulas are outside this reference.

**Lower bound for this pricing rule.** A rectangular format $(a,b,c)$ has volume $V=abc$. Put $\alpha=\omega_L/3<1$. Each charged primitive has price at least $V^\alpha$.

1. For square bases use the exact comparison $r_d^{120}\ge d^{331}$ away from $d=32$, with equality to $d^{\omega_L}$ checked separately at 32. Classical pricing is immediate.
2. For $H(a,b)$ put $A=ab$. For $A\ge18$, $3A/2\ge (2A)^{331/360}$ by checking 18 and monotonicity of the ratio. The smaller areas pass by direct integer comparison with the rounded formula.
3. Padding only increases volume. Full composition multiplies volumes and the corresponding bounds. For a split, $\sum_i V_i^\alpha\ge(\sum_i V_i)^\alpha\ge V^\alpha$.

Induction proves the reference costs at least $n^{\omega_L}$ on a square. The proof does not assert that every algorithm for matrix multiplication has this cost.

## Certificate for every order

| From order | Guaranteed reduction vs $n^{\omega_L}$ | Intervals to the next threshold | Using a remainder |
|---:|---:|---:|---:|
| 7,680 | 1% | 12 | 5 |
| 9,728 | 4% | 11 | 4 |
| 12,288 | 5% | 11 | 4 |
| 16,384 | 8% | 8 | 1 |
| 20,000 | 11% | 27 | 5 |
| 32,768 | 14% | 26 | 2 |
| 65,536 | 20% | 133 | 4 |

Each row of [section-cover.json](section-cover.json) is $[a,e,C,d,t,I,b,L]$. It gives a circuit for endpoint $e$ and, by padding, every integer through $e$. The [verifier](section_cover.py) recomputes its price.

**Core.** The circuit for $s=dt^3$ uses a square outer scheme of order $d$ with $r_d$ terms. The vector $I$ counts groups of sizes $(1,12,13,14,23,24,28,29)$ in that order. Their capacity must cover $r_d$. Unused slots receive zero matrices at full charge. A singleton costs $B(t^3)$ where $B$ is the [padded square recursion](order_cover.py) without peeling. For 23, 24, 28 and 29 use the cheaper of the earlier formula and the weighted one. The remaining batches use the unchanged counts. Thus $[7680,8000,\ldots]$ uses $d=8,t=10$ and fourteen batches of 24 to cover all 336 terms.

**Remainder.** If $e>s$, write $h=e-s$ and use the three boxes $(e,h,e),(h,s,e),(s,s,h)$ that partition the complement of the core according to the first new index in inner, row, column order. Rotate the axes to put the short side in the middle. For block width $b$ put $x=\lceil e/b\rceil$, $y=\lceil s/b\rceil$. Every remaining block product costs $B(b)$.

* If $L$ is empty require $b\ge h$ and charge $x^2+xy+y^2$ block products.
* For $L=(x)$ require $2b\ge h$ and charge $H(x,x)+H(x,y)+H(y,y)$.
* For $L=(f_1,\dots,f_j)$, $j\ge2$, require $2^j b\ge h$ and $b\prod f_i\ge e$. Each box fits inside the tensor product of formats $(f_i,2,f_i)$ with blocks of size $b$. Charge $3\prod_i H(f_i,f_i)$ block products.

**Interval proof.** Integer powers give $32^{913}<14180^{331}$ and $14180^{120}<32^{331}$. For a price ceiling $p$ percent the verifier checks
$$
 (100C)^{331}\le p^{331}a^{913}.
$$
Hence $C<(p/100)x^{\omega_L}$ for every real $x\in[a,e]$. The intervals join without gaps and later guarantees only strengthen. For $n>2{,}097{,}152$, choose the least $j$ such that $x=n/32^j\le2{,}097{,}152$. Then $65{,}536<x\le2{,}097{,}152$. Use $j$ outer LITA-32 levels, padding to $32^j e$ for an interval covering $x$. Their factor $14180^j$ gives the bound $0.80 n^{\omega_L}$ with all rounding included. The rational lower exponent is used only to certify the finite window.

## How much comes from the new sections?

Both columns include $F$, the full [earlier bilinear search](batch_compare.py) with shortened and sparse options, and the following additional choices.

* Test **every** square base $d$ and $4\le t\le20$ with $0.85n<dt^3<1.25n$. Price both sides on exactly these cores. For each one, optimize the group mix independently. The only new options in the right column are the weighted 23-, 24-, 28- and 29-row maps.
* For a positive remainder $h$ test depths $j=0,\ldots,6$. Starting at $b_0=\lceil h/2^j\rceil$ try $\min(20,1+\lfloor b_0/4\rfloor)$ consecutive widths. Use the same deterministic search for lists $L$ in both columns. The search samples rectangular factorizations, so these numbers are attainable costs without a claim of global optimality.
* At 4,096 and 6,144 also include the same [unequal-digit bilinear assignments](asymmetric.md) on both sides. Reprice their residual boxes with the earlier charge and the option to pad both large dimensions to the larger side and use the same rectangular recursion at depths 1 through 6 with twenty widths each. Both sides can also shorten the earlier unequal grids. In each [shortened job](shortened.py) with deletion $D$ and live exceptional mask $M$, charge $\prod_{j\notin D\cup M}t_j$. This follows by choosing the ordinary digits independently, including on differenced axes. The signed deletion weight uses the product of the corresponding $-(t_j+1)$ factors. The only new option is the weighted grid for these same assignments.

| Order | Earlier sections | Weighted options added | Incremental reduction |
|---:|---:|---:|---:|
| 1,024 | 201,072,400 | 201,072,400 | 0% |
| 1,536 | 624,657,360 | 624,657,360 | 0% |
| 2,048 | 1,325,118,120 | 1,296,864,176 | 2.132% |
| 3,072 | 4,162,608,239 | 4,139,401,232 | 0.558% |
| 4,096 | 8,850,410,282 | 8,714,070,264 | 1.540% |
| 4,608 | 13,373,214,720 | 13,373,214,720 | 0% |
| 6,144 | 27,060,047,410 | 26,850,646,230 | 0.774% |
| 7,680 | 51,019,088,256 | 50,769,225,019 | 0.490% |
| 8,192 | 54,595,044,930 | 54,264,125,510 | 0.606% |
| 10,000 | 95,728,474,656 | 95,262,407,445 | 0.487% |
| 12,288 | 162,367,544,102 | 161,727,066,608 | 0.394% |
| 16,384 | 326,040,952,622 | 324,311,845,968 | 0.530% |
| 32,768 | 2,268,955,109,793 | 2,248,810,461,558 | 0.888% |
| 65,536 | 14,805,656,840,325 | 14,691,606,820,256 | 0.770% |

At **4,096** both winning plans use a 4,000 core, two groups of 24 with $t=10$, and a 96-wide remainder. The same remainder costs $3H(9,9)H(19,19)B(24)=1{,}348{,}808{,}328$. At **6,144** both winning plans pay $1{,}103{,}126{,}070$ for seven residual rectangles. The three charges, with multiplicities, are $3\times87{,}689{,}490$, $2\times184{,}060{,}800$ and $2\times235{,}968{,}000$. With this common residual cost the original centered grid gives 27,210,178,678 total products. Shortening the grid first reduces that baseline to 27,060,047,410. The weighted grid then saves 209,401,180 more.

**Packing check.** Let $p$ minimize cost per slot. Any $p$ groups of other sizes contain a nonempty subsequence with total size divisible by $p$, by equality of two prefix residues. Replacing that subsequence by size-$p$ groups preserves capacity at no extra cost. Thus some optimum has at most $p-1$ other groups and these occupy at most $29(p-1)$ slots. Reserve the forced minimum number of size-$p$ groups and cover the remaining demand $u$ by the recurrence $D(u)=\min_k(c_k+D(\max(0,u-k)))$, $D(0)=0$. This proves the reduction used to keep the calculation small.

## Reproduction

Run from this directory with Python 3.11 or newer. The two new programs use only the standard library and local modules.

~~~sh
python3 -B -S weighted_sections.py
python3 -B -S section_cover.py --compare 7680 16384 2097153
python3 -B -S section_cover.py --regenerate
cc -O3 -std=c99 six_supports.c -o /tmp/t-two-six
/tmp/t-two-six | python3 -B -S weighted_sections.py --classify
~~~

The first command checks all mixed triples, the one-label kernels and exact dense products. For the paired order-8 sign grid it tests all $8^6=262{,}144$ tensor coefficients in chunks of eight left entries. Give each left and right entry pair a separate digit by multiplying powers of a base with exponents $64i$ and $j$. A coefficient difference is bounded by $8^3G(2)+1$ since each of the three forms sums eight rows with coefficients of magnitude at most one. The base exceeds twice that bound, so equality of the packed integers forces every coefficient to agree. An order-18 negative control removes the signs and must fail.

The second command checks the stored finite proof, then prints the matched comparisons. The third reconstructs the witness list. The optional C enumeration supplies the finite support classification only. The all-orders result needs no assumption about the optimality of the search or the classification. It takes the square and rectangular primitive decompositions as inputs, as in the [earlier certificate](order-cover.md).
