# Which dense subproducts survive a sparsity constraint?

A zero pattern can determine the largest dense *coordinate* subproduct and how many such products can run on disjoint multiplication terms. Consider two $n\times n$ inputs with independent entries at every allowed position and retain the full output. The first input $A$ is tridiagonal. We start with a dense or upper triangular right input $B$, then treat nested and tridiagonal right masks below. For $n\ge3$ both products have largest square subproduct of side two, yet they have different symmetries and different numbers of usable copies. With both inputs dense the largest side is $n$.

## Recovering the subproducts from the masks

Use one-based indices. A dense coordinate subproduct on sets of rows $U$, inner indices $V$, and columns $W$ comprises exactly the terms $A_{ih}B_{hj}$ at output $C_{ij}$ for $(i,h,j)\in U\times V\times W$. It exists precisely when every $h\in V$ has all of $U$ as left neighbors and all of $W$ as right neighbors. Thus taking common neighborhoods for a proposed inner set gives the largest allowed row and column sets.

For tridiagonal $A$, the common row neighborhood of $\{s,t\}$ with $s<t$ is $[t-1,s+1]\cap[1,n]$ in integer indices. Two or more common rows require $t=s+1$, in which case the row set must be $\{s,s+1\}$ if it has size two. Three distinct inner indices have at most one common row. It follows that every side-two cube has $U=V=\{s,s+1\}$. For dense $B$, $W$ may be any two columns. For upper triangular $B$, both must lie in $\{s+1,\ldots,n\}$. With two dense inputs, all $\binom n2^3$ choices give side-two cubes and the entire index set gives a side-$n$ cube.

| Right input | Number of candidate side-two cubes | Maximum monomial-disjoint copies |
|---|---:|---:|
| Dense | $(n-1)\binom n2$ | $\lfloor n/2\rfloor^2$ |
| Upper triangular | $\binom n3$ | $\binom{\lceil n/2\rceil}{2}$ |

In the upper case the candidate count is $\sum_{s=1}^{n-1}\binom{n-s}{2}=\binom n3$. At $n=2$ the tridiagonal mask is full. Dense $B$ permits one cube, while upper triangular $B$ permits none and has largest side one.

## An optimal packing and its multiplication cost

Each cube uses exactly one even index $v$ in the adjacent pair $\{s,s+1\}$. In particular it consumes the two distinct scalar multiplication terms $(v,v,j)$ for its two chosen columns $j$. Copies assigned to this $v$ and sharing no multiplication term are limited to $\lfloor n/2\rfloor$ for dense $B$ and to $\lfloor(n-v+1)/2\rfloor$ for upper triangular $B$. The latter bound follows from $j\ge v$.

All these limits can be attained simultaneously. Partition as many row and inner indices as possible into the pairs $(1,2),(3,4),\ldots$. At each even endpoint $v$ choose successive disjoint pairs of columns, starting at column 1 for dense $B$ and at column $v$ for upper triangular $B$. The cubes for a fixed row pair use disjoint columns. Distinct row pairs use disjoint inner sets. In the upper case the count is

$$
\sum_{k=1}^{\lfloor n/2\rfloor}\left\lfloor\frac{n-2k+1}{2}\right\rfloor
=\binom{\lceil n/2\rceil}{2}.
$$

There are $n(3n-2)$ classical multiplication terms for dense $B$. For upper triangular $B$, each $h$ has $n-h+1$ available columns and respectively two or three left neighbors at an endpoint or in the interior. The sum is $(n+1)(3n-2)/2$. Substituting the usual seven Strassen products into each selected cube saves one scalar multiplication per cube. Evaluating every remaining term singly gives the following product counts.

| Right input | Scalar products |
|---|---:|
| Dense | $n(3n-2)-\lfloor n/2\rfloor^2$ |
| Upper triangular | $(n+1)(3n-2)/2-\binom{\lceil n/2\rceil}{2}$ |

This is optimal for the policy of independently replacing monomial-disjoint coordinate cubes by Strassen and running the other monomials classically. The proof allows different cubes to read some of the same matrix entries or add to some of the same output entries. Arbitrary changes of basis, alternative bilinear formulas, sharing across substitutions and speed on a given machine are outside the packing objective. The indices above refer to scalars. The gate identities also apply to conformable blocks with a common square block size, in which case the counts refer to block products and the cost inside those products must be accounted for separately.

## Symmetries preserving the three index roles

Let $(p,q,r)$ permute row, inner and column indices independently and preserve the supported triples. Both masks can be recovered from the triples by projection since each inner index has a neighbor in each mask. For $n\ge3$, two distinct rows of the tridiagonal mask have exactly two common inner neighbors precisely when they are consecutive. That relation recovers the row path. Its only automorphisms are the identity and reversal. Each inner index has a different set of row neighbors, so the inner permutation must be the same identity or reversal.

For dense $B$, any permutation of columns remains possible, yielding $C_2\times S_n$. Upper triangular $B$ has distinct inner degrees and distinct column degrees, so all three permutations must be the identity. At $n=2$, dense $B$ gives $S_2^3$ since both masks are full. With upper triangular $B$, only the two left rows can be interchanged. For comparison, two fully dense inputs have $S_n^3$ for all $n$. These are permutation symmetries with the three roles fixed. Linear symmetries of a tensor or exchanges of its slots answer different questions.

## Can the measured channels be edges of a graph?

**Yes, in each slot of both constructed circuits.** In the [free-potential model](channels.md), the graph's vertices carry freely variable potentials modulo a common additive constant, and a measurement is a signed difference across an edge. Products can reuse an edge. The question concerns the linear forms actually used, including those in the classical remainder.

Write the four entries of a local right block as $a,b,c,d$ in row-major order. The Strassen stencil uses the seven right directions $a+d,a,b-d,c-a,d,a+b,c+d$. Some remaining classical multiplications also read $b$ or $c$. Ground one vertex at zero and set the other four vertex potentials to

$$
t=a+d,\qquad u=a,\qquad v=a+b,\qquad w=a-c.
$$

They are free since the inverse is $(a,b,c,d)=(u,v-u,u-w,t-u)$. The following nine edge differences include all seven transformed directions and all four coordinate directions.

| Form | Difference | Form | Difference | Form | Difference |
|---|---|---|---|---|---|
| $a+d$ | $t-0$ | $a$ | $u-0$ | $d$ | $t-u$ |
| $b-d$ | $v-t$ | $c-a$ | $0-w$ | $a+b$ | $v-0$ |
| $c+d$ | $t-w$ | $b$ | $v-u$ | $c$ | $u-w$ |

These are the edges of $K_5$ with edge $vw$ deleted. For a given circuit, keep only measurements that occur. Repeated use of a direction corresponds to repeated reads of the same edge, with its sign retained at every product. This matters when a classical leftover and a transformed product share a right coordinate.

The chosen tiles have disjoint right coordinate blocks. Join their local graphs at the ground vertex. Give every used right coordinate outside the tiles a new vertex joined directly to ground. The independent local changes of variables and these extra coordinates make every non-ground potential free. Thus the projective measurement configuration of the complete right slot, including classical reads, is graphic.

In the left slot, tiles on the same pair of rows use the *same* left block, so they must reuse its vertices. Once repeated blocks are identified, all distinct blocks are disjoint and the same seven local directions occur. For the output, measure against formal test entries $Z_{ij}$ in $\sum_{ij}(AB)_{ij}Z_{ij}$. The local output stencil has the same seven directions after exchanging $b$ and $c$. Its coordinate blocks are disjoint. The same construction therefore gives a graph for each of the other two slots on its used coordinates. This supplies three measurement graphs. The signed product list specifies which edge in one slot couples to which edges in the others. Different packings that reuse overlapping, unequal coordinate blocks would require their own compatibility check.

## Exact checks

The [checker](structured_cubes.py) enumerates the side-two candidates independently, constructs the extremal packing, emits all seven signed gates for each tile and one multiplication gate for each leftover monomial. It constructs the three graphs, checks each signed edge difference against its actual gate coefficients, and compares the expanded sparse bilinear tensor, including every output destination, to the masked product. For $2\le n\le9$ all 16 structured circuits agree in every coefficient. It also enumerates every role-preserving permutation triple at $n\le4$. Run from the repository root with Python's standard library.

```sh
python3 -B -S matrix-multiplication/networks/structured_cubes.py
```

## Nested masks and two tridiagonal factors

Let $J_h$ be the allowed columns in row $h$ of the right input. If
$J_1 \supseteq J_2 \supseteq \cdots \supseteq J_q$, the maximum number of
independent substitutions is

$$
M=\sum_{v\text{ even}} \lfloor |J_v|/2\rfloor .
$$

Each selected cube consumes two diagonal paths at its unique even endpoint.
Use rows and inner indices $(v-1,v)$ and pair columns in $J_v$ to attain every
bound at once. The [cost checker](mask_tradeoffs.py) verifies this rule
against a separate dynamic program for every nested row-length sequence
through order six. A common column permutation reduces every nested family
to initial segments. For arbitrary masks the state at adjacent pair $s,s+1$
is the even set of columns selected from $J_s\cap J_{s+1}$. Consecutive
states must be disjoint. Other states cannot share a path.

When **both factors are tridiagonal**, the common columns must be the
adjacent pair itself. Adjacent cubes share one path, so alternating cubes
give an optimum of $\lfloor q/2\rfloor$. Summing the squared inner degrees
gives $9q-10$ paths. At outer order six this replaces 44 products by 41.
See the [Metal](band-m5.json) and [CUDA](band-a6000.json) measurements
and [two-device check](band_cuda.py).

## What do we spend for each product removed?

Write $N$ for the path count, $D$ for the number of reachable outputs and
$m$ for the number of substitutions. Without sharing input forms, each
signed substitution adds ten input additions and increases the number of
output contributions from eight to twelve. There are $N-D+14m$ additions
and $N-m$ products. A classical leaf of side $k$ therefore saves
$k^2(2k-15)$ operations per substitution, positive for $k\ge8$.

For the squared coefficient cost $\Phi$, the path bill is $N$.
The signed stencil replaces eight unit terms by one of cost eight and
six of cost four, for $N+24m$. The regular triangle attains the rank-seven
minimum $200/9$ on each independent cube, giving $N+128m/9$. This prices
independent product noise. It does not bound FP32 rounding errors.
For the thirteen-product example the two bills are 38 and $254/9$.
[Exact identity over the quadratic field](triangle.py) ·
[Apple measurements](triangle-m5.json) · [NVIDIA measurements](triangle-a6000.json).

For **general times general** at order three the tetrahedron needs 25
products and 382 additions. The signed dictionary circuit needs 23 and 92.
Their squared coefficient costs are 108 and 201. Counting scales separately,
each addition bill is the number of nonzero form entries less twice the
gate count and the nine output destinations. These comparisons explain why
shorter formulas can trade numerical accuracy for fewer operations.

## What if each path can use its own Strassen tree?

For one dense block of side $k$, write $H(k)$ for the lower bound on
standard trees with independent stopping in the [Hexagon paper](../../manuscript/labels.pdf).
The weighted grid in the [new paper](../../manuscript/harmonic.pdf)
charges the input maps, all scales, the leaf products and the transposed
output map. It uses weight parameter five for even digit lengths and
four for odd lengths. Over the finite orders 8,192 through 32,764 it
tries eight nearby core sides and, when possible, one Strassen level
above the selected half-size grid. The extra split improves 12,564
orders. The [exact certificate](weighted-bound.json) and the order-four
extension give an upper bound $U(k)\le0.7527H(k)$ at every integer side
from 8,192, improving the earlier 0.7583 factor.

For ten blocks on a side, a reference that uses separate trees per
allowed path pays at least $NH(k)+(N-D)k^2$. The signed formula can
use $(N-m)U(k)+(N-D+14m)k^2$. Substituting the bound above and the
smallest $H(k)/k^2$ in the range gives the last column.

| Right factor | Paths $N$ | Outputs $D$ | Cubes $m$ | Products | Minimum arithmetic saving for all $k\ge8192$ |
|---|---:|---:|---:|---:|---:|
| General | 280 | 100 | 25 | 255 | 31.42% |
| Upper triangular | 154 | 64 | 10 | 144 | 29.59% |
| Tridiagonal | 80 | 44 | 5 | 75 | 29.41% |

The comparison permits no sharing across distinct path trees. The
[paired GPU runs](paired-products.html) use library calls at block
side 1,024 or 2,048. They charge actual map and batching times.

[All counts through order nine](mask-tradeoffs.csv) ·
[Arithmetic against independent Strassen trees](hexagon-bounds.csv) ·
[Two-method timings](masked-pairs.csv)

From this directory with NumPy, recompute the tables with

~~~sh
python3 -B mask_tradeoffs.py | cmp - mask-tradeoffs.csv
python3 -B -S weighted_bound.py | cmp - weighted-bound.json
python3 -B hexagon_bounds.py | cmp - hexagon-bounds.csv
~~~
