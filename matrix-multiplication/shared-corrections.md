# Sharing scalar products across a block matrix multiplication

The size-4 bilinear scheme uses 48 block products. With complex $4\times4$ blocks, the direct scalar formula for each block takes 46 products. We can remove 12 of the resulting $48\cdot46=2{,}208$ products, even though the outer tensor has 48 different right input forms. The resulting **2,196-product circuit** was checked by exact expansion of all 256 output entries.

## Why distinct blocks can share products

Write an outer summand as a block multiplication $X_tY_t$ with output weights $w_t$. Its block inputs are $X_t=\sum_a u_{ta}A_a$ and $Y_t=\sum_b v_{tb}B_b$. For an inner block size $k$, set $h=\binom{k}{2}$. The scalar pair construction uses $k^2+kh$ products involving the first input and $h$ corrections involving only the second input. For an inner pair $j<\ell$, the latter product is

$$
Y_t[j,\ell]\,Y_t[\ell,j]
  = (v_t^\top z)(v_t^\top z'),\qquad
z_b=B_b[j,\ell],\quad z'_b=B_b[\ell,j].
$$

As a polynomial in $z,z'$, its coefficient matrix is $v_tv_t^\top$. Any linear relation among these matrices is a relation among the corresponding products, for *every* inner pair. A basis chosen from the original matrices therefore gives a constructive evaluation strategy. Compute only its products, then fold the reconstruction coefficients into the output sums. Rational identities established this way hold for all complex matrix entries. [Rosowski's commutative algorithms](https://arxiv.org/abs/1904.07683) · [Pinned outer tensors](catalogue.py)

For a concrete example, let $P_t=v_tv_t^\top$ using the **unnormalized** right forms in the pinned size-4 archive, numbered from 1. Two disjoint relations are

$$
\begin{aligned}
4(P_4+P_{17}+P_{34}+P_{40}) &= P_{12}+P_{19}+P_{22}+P_{32},\\
4(P_{15}+P_{38}+P_{44}+P_{48}) &= P_9+P_{25}+P_{28}+P_{35}.
\end{aligned}
$$

Thus one can omit products 40 and 48 for each of six inner pairs. The square matrices have rank 46 **as a family of vectors**. Individual $P_t$ have rank one. This gives the same count at any inner size $k$ by replacing the original correction cost $48h$ with $46h$. [Outer 48-product decomposition](https://arxiv.org/abs/2506.13242)

## Orienting the block products

For each outer term we may also compute $X_tY_t=(Y_t^\top X_t^\top)^\top$. This places its pure corrections on the left input. If $S$ is the set of transposed summands in a rank-$r$ formula, the number of products in this construction is at most

$$
r(k^2+kh)+h\left(
\dim\operatorname{span}\{u_tu_t^\top:t\in S\}
+
\dim\operatorname{span}\{v_tv_t^\top:t\notin S\}
\right).
$$

The program chooses the orientation by linear matroid intersection. Its optimality certificate for that partition problem is elementary. If $I$ indexes independent squares on both sides, its elements in $S$ and outside $S$ give a lower bound of $|I|$ on the sum of ranks for *every* orientation. The program constructs a partition attaining that bound and checks both ranks exactly. It also tries the three cyclic rotations of the trace tensor. This optimizes the cost of reconstructing these specified correction families. Other scalar circuits may use fewer products. [Orientation search](square_orientation.py)

When the only relations used come from proportional factors, an orientation is a vertex cover of the bipartite graph joining left and right projective classes. At outer size 5 the original scheme gives a cover of size 87 for its 93 terms. Four elementary changes of basis within the decomposition keep its tensor fixed while lowering that count to 85. For inner size 5 this saves $8\binom52=80$ products. The compiler builds each global product and its output weights. Its independent comparison with ordinary multiplication includes all unwanted same-input monomials and cross terms. [Circuit builder and exact output checker](shared_leaves.py)

| Size | Independent leaves | With sharing | Exact outputs checked |
|---:|---:|---:|---:|
| 16 | 2,208 | **2,196** | 256 |
| 20 | 4,080 | **4,060** | 400 |
| 25 | 7,905 | **7,825** | 625 |

These comparisons use the same outer and inner sizes. For context, Drevet, Islam and Schost list 2,212 scalar multiplications at size 16. The LITA archive reports stronger counts of 3,984 at size 20 and 7,507 at size 25. The table measures product counts only. Related research exploits repeated factors in bilinear decompositions and linear dependencies between pairs of tensor factors. [Drevet–Islam–Schost, Table 4](https://cs.uwaterloo.ca/~eschost/publications/DrIsSc09.pdf#page=19) · [LITA schemes and reductions](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md) · [Kauers–Moosbauer–Wood](https://arxiv.org/abs/2602.11041)

From the repository root, reproduce the three circuits with Python 3.10 or later. Each command fetches its hash-pinned outer tensor.

~~~sh
cd matrix-multiplication
python3 -B square_orientation.py 4 4
python3 -B square_orientation.py 4 5
python3 -B square_orientation.py 5 5 --flips
~~~

The 2,196-product identity also passes with the sparse tile basis. Run
~~~sh
python3 -B square_orientation.py 4 4 --tile-basis
~~~
from the same directory. The changes of basis act invertibly on each vector of outer block coefficients, so they preserve the linear relations between its tensor squares up to nonzero termwise rescalings. The compiler rederives the relations in the new coordinates.
