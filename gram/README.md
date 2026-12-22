# Column symmetries of a possible Gram-17 scheme

Can a real four-by-four block algorithm compute $AA^T$ with 17 general
products and any number of recursive Gram products? [Yang and Jang,
Section 6 and Appendix B](https://arxiv.org/abs/2612.24224v2) give a
lower bound of 17 and a construction using 18 general and 14 Gram
products. Their identity for the skew part lets us ask the question
without first choosing how many Gram products to use.

Here is a restriction on the missing case. **An exact Gram-17 scheme
cannot be invariant under a nonidentity permutation of the four input
columns alone**, even if we only require symmetry after grouping
terms with proportional output coefficients. A cyclic shift of the
four columns is therefore ruled out. Simultaneous actions on the rows
and columns are a different question.

The proof gives a dichotomy for arbitrary orthogonal column symmetries.
Either the grouped stabilizer consists of the two scalar signs, or it is
a full circle of rotations defined by a single complex structure. The
second possibility reduces to a Hermitian rank-one problem in dimension
eight. Neither case is settled here.

## The identity and its cost

Write $V=\mathbb R^4$ for the block rows and $W=\mathbb R^k$ for the
contracted block columns. We use $k=4$ and also need smaller values.
Put $K_{ij}=E_{ij}-E_{ji}$ for $i<j$. Subtracting the transpose of each
output block removes every recursive product $XX^T$. The remaining
identity is

$$
\sum_{i<j} K_{ij}\otimes (K_{ij}\otimes I_k)
 = \sum_{t=1}^g C_t\otimes (u_t v_t^T-v_t u_t^T).
$$

Here $C_t$ is a real skew four-by-four matrix, and $u_t,v_t$ are
coefficient vectors in $V\otimes W$ for a general product $XY^T$.
The columns of $A$ are block columns, with arbitrary internal block
width. We require the identity for matrix blocks, where order matters.
The symmetric coefficient matrices left after matching the skew part
are linear combinations of $ww^T$, so this test suffices when the
number of Gram products is unrestricted.

Group all nonzero $C_t$ on the same real line. Move each proportionality
factor into the second tensor factor to obtain $\sum_L C_L\otimes B_L$.
A real skew matrix of rank $2r$ is a sum of $r$ simple wedges, by its
skew normal form, and fewer cannot suffice by subadditivity of rank.
Thus the exact general-product cost of these grouped terms is

$$
g_*=\frac12\sum_L \operatorname{rank} B_L \le g.
$$

A column symmetry is an orthogonal $Q$ on $W$ such that every $B_L$
commutes with $I_4\otimes Q$. This includes every action on columns
alone permuting the individual product tensors. Such an action preserves
the output line. Merely fixing the total tensor imposes no restriction,
since every orthogonal change of columns does that.

## Why recombining the published products cannot give 17

Consider the compact algorithm of [Yang and Jang, Appendix A.1](https://arxiv.org/abs/2612.24224v2).
Let $w_t=u_t\wedge v_t$ be the input wedge of general product $t$,
and let $U$ be their real span. **Every nonzero simple wedge in $U$
is proportional to one of these 18 wedges.** Even changing all output
coefficients and allowing arbitrarily many Gram products, we cannot
stay in $U$ and use fewer general products.

The proof uses a finite rank certificate. The 153 four-forms
$w_s\wedge w_t$ for $s<t$ are linearly independent. For a simple wedge
$w=\sum_t x_t w_t$ we have

$$
0=w\wedge w=2\sum_{s<t} x_s x_t\, w_s\wedge w_t.
$$

So at most one coefficient is nonzero. The original 18 wedges are
independent, and expressing the six required skew matrices in this
basis uses every one of them. Hence all 18 directions are necessary.
In fact **at least two products of any Gram-17 solution must leave
this span**. A single outside term with nonzero output could not
cancel after projecting the input factor to the quotient by $U$.
The argument survives every invertible change of input coordinates
applied to the whole identity.

To verify, run `python3 gram/check_compact.py`. Each row of
[compact.txt](compact.txt) records the two linear forms of one
published product, both doubled, in row-major order. The checker
recovers the outputs and tests the skew identity over the integers,
including the factor of four. It verifies full row ranks of the
18 by 256 and 153 by 1820 coordinate arrays modulo 101. A nonzero
minor modulo 101 is also nonzero over the reals. All 18 recovered
outputs have rank two. The next argument explains why a Gram-17
solution must also change that feature.

## Four small lower bounds

Let $g(k)$ be the least cost of the displayed skew identity. The
bounds we need are

| Contracted columns $k$ | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| Lower bound on $g(k)$ | 6 | 9 | 13 | 17 |

For one column the six independent $K_{ij}$ already give six.
For the other columns we specialize the inertia argument of Yang and
Jang, keeping the row dimension fixed. For a linear map $Z$ from the
skew four-by-four matrices to real skew matrices put

$$
G_Z=\sum_{i<j} Z(K_{ij})\otimes K_{ij}.
$$

Apply $Z$ to the output. Each term has at most $\operatorname{rank}Z(C_t)$
negative eigenvalues, by the paired imaginary eigenvalues of a real
skew matrix and the rank-two wedge in the other factor. Negative
inertia is subadditive, so $k n_-(G_Z)\le\sum_t\operatorname{rank}Z(C_t)$.

* With $Z$ the identity, $G_Z$ acts on matrices by
  $X\mapsto\operatorname{tr}(X)I-X^T$. Its negative space consists of
  the nine traceless symmetric directions. If every $C_t$ has rank at
  most two, then $g\ge\lceil 9k/2\rceil$.
* Otherwise send a rank-four $C_t$ to $K_{12}+K_{34}$ by congruence.
  Take $Z$ to be that congruence followed by the cross-product matrix
  of $(c_{12}-c_{34},c_{13}+c_{24},c_{14}-c_{23})$. The congruence
  transfers to the other factor of $G_Z$ by adjointness in the
  $K_{ij}$ basis and preserves inertia. Before congruence, $G_Z$
  has trace zero and satisfies $(G_Z+I)(G_Z-2I)=0$ in dimension 12.
  Hence it has eight negative eigenvalues. One term disappears and
  each other term contributes at most two, giving $g\ge4k+1$.

Taking the lesser bound proves the table. At $k=4$ equality at 17
forces a rank-four output. Moreover **each rank-four output line costs
exactly one wedge**. Killing that line kills all its wedges, leaving
at least 16. This applies to a minimal expansion of the grouped terms.

## A test for pairs of outputs, even without symmetry

In fact **every pencil of two distinct output lines must contain a
nonzero rank-two matrix** at cost 17. This gives a cheap test for a
proposed list of output coefficients before looking for input factors.

Write $p(C)=c_{12}c_{34}-c_{13}c_{24}+c_{14}c_{23}$ for the Pfaffian.
For independent $C,D$, put $b=p(C+D)-p(C)-p(D)$. The necessary test is

$$
b^2-4p(C)p(D)\ge 0.
$$

Indeed, a negative discriminant would make the binary quadratic
$p(xC+yD)$ definite. By changing basis in the pencil we may arrange
that it equals $\pm(x^2+y^2)$. Regard the matrices as alternating
forms. Over the complex numbers $C+iD$ has rank two since its
Pfaffian vanishes and it is nonzero. Thus it is $a\wedge b'$ for two
complex covectors. Its wedge with its conjugate is
$C\wedge C+D\wedge D\ne0$. The real and imaginary parts of the two
covectors therefore form a real basis. In this basis the two forms
are $K_{13}-K_{24}$ and $K_{14}+K_{23}$, both killed by the same
cross-product projection used above. After the corresponding real
congruence we would have only 15 terms to supply 32 negative
eigenvalues, an impossibility. This argument also covers pencils of
negative Pfaffian since the basis change can reverse orientation.

## The splitting obstruction

Suppose a nonscalar real symmetric operator $S$ on the columns commutes,
after tensoring with $I_4$ on the left, with every $B_L$. Choose a
proper eigenspace of dimension $d$ and its orthogonal complement.
Each $B_L$ is block diagonal on the resulting two spaces. Restricting
the identity gives the required smaller identities, because the column
factor on the left is the identity. Ranks add across the two blocks.
Consequently

$$
g\ \ge\ g_*\ \ge\ g(d)+g(4-d)\ \ge\
\begin{cases}19&d=1,3,\\18&d=2.\end{cases}
$$

This argument requires a common splitting. Restricting an arbitrary
wedge separately to both summands could count the same product twice.

For an orthogonal column symmetry $Q$, take $S=(Q+Q^T)/2$.
At cost 17 it must be scalar. A permutation fixes the all-ones vector,
so the scalar must be one. Orthogonality then gives $Q=I$ by expanding
$(Q-I)^T(Q-I)$. Splitting into *all* eigenspaces gives a
stronger conclusion for translations. For a four-cycle the eigenspaces
of $S$ are the constant line, the alternating line and the real
frequency plane. The cost is at least $6+6+9=21$. For the regular
Klein four action the four simultaneous real character spaces are
lines. The cost is at least $4\cdot6=24$, attained by changing to
the orthogonal character basis and computing each column separately
with six off-diagonal products. These are the two regular abelian
translation groups on four columns.

| Column permutation | Multiplicities for $S$ | Lower bound |
| --- | --- | ---: |
| Transposition | 3, 1 | 19 |
| Two disjoint transpositions | 2, 2 | 18 |
| Three-cycle | 2, 2 | 18 |
| Four-cycle | 1, 2, 1 | 21 |

## Why only one circle can remain

Let $D$ be the real algebra of column operators commuting with every
grouped skew matrix in the sense above. It contains the identity and
is closed under transpose. At cost 17 every symmetric element is
scalar. For nonzero $T\in D$, $T^TT$ is therefore a positive scalar
multiple of the identity, so $T$ is invertible.

Choose a rank-four output line. Its grouped matrix has rank two.
Its image is a real plane preserved by every $I_4\otimes T$. Evaluation
on any fixed nonzero vector in this plane injects $D$ into the plane,
since every nonzero element is invertible. Thus $\dim D\le2$.
If a nonscalar element exists, subtract its symmetric part and normalize.
This gives a skew $J$ with $J^2=-I$. Now $D$ is exactly the real span
of $I,J$, and its orthogonal elements are the circle
$\cos(\theta)I+\sin(\theta)J$.

In this case identify the columns with $\mathbb C^2$ using $J$.
Each $B_L$ becomes a skew-Hermitian eight-by-eight matrix with complex
rank half its real rank. Multiply by $i$ and use the Hermitian spectral
decomposition, absorbing the signed eigenvalues into $C_t$. We obtain

$$
\sum_{i<j} K_{ij}\otimes(iK_{ij}\otimes I_2)
=\sum_{t=1}^{17} C_t\otimes z_t z_t^*,\qquad z_t\in\mathbb C^8.
$$

Conversely, multiplying the second factor by $-i$ and realifying
recovers the real identity with 17 simple wedges. This equivalence
uses real $C_t$ throughout.

## What would improve the recursive ratio?

With Strassen as the general multiplier, a scheme with $g$ general
and $q<49$ Gram products has limiting ratio $g/(49-q)$. To beat
$18/35$ with 17 general products requires $q\le15$. At 15 the ratio
is exactly one half. With 18 general products the target is $q\le13$.
An exact skew decomposition alone supplies no such bound on $q$.

Run ``python3 gram/check_columns.py`` from the repository root for the
integer matrix checks and the permutation enumeration. The argument
about arbitrary real operators is proved above, independently of that
finite enumeration.

## Numerical exploration of the circle

Run from this directory with NumPy and SciPy. Set the linear algebra
thread count to one for these small systems.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 circle_search.py --rank 17 --starts 16 --steps 3000
python3 circle_search.py --rank 18 --starts 16 --steps 3000
~~~

For each iterate normalize the complex vectors and solve for all six
real coefficient columns by least squares on stacked real and imaginary
entries. Optimize the squared residual with L-BFGS, checking the analytic
directional derivative against a centred difference at each start.
The program saves factors below an absolute residual of 0.00001 for
further examination. Only an exact identity would qualify as a solution.

Across seeds 0 through 15 the smallest relative Frobenius residuals
were [0.00892 at 17](circle-17.jsonl) and [0.00178 at 18](circle-18.jsonl).
The corresponding maximum absolute coefficients were about 1393 and
133. The logs include all starts, including abnormal termination.
Neither search found a solution. The published Gram-18 construction
has no requirement to lie in this circle family. These numerical
results imply no lower bound.
