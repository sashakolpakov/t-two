# Which channels does the sparsity pattern permit?

For a tridiagonal matrix times an upper triangular matrix of order three, the exact trace tensor has fourteen coordinate products. At minimum total coefficient mass, every contributing channel lies in a rectangular box of admissible index triples. Those boxes contain a two-by-two multiplication, which gives a thirteen-product algorithm once we allow greater mass. The same characterization of the minimum-mass face applies to arbitrary entry masks.

## A calibration for arbitrary masks

Let the row, inner, and column indices be $i,h,j$. Give $A,B,C$ their Frobenius metrics, permit entries only in their specified masks, and use $T(A,B,C)=\operatorname{tr}(ABC)$. To request an output entry $(AB)_{ij}$, allow the test entry $C_{ji}$. Let

$$
\mathcal P=\{(i,h,j): (i,h),(h,j),(j,i)\text{ are allowed in }A,B,C\},
\qquad N=|\mathcal P|=\|T\|_F^2.
$$

Assume $N>0$. The ambient search space is the set of all oriented unit simple tensors of the three masked matrix spaces. Take any finite positive measure $\mu$ on that set with moment $\int u\,d\mu=T$. Its total mass $H$ satisfies

$$
N=\int\langle T,u\rangle\,d\mu(u)\le H.
$$

Indeed $|\operatorname{tr}(ABC)|\le1$ for unit Frobenius factors. The coordinate atom on each admissible path attains the bound with weight one.

**All equality cases.** If $H=N$, every point of the support has contraction one with $T$. From $|\operatorname{tr}(ABC)|\le\|A\|_F\|B\|_{\rm op}\|C\|_F$ and its cyclic permutations, all three factors have rank one. Equality in the vector pairings of those rank-one factors forces them to align, with signs absorbable because the contraction is positive. The resulting atom is

$$
u=(xy^T)\otimes(yz^T)\otimes(zx^T),\qquad
\|x\|=\|y\|=\|z\|=1.
$$

If $X,Y,Z$ are the coordinate supports of these vectors, the exact condition on the atom is $X\times Y\times Z\subseteq\mathcal P$. Necessity follows by taking the three pairwise supports of the matrices. Conversely, any such box permits every aligned atom with these supports.

Regroup matrix coefficients by sending $E_{ih}\otimes E_{kj}\otimes E_{\ell m}$ to the matrix unit with row $(i,k,\ell)$ and column $(m,h,j)$. With zeros on the unused indices, this sends $T$ to the orthogonal projector onto the coordinate path space $\mathbb R^{\mathcal P}$. It sends $u$ to $vv^T$ for $v=x\otimes y\otimes z$. Thus the entire minimum-mass face consists of positive measures of admissible product vectors satisfying $\int vv^T\,d\mu=I$ on the path space. These are precisely its positive tight frames with that support condition. Every admissible $v$ actually occurs in a minimum-mass algorithm. Extend $x,y,z$ separately to orthonormal bases of their coordinate supports, use the products of those bases throughout the box, then fill the paths outside it with coordinate terms.

## What a continuous potential selects

On this face maximize $Q(\mu)=\iint\langle u,u'\rangle^2\,d\mu(u)d\mu(u')$. The regrouping gives $\langle u,u'\rangle=|\langle v,v'\rangle|^2\in[0,1]$, so $Q\le\|T\|_F^2=N$. The coordinate construction attains $N$. At equality every two points of the support are identical or orthogonal, since the nonnegative continuous integrand $\langle u,u'\rangle(1-\langle u,u'\rangle)$ must vanish on the support of the product measure. Finite dimensionality makes this support finite. Each mass is one by testing the moment against its own atom. Equivalently the vectors $v$ constitute an orthonormal product basis of the path space, and there are exactly $N$ of them. This specifies all maximizers without a list of candidate atoms.

One can make the same selection by minimizing a single continuous expression on feasible measures,

$$
H-\|T\|_F^2+
\iint\langle u,u'\rangle^2(1-\langle u,u'\rangle)^2\,d\mu(u)d\mu(u').
$$

Both summands are nonnegative, and the minimum is zero. Its two equality conditions give exactly the bases above. The potential is specified using the target, the factor metrics, and the first-moment constraint.

There is also a consequence for the separated power objective already studied in T-two. Let $n\ge2$ be the largest of the three index dimensions. Embed a finite decomposition of the masked tensor into the dense product of square order $n$ by extending its factors by zeros. Complete it with one classical unit term for each of the $n^3-N$ missing paths. The dense result then implies that for

$$
1-\frac1{(2+\sqrt2)n^3}\le p<1
$$

the least masked separated cost $\sum w_i^p$ is exactly $N$. Equality in the dense theorem requires an orthonormal product basis of the full triple-index space. Removing the added coordinate terms leaves an admissible orthonormal product basis of the path space. Every such basis attains the bound. This is an exact regime for the existing power objective. [Dense power theorem](continuum.md#the-other-end-of-the-power-scale)

## Dense, tridiagonal, and upper triangular examples

The table uses square factors of order $n$ and requests all output entries. The sets $X,Y,Z$ are nonempty. In the tridiagonal rows an admissible box must have $|i-h|\le1$ for every $i\in X,h\in Y$.

| Left times right | Number $N$ | Conditions on an admissible box |
| --- | ---: | --- |
| Dense times dense | $n^3$ | Any $X,Y,Z$ |
| Tridiagonal times dense | $n(3n-2)$ | Tridiagonal condition, arbitrary $Z$ |
| Tridiagonal times upper triangular | $(n+1)(3n-2)/2$ | Tridiagonal condition and $\max Y\le\min Z$ |
| Upper triangular times dense | $n^2(n+1)/2$ | $\max X\le\min Y$, arbitrary $Z$ |
| Upper triangular times upper triangular | $\binom{n+2}{3}$ | $\max X\le\min Y$ and $\max Y\le\min Z$ |

For example, at each inner index $h$ the number of paths for tridiagonal times upper triangular is the number of rows within distance one of $h$, multiplied by $n-h+1$. Summing gives the third row of the table, including $n=1$.

At order three those boxes provide a strict low-power alternative. For tridiagonal times upper triangular, take $X=Y=\{1,2\}$ and $Z=\{2,3\}$ in one-based coordinates. The interval tests certify all eight paths of this box. Use the balanced seven-term two-by-two formula there and the six remaining coordinate terms outside. This gives thirteen exact products, and the separated cost is

$$
6+(2\sqrt2)^p+6\left(8/(3\sqrt3)\right)^p.
$$

It is strictly below fourteen for $0<p<p_0$, where $p_0\approx0.2546409$ solves the seven-term cost equal to eight. Every discrete measure on the minimum-mass face has weights at most one by the tight-frame identity. For $0<p<1$ its power sum therefore costs at least $N$. Thus any optimal decomposition at these low powers, if attained, must leave the entire minimum-mass face. The construction gives an upper bound of thirteen on bilinear rank. [Balanced two-by-two weights](continuum.md#4-how-a-graph-appears-in-the-smallest-nontrivial-case)

## How much of a graph can be recovered?

With the named matrix coordinates, the union of all maximal admissible boxes is exactly $\mathcal P$. The exposed aligned atoms recover all these boxes by taking their coordinate supports and retaining the maximal ones. Pairwise projection of $\mathcal P$ recovers the mask edges that take part in a complete multiplication path. Entries on no complete path contribute zero to $T$ and cannot be identified from the tensor alone.

A single selected basis can have much less symmetry than the full family of minimizers. In dense order two, take $x=e_i,y=e_h$ and for each $i$ an orthonormal basis $z^{(i)}_1,z^{(i)}_2$. Use all eight triple products. The inner products vanish for pairs with different $i$ or $h$, and within each group they vanish by orthogonality of the chosen $z$ basis. If both bases are the coordinate basis, each matrix slot has four distinct projective measurement directions. If $i=1$ uses the coordinate basis and $i=2$ a rotation through $\pi/4$, the three slots have four, eight, and four directions. Even independent invertible changes of the three matrix spaces and permutations of slots preserve that multiset of counts. These are inequivalent minimizing supports of the same tensor. An orthogonal symmetry preserving all masks carries a minimizer to another one. Identifying a particular coordinate graph requires the named coordinates or additional symmetry-breaking data.
