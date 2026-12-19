# Fourier modes on a cyclic translation orbit

Choose a point $P$ on a complex genus-one torsor and a translation $T$ of exact order $n$ in its Jacobian. Label the samples $P+xT$ by $x\in\mathbb Z/n$. With $\zeta=e^{2\pi i/n}$, write $\chi_r(x)=\zeta^{rx}$. The calculations below take place in the space of functions on these $n$ samples.

## Independent characters and the shared middle index

A translation-invariant kernel has the form $K(x,y)=f(x-y)$. Composition convolves the functions, so in the Fourier basis the $n$ modes multiply independently, using $n$ scalar products. This computes the product of two circulant matrices. For arbitrary kernels the Fourier basis of **matrix units** is

$$
U_{rs}(x,y)=n^{-1}\chi_r(x)\chi_{-s}(y).
$$

The sum over the shared sample $y$ gives $U_{rs}U_{tu}=\delta_{st}U_{ru}$. The $n^2$ units span all kernels by Fourier inversion in each index. The circulants span just the $n$ units $U_{rr}$. For instance, $U_{01}U_{12}=U_{02}$ while the reverse product vanishes for $n\ge 3$. Multiplying the coefficient arrays entrywise loses the first of these products. Keeping every mode and contracting the middle index gives the ordinary $n^3$ scalar-product terms.

On the $d$-fold product of the orbit, a character has label $\alpha\in(\mathbb Z/n)^d$. The full trace matches middle labels component by component and gives matrix units for dimension $n^d$. Restricting to the diagonal sample $(x,\ldots,x)$ keeps only $\sum_i\alpha_i$ modulo $n$, merging $n^{d-1}$ distinct modes per retained label. Already at depth two, $(1,0)$ and $(0,1)$ coincide on the diagonal but differ at $(1,0)$. The full normalized middle trace pairs them to zero while the diagonal normalized trace pairs them to one. Any encoding that drops these multiplicity labels and retains only the total character loses inputs even for multiplication by the identity.

## A twisted product that represents every matrix

On sample-coordinate vectors, set $Se_j=e_{j+1}$ and $Ze_j=\zeta^j e_j$, with all indices modulo $n$. Here $S$ translates the orbit and $Z$ multiplies by a character in the chosen coordinates. The projective representation $W_{ab}=S^aZ^b$ of $(\mathbb Z/n)^2$ satisfies

$$
W_{ab}W_{cd}=\zeta^{bc}W_{a+c,b+d}.
$$

This phase gives the finite Heisenberg multiplication law. For fixed $a$, the $n$ choices of $b$ are a Fourier basis on the $a$th cyclic matrix diagonal. Consequently the $W_{ab}$ give a basis of the full matrix algebra. If $A=\sum A_{ab}W_{ab}$ and likewise for $B$ and $C=AB$, the coefficients obey

$$
C_{k\ell}=\sum_{a,b}A_{ab}B_{k-a,\ell-b}\zeta^{b(k-a)}.
$$

Direct evaluation uses $n^4$ input-dependent products. Batch the sums using $\widetilde A_a(j)=\sum_b A_{ab}\zeta^{bj}$, which is exactly the matrix entry in row $j+a$, column $j$. The coefficient formula becomes

$$
\widetilde C_k(j)=\sum_c \widetilde A_{k-c}(j+c)\,\widetilde B_c(j).
$$

The right side uses $n^3$ products and $n^2(n-1)$ additions over all $k,j$. Coefficient input and output require two batches of $n$ forward transforms and one of $n$ inverse transforms, each transform of length $n$. FFTs cost $O(n^2\log n)$ linear operations altogether. With ordinary matrix input and output, cyclic-diagonal indexing gives the displayed sum directly. Batching therefore saves a factor $n$ against literal twisted convolution and ties the product count of direct matrix multiplication. A faster general matrix algorithm can be transported through this basis change with its own product count.

## Exact checks

At each size the checker verifies every ordered pair of Fourier matrix units, every ordered pair of clock–shift units, the tensor-square collision, and both twisted formulas against direct multiplication on a dense noncommuting input pair. It uses exact arithmetic modulo 61 with a root of verified order $n$. The identities over $\mathbb C$ follow from the derivations above. The table counts products of input-dependent scalars. [Checker](translation_modes.py)

| $n$ | Basis pairs checked per basis | Literal twisted products | Batched products | Direct matrix products | Length-$n$ transforms for coefficient I/O |
|---:|---:|---:|---:|---:|---:|
| 3 | 81 | 81 | 27 | 27 | 9 |
| 4 | 256 | 256 | 64 | 64 | 12 |
| 5 | 625 | 625 | 125 | 125 | 15 |
