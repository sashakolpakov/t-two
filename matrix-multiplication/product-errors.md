# A sharp error bound that survives every real matrix scheme

Fix a real bilinear algorithm $G$ for any nonempty rectangular matrix product. Assume exact linear combinations, with a separate real relative error of magnitude at most $\epsilon$ in each input-dependent real product. Use Frobenius norms. Write $P$ for [the three projected products](retained-advantage.md#an-order-preserving-reduction-for-large-rectangular-gemms) at $c=1/\sqrt3$, and $H$ for Gauss 3M.

**Theorem.** At equal real product count, the worst possible absolute error for unit inputs is

$$
\epsilon\sqrt3\,E(G) \quad\text{for }G\otimes P,\qquad
3\epsilon\,E(G) \quad\text{for }G\otimes H .
$$

The ratio $1/\sqrt3$ holds for every size, shape and recursion depth. The first constant is optimal among all choices of a real three-product bilinear formula for scalar complex multiplication tensored with $G$. The error model allows the signs to be chosen independently. It isolates product perturbations. It excludes errors from packing, linear combinations, coefficient rounding, accumulation and fused instructions. Measured device error need not improve by this ratio.

## Definition and lower bound

Pair the output with a real dual array. For any bilinear formula $F$ with trilinear representation $\sum_i u_i\otimes v_i\otimes w_i$, put

$$
E(F)=\max_{\|A\|=\|B\|=\|C\|=1}
\sum_i |u_i(A)v_i(B)w_i(C)|.
$$

By duality, $\epsilon E(F)$ is exactly the largest error in the stated model. Choose each sign to align with the dual test. For $G\otimes F$, the errors may vary across both indices. Testing separable unit vectors gives $E(G\otimes F)\ge E(G)E(F)$.

Represent unit vectors in $\mathbb R^2$ by phases. Scalar complex multiplication with the Euclidean output pairing has tensor $T(\alpha,\beta,\gamma)=\cos(\alpha+\beta-\gamma)$. Its squared Frobenius norm is four and its spectral norm is one. In any three-term decomposition into unit directions with nonnegative weights $\lambda_i$, taking the inner product with $T$ gives $4\le\sum_i\lambda_i$. Pick a term of weight $\lambda\ge4/3$ with directions $a,b,c$.

Flip the sign of that term alone. Test at $(a+t,b+t,c-t)$ for $t=\pm\pi/6$. The two original tensor values are opposites, so choose the nonpositive one. The signed sum there is

$$
T(a+t,b+t,c-t)-2\lambda\cos^3(t)\ \le\ -\sqrt3.
$$

Its absolute value is bounded above by the sum of the individual absolute values. Thus $E(F)\ge\sqrt3$ for every real three-product decomposition $F$ of $T$.

## Upper bound for the projected sections

The projected formula is [Dai and Lim, equation (5.6)](https://arxiv.org/pdf/2207.08769#page=14). Each term of $P$ has weight $4/3$. Its unit input directions have angles $\pi/2,\pi/6,-\pi/6$ on both sides. The corresponding output directions are $\pi,\pi/3,-\pi/3$. Each triple consists of lines spaced by $\pi/3$.

For a complex unit array $A=X+iY$, write $x_j=\|X\cos\theta_j+Y\sin\theta_j\|$ for such a triple. Then $x_j^2=1/2+r\cos(2\theta_j-\phi)$ with $0\le r\le1/2$, by expanding the norm and using the positive semidefinite two-by-two Gram matrix of $X,Y$. Summing over the triple gives
$$
\sum_j x_j^2=\frac32,\qquad
\sum_j x_j^4=\frac34+\frac32r^2\le\frac98,\qquad
\sum_j x_j^3\le\sqrt{\frac32\frac98}=\frac{3\sqrt3}{4}.
$$
The last step uses Cauchy–Schwarz. Define $y_j,z_j$ by projecting the second input and the output test in their respective directions. For each $j$ apply the definition of $E(G)$ to the three real projections. Hölder's inequality now yields
$$
E(G\otimes P)
\le \tfrac43 E(G)\sup\sum_j x_j y_j z_j
\le \sqrt3\, E(G).
$$
The lower bound proves equality. In particular, no multiplicativity assumption on $E(G)$ for real tensor powers is needed.

## Gauss and the four-product reference

Let $C=D+iF$ be the unit output test. Write $p=\|D-F\|$, $r=\|D+F\|$, $q=\|F\|$. For Gauss, bound $\|X+Y\|$ by $\|X\|+\|Y\|$ on both inputs and apply $E(G)$ to each real product. The result divided by $E(G)$ is bounded by the operator norm of
$$
\begin{pmatrix}p+q&q\\q&r+q\end{pmatrix}
$$
acting between the unit vectors of real and imaginary part norms. This matrix is positive semidefinite. With $s=(p+r)/2$ and $d=(p-r)/2$ we have $s^2+d^2=1$. The largest eigenvalue satisfies
$$
s+q+\sqrt{d^2+q^2}\le 1+s+\sqrt{2-s^2}\le3 .
$$
Taking both scalar input phases $\pi/4$ and the output test phase $\pi/2$ gives summands of absolute sizes $1/2,1/2,2$, attaining the bound on separable inputs.

For ordinary four-product complex multiplication the corresponding factor is $\sqrt2$. The two real-part contributions sum to at most $E(G)\|D\|$ by Cauchy–Schwarz on the two pairs of input norms. The two imaginary-part contributions sum to at most $E(G)\|F\|$ in the same way with the second input swapped. Taking all three phases $\pi/4$ attains the upper bound.

## Why the geometry is forced at equality

Any optimal three-term formula must have all weights $4/3$ by the sign-flip bound. Its normalized terms attain spectral pairing one with $T$, since their weighted pairings sum to four. Therefore $c_j=a_j+b_j$ modulo $2\pi$. Expand each summand as a product of three cosines. The frequencies $(1,-1,1)$, $(-1,1,1)$ and $(1,1,1)$ are absent in $T$. Substituting the phase condition, their vanishing gives
$$
\sum_j e^{2ia_j}=\sum_j e^{2ib_j}=\sum_j e^{2ic_j}=0.
$$
Three unit complex numbers summing to zero must be equally spaced. Hence all three slots have precisely the equally spaced projective directions used in the upper bound, up to rotations and order. The elliptic projection realizes these directions. The proof only uses the resulting linear forms.

## Mean-square error at any depth

The [full GPU trials](vendor-check.md) suggest a separate question.
For the same real schedule, three-point coordinates gave about 18%
less relative Frobenius error than Gauss. A random product-error
model predicts that ratio independently of the matrix size.

Take independent input vectors $A,B$ with zero mean and identity
covariance in real coordinates. Normalize a decomposition as
$\sum_i \lambda_i u_i\otimes v_i\otimes w_i$ with all factors unit
vectors and $\lambda_i\ge0$. Let the relative perturbations of the
separate product terms have mean zero and common variance $\sigma^2$,
be uncorrelated across terms and be independent of the inputs. Keep
all linear maps exact. Define $J(F)=\sum_i\lambda_i^2$. Then
$$
 \mathbb E\|\Delta F\|_F^2=\sigma^2 J(F),\qquad
 J(G\otimes F)=J(G)J(F).
$$
Indeed the cross terms vanish after conditioning on the inputs.
Each remaining term uses
$\mathbb E\langle u_i,A\rangle^2=\mathbb E\langle v_i,B\rangle^2=1$
and $\|w_i\|=1$. Tensoring multiplies the weights pairwise.

For scalar complex multiplication, pairing with its target tensor gives
$4\le\sum_i\lambda_i$ by the spectral norm bound above. Hence every
three-term formula has $J\ge16/3$ by Cauchy–Schwarz. The three-point
weights are all $4/3$ and attain this bound. The Gauss weights are
$\sqrt2,\sqrt2,2$, giving $J=8$. Thus the three-point formula minimizes
the root mean square error after tensoring with **any** common real $G$.
Its ratio to Gauss is
$$
 \sqrt{(16/3)/8}=\sqrt{2/3}\simeq0.81650 .
$$
The same ratio holds if both RMS errors are divided by the common RMS
norm of the exact output. This is a ratio of second moments under a
square root. A single trial measures the error of one realized product.

There is a cost to the particular real seven-product basis. For a rank
term with coefficients in $\{0,1,-1\}$, its squared weight is the product
of the three support sizes. Reading the [transported maps](tile_maps.py)
gives $4,1,4,4,8,27,8$ and therefore $J=56$. The [standard Strassen
maps](blocked_bench.py) give $8,4,4,4,4,4,4$ and $J=32$. With three
layers and a common real leaf the predicted RMS ratio is
$(56/32)^{3/2}\simeq2.315$. The measured relative-error ratios at
4,096, 6,144 and 8,192 are close to 2.31. Shorter addition tapes can
therefore accompany larger error amplification.

These calculations explain two empirical regularities under explicit
hypotheses. Device rounding also occurs in the linear maps, constants
and accumulations. No independence assumption for actual MPS errors
was verified.
