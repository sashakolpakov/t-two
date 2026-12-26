# What a single resolution hides

[Continuous model](continuum.md) · [Interactive diagram](resolution.html) · [Exact checks](continuum.py)

Hold the moment fixed at the real two-by-two multiplication tensor $T(A,B,C)=\mathrm{tr}(ABC)$. The distribution $\mu$ can be any positive finite measure on the unit simple tensors in $\mathbb R^{64}$. Both signs are present as distinct points. The question here concerns just one radius, without a charge on the total mass.

$$
 M_{p,\varepsilon}=\min_{\int u\,d\mu=T}
 \frac1{|B_\varepsilon|}\int_{\mathbb R^{64}}\mu(B_\varepsilon(x))^p\,dx,
 \qquad 0<p<1.
$$

## 1. Three regimes

Let $p$ and $\varepsilon$ tend to zero along any sequence such that $\varepsilon^{-p}\to r\in[1,\infty]$. Then

$$
 \boxed{\displaystyle\lim M_{p,\varepsilon}=
                 \min\{2r^3,\ 2r^2+2,\ 7\}.}                           \tag{1}
$$

The transitions occur at $r^3=r^2+1$ (the root above one is about 1.46557) and $r=\sqrt{5/2}$ (about 1.58114). For $r>\sqrt{5/2}$, every minimizer on the sequence eventually consists of precisely the seven balanced Strassen terms, up to the symmetries described in [the main notes](continuum.md). The limiting value at a tie makes no uniqueness claim.

For example, $\varepsilon=p^2$ gives 2. Taking $\varepsilon=(2/3)^{1/p}$ gives 6.5. Taking $\varepsilon=2^{-1/p}$ gives 7. The first two numbers describe the meter. Computing an exact product from either of the first two constructions requires more scalar multiplications than its apparent cost.

### Upper bounds by actual measures

Seven fixed separated terms give the bound 7. Here is why two apparent points suffice at coarse resolution. Let $a,b,c$ be unit vectors in the three factor spaces. Put $h=p\varepsilon$. For every simple tensor $x\otimes y\otimes z$ use

$$
 \frac{1}{8h^3}\sum_{\alpha,\beta,\gamma=\pm1}
 \alpha\beta\gamma\,(a+\alpha hx)\otimes(b+\beta hy)\otimes(c+\gamma hz).
$$

Expanding shows this equals the desired tensor exactly. Apply the rule to each of the eight entries in the trace sum. Normalize each term, putting its sign into its unit direction and its length into its positive mass. They lie within $O(h)$ of two antipodes. Each group has mass $O(h^{-3})$. Its scan fits into a ball of radius $\varepsilon+O(h)$, so costs at most $(1+O(p))^{64}O(h^{-3})^p$. Since $p^{-p}\to1$, the bound is $2r^3$.

For the intermediate bound take $a,b,c$ representing $A_{00},B_{10},C_{11}$, with indices starting at zero. Each of these occurs in two of the eight monomials and no two occur together. For those six monomials keep the chosen factor and take the centered difference only in the other two. For example, for $a\otimes y\otimes z$ use

$$
 \frac{1}{4h^2}\sum_{\beta,\gamma=\pm1}\beta\gamma\,
                 a\otimes(b+\beta hy)\otimes(c+\gamma hz).
$$

The two monomials $A_{01}B_{11}C_{10}$ and $A_{10}B_{00}C_{01}$ remain intact. We now pay $2r^2+2$. These are witnesses for upper bounds. The choice of coordinates in a witness is free, and no such restriction occurs in the lower bound.

### Finite scale checks

The [program](continuum.py) checks the two expansions at three rational steps, the seven-term formula and the tangent minor. Its [output](continuum.json) includes these finite upper bounds. Use $h=p\varepsilon/128$ and $\varepsilon=r^{-1/p}$ for $r>1$, with $\varepsilon=p^2$ at $r=1$. Each of the $d$ perturbed unit factors moves at most $2h$ on normalization. A group of $a$ monomials therefore costs at most $(1+dp/64)^{64}[(a/2)((1+h)/h)^d]^p$ at each pole. For this bound we use $h\le p/128$ in the numerator and evaluate logarithms to avoid underflow.

| $r$ | Limiting witness | $p=10^{-3}$ | $p=10^{-4}$ | $p=10^{-5}$ | Limit |
|---|---|---:|---:|---:|---:|
| 1 | Cubic difference | 2.168985 | 2.020471 | 2.002453 | 2 |
| 1.2 | Cubic difference | 3.595839 | 3.472133 | 3.457849 | 3.456 |
| 1.5 | Quadratic difference and two terms | 6.621390 | 6.514072 | 6.501613 | 6.5 |
| 1.7 | Balanced seven | 7.003630 | 7.000363 | 7.000036 | 7 |

The numbers are rounded evaluations of bounds. The proof below rules out better **limiting** costs. There is no numerical claim of global optimality at the individual finite scales.

### What can be hidden in one ball?

Every minimizer has at most $D=64$ atoms by strict concavity, as proved in the main notes. Group atoms by chains of overlapping open balls. Each group has diameter at most $2D\varepsilon$ and costs at least its mass raised to $p$. In this proof every constant in $O(\cdot)$ may depend on $D$.

A group with mass $M$ has moment

$$
                 M\bar a\otimes\bar b\otimes\bar c + O(M\varepsilon^2).
                                                                    \tag{2}
$$

Take unit factors for an anchor, orient each nearby simple tensor's factors toward the corresponding anchor factors, and average the factors separately with mass weights. These orientations are possible since the product of the three inner products is positive and close to one. Each factor differs from its anchor by $O(\varepsilon)$. Its average has norm $1-O(\varepsilon^2)$. Expansion about the three averages kills the linear fluctuations. What remains has at least two fluctuating factors, proving (2). This cancellation is responsible for the square in (1).

Project all three factors orthogonally off three fixed lines. If the normalized averages have distances $d_i$ to these lines, the error term of (2) after projection is

$$
             O\big(M\varepsilon^2(\max_i d_i+\varepsilon)\big).        \tag{3}
$$

Indeed every quadratic fluctuation leaves one average factor. With the three lines equal to the three average directions only the cubic fluctuation survives.

### Lower bound

Pass to a subsequence realizing the lower limit, with a fixed number of groups in descending mass order and each $M_i^p\to z_i$. This is possible by the seven-term upper bound. Pad the list by zeros. The limit is at least $\sum z_i$. A group with $z_i<1$ disappears in norm. We will repeatedly use the fact that $u^p$ with limit strictly less than one forces $u\to0$.

If $r=1$, cost strictly below 2 permits at most one group that does not disappear. Its mass stays bounded by (2) and the fixed total moment. It would yield a rank-one tensor in the limit. This is impossible.

Suppose $r>1$ and the limit were strictly below the right hand side of (1).

* If $z_1<r^2$, then $M_1\varepsilon^2\to0$. By (2) every group is a single simple tensor up to a vanishing error. There can be at most six groups with $z_i\ge1$. This contradicts [border rank seven](https://arxiv.org/abs/1305.0779). This argument also covers $r=\infty$.
* Otherwise $z_1\ge r^2>1$. The largest mass diverges. The norm of its group moment is asymptotic to that mass, so cancellation forces $z_2=z_1$. The inequality $3r^2\ge\min(2r^3,2r^2+2)$ excludes a third such group. Also $z_1<r^3$, and there is room for at most one further group with $z_i\ge1$.

Write $M=M_1$, $L=M_3$ (zero if absent). Then $M_2/M\to1$ by the triangle inequality and the facts that $L=o(M)$ and all later groups vanish. In particular

$$
 M\varepsilon^3\to0,\qquad L\varepsilon^2\to0,\qquad
 E=1+M\varepsilon^2,\quad
 E^2/M\to0,\qquad EL/M\to0.                                             \tag{4}
$$

We must allow $L$ itself to grow. Use the three mean directions of the first group as the lines in (3). Call the distances of the second group's normalized mean factors to the corresponding lines $d_i$, and the third group's $e_i$. Set $e_i=0$ for an absent third group.

Project off the first line in mode $i$ only, then off the first lines in modes $i,j$ together, with $i\ne j$. The first mean product vanishes under either projection. Use (2), the bounded target, and the triangle inequality, isolating the second group in the first projection and the third group in the second. This gives

$$
 M d_i\le C(E+L e_i),\qquad
 L e_i e_j\le C(E+M d_i d_j).
$$

Multiply the first estimates, divide by $M$ and substitute the second. We obtain

$$
 M d_i d_j\le C'\left(E^2/M+EL/M+(L/M)M d_i d_j\right).
$$

Absorb the last term since $L/M\to0$. Thus $M d_i d_j\to0$. Moreover $M\varepsilon^2\max d_i=O(\varepsilon^2(E+L))\to0$.

Now project off all three lines at once. The first two groups go to zero by (3), (4) and the pair bounds. The third contributes at most one simple tensor up to vanishing error by (2). Pass to a converging subsequence of the three lines. As the rank-at-most-one cone is closed, the restriction of $T$ to the three limiting hyperplanes would have rank at most one.

Every three-dimensional subspace of two-by-two real matrices contains an invertible matrix. The determinant is a form of signature $(2,2)$, so a totally null subspace has dimension at most two. Fix such an invertible first matrix in the first hyperplane. The bilinear pairing of the other two matrices has rank four before restriction. Restricting each side to a hyperplane loses at most two ranks in total. Rank at least two contradicts the previous paragraph. This proves (1).

## 2. Why seven means seven in the fine regime

The preceding argument gives more than a limiting score. Suppose $r>\sqrt{5/2}$. For any sequence of minimizers the large-mass alternative $z_1\ge r^2$ is impossible, since the proof excluding it needs only cost strictly below $2r^3$ and $2r^2+2$, both now larger than 7. Consequently (2) approximates every group by a single term. The distance from $T$ to rank at most six is positive, so the seventh group mass is bounded below by a constant independent of the sequence. More explicitly, otherwise the first six mean products would approach $T$.

The seven-term competitor gives cost at most $7+O(p)$. The first seven groups therefore have masses bounded above as well. Indeed $M_1^p\le7+O(p)-6M_7^p\le1+O(p)$. All later groups have total mass $\tau$ with $\tau^p=O(p)$. Thus the first seven groups are compact, and every limiting seven-term representation is exact.

We use the following local fact about the real seven-term problem. Seven nonzero simple terms close to an exact solution with sum error $q$ can be corrected to an exact solution by moving the terms by $O(q)$. A verification follows below.

Collapse the first seven groups onto their heaviest atoms, retaining the seven group masses. Let $w_i$ be an atom mass and $d_i$ its distance to its anchor. Put $q=\tau+\sum_{\rm first\ seven} w_i d_i$. This bounds the moment error and tends to zero. We claim a one-scale estimate

$$
 E_{p,\varepsilon}\ge\sum_{j=1}^7 M_j^p+\tau^p+
             c\sum_{\rm first\ seven} w_i\min(1,d_i/\varepsilon).       \tag{5}
$$

For one group set $f(x)=\mu_{\rm group}(B_\varepsilon(x))/M_j$. For $0\le f\le1$ we have $f^p-f\ge(1-p)f(1-f)$ by the tangent inequality for $f^{1-p}$. Integrating $f(1-f)$ gives the sum over ordered pairs of their relative mass products times the fraction of one ball missed by the other. For two equal balls displaced by $d$ this fraction is at least $c_D\min(1,d/\varepsilon)$. Slice along the displacement through the central transverse disk of radius $\varepsilon/2$. Each chord loses at least $\min(d,\varepsilon)$ there. Keep the pairs with the anchor, of relative mass at least $1/D$. The group masses lie in a fixed compact subinterval of $(0,\infty)$. This proves (5).

The excess in (5) is at least a constant times $q$ since $d_i\le2$ and $\tau\to0$. Correct the collapsed head by the local fact. Changing its seven masses costs at most $O(pq)$ because their sizes stay away from zero. Subadditivity gives an exact competitor of at most that extra cost. For small $p$, minimality forces $q=0$. The support therefore consists of seven separated atoms. Their energy is exactly the power sum and the [equiangular argument](continuum.md) applies. This proves eventual selection without a mass penalty in this regime. The argument by subsequences rules out a sequence of exceptions, without specifying a numerical threshold for finite $p$.

### Checking the local fact

The sum map from seven nonzero simple tensors to $\mathbb R^{64}$ has a 70-dimensional domain. At the coordinate example in [the main notes](continuum.md) its derivative has rank 61. Here is a reproducible minor. Use $u_1=(1,0),u_2=(0,1),u_3=(1,1)$. Work with the matrices in the trace pairing, flatten each matrix by rows, and order the six permutations lexicographically after the central triple. In each term replace one factor in turn by each of the four coordinate matrices. For the second and third factors skip the unit at their first nonzero entry. These ten directions span the tangent space per term. Signs of whole columns are irrelevant. With zero-based numbering drop rows $21,42,63$ and columns $43,54,55,60,63,65,66,67,69$. The determinant left over is $\pm 1$, computed by [integer elimination](continuum.py).

The three independent projective basis changes have dimension nine and preserve the sum. The labeled stabilizer is discrete because each plane has three distinct lines fixed by a stabilizer. Thus the derivative rank is exactly 61. By [de Groote's classification](https://doi.org/10.1016/0304-3975(78)90045-2) it is the same at every exact real seven-term solution. More explicitly the basis changes act by invertible maps on the domain and target, and term permutations are harmless.

Project the sum error to 61 independent coordinates. By the submersion theorem the local zero fiber of those coordinates is a smooth nine-dimensional manifold. It contains the nine-dimensional orbit of exact solutions through the point, hence a whole neighborhood in that fiber is exact. Setting the error coordinates to zero in a smooth local chart gives the stated linear correction estimate. Compactness or a subsequence near a fixed solution suffices for (5).

## 3. A logarithmic description in any dimension

There is a way to retain the geometry of the scales without committing to a set of measurements. Use the same positive, oriented model for any nonzero real tensor in dimension $D$. For $1\le k\le D$ let $S_k$ consist of positive tuples $(d,m_1,\ldots,m_k)$ with the following property. The tensor is an exact sum of at most $D$ weighted unit simple tensors, partitioned into $k$ nonempty packets of diameter at most $d$. The mass of packet $i$ is **at most** $m_i$. No separation between packets is required. These are semialgebraic sets by projection. The upper bounds on masses let us record vanishing terms without needing infinite coordinates.

Let $\mathcal L_k$ be the set of finite limits of $p_j\log(d,m_1,\ldots,m_k)$ with $p_j\downarrow0$ and tuples in $S_k$, taking logarithms coordinatewise. These are logarithmic limit sets, or non-Archimedean amoebas. Their polyhedral structure follows from [Alessandrini's theorem for real semialgebraic sets](https://arxiv.org/abs/0707.0845). The following variational formula uses only the defining limit and semialgebraicity.

For $p\log(1/\varepsilon)\to\lambda\in(0,\infty)$,

$$
  \lim M_{p,\varepsilon}
   = \inf_{1\le k\le D,\ (-\lambda,y)\in\mathcal L_k}\ \sum_i e^{y_i}.  \tag{6}
$$

**Lower estimate.** On a subsequence realizing the lower limit take the overlap groups of a minimizer, with $d=2D\varepsilon$. Their powers are bounded. Replace each mass smaller than $\exp(-K/p)$ by this upper bound. This adds at most $D e^{-K}$ to the powered sum. Pass to a subsequence with fixed $k$ and convergent scaled logarithms. The resulting point is in the required slice. Let $K$ grow.

**Upper estimate.** Dilate a candidate point of $\mathcal L_k$ by $1+\delta$ with $\delta>0$, so its first coordinate is strictly below $-\lambda$. The limit sets are cones by rescaling $p_j$. Enclose the dilated point in an arbitrarily small open box with rational endpoints and first coordinate still strictly below $-\lambda$. There are tuples with scaled logarithms in this box for **every** sufficiently small $p$. In fact put $t=e^{-1/p}$. The box inequalities become upper and lower bounds by rational powers of $t$, hence semialgebraic for $t>0$. The set of feasible $t$ is semialgebraic, accumulates at zero, and therefore contains an interval $(0,t_0)$. The packet diameters are now $o(\varepsilon)$. Each scan is supported on a ball of radius $\varepsilon+d$, and subadditivity gives an upper bound $(1+d/\varepsilon)^D\sum m_i^p$. Shrink the box and let $\delta\downarrow0$. This proves (6).

The formula separates the algebraic question of which collisions can occur from the cost assigned to their rates. On a single polyhedral cone the remaining minimization on a slice is convex. Describing those cones from the multiplication tensor without solving a comparably large elimination problem remains open.

### A boundary check for general three-factor tensors

With $R$ the real rank and $\underline R$ the Euclidean real border rank, the same upper and lower arguments give, for every non-simple three-factor tensor and $1<r<\infty$,

$$
 \min(\underline R,2r^2)\ \le\ \lim M_{p,\varepsilon}
 \ \le\ \min(R,2r^3).
$$

Indeed (2) either replaces every packet to vanishing error or at least two large packets are needed for cancellation. The cubic construction always applies. At $r=1$ the limit is 2 for every non-simple tensor. At infinite $r$ the lower and upper estimates give the two ranks, which need not coincide. For the two-by-two case the extra argument using hyperplane restrictions closes the gap throughout. A related question for larger orders is how the ranks of these restrictions constrain collisions of three or more large packets.

These are statements about the chosen ambient balls and the two orientations of the simple tensors. Identifying antipodes while permitting signed weights inside a packet would change the problem. In particular the two cancelling clusters could be counted as one.
