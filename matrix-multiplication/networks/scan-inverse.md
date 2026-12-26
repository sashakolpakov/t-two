# Recovering the products from an overlapping ball scan

Suppose a solver has produced a field of local masses on the space of tensor coefficients. Can we extract its multiplication algorithm without knowing the number or locations of the products? For a positive measure with finite support on unit tensors, exact polynomial integrals of **one full scan field at one known radius** suffice. The scan balls may overlap.

Write $\mu=\sum_i w_i\delta_{u_i}$, where the $u_i$ are distinct unit tensors in $\mathbb R^D$ and $w_i>0$. The observed field is $g(x)=\mu(B_s(x))/|B_s|$ for fixed $s>0$. For a test polynomial $f$, its measured integral is

$$
\int f(x)g(x)\,dx=\sum_i w_i\,\mathbb E f(u_i+Y),
\qquad Y\ \text{uniform in }B_s(0).
$$

The field retains the centers at which local masses were observed. A scalar scan energy integrates over those centers, and the target tensor specifies just the first moment of $\mu$. For example, independent orthogonal changes of the three matrix index bases can move a classical multiplication algorithm while preserving its target and all scalar scan energies. Recovery from the field therefore answers a different inverse question from finding a minimizing measure given the target. [T-two's field and variational problem](continuum.md)

## Remove the ball average

Fix $a\ne0$ and set $C_k=\mathbb E(a\cdot Y)^k$. Symmetry gives zero odd moments and $C_0=1$. The cross-sectional density in direction $a$ is proportional to $(1-t^2)^{(D-1)/2}$ on $[-1,1]$ after rescaling by $s\|a\|$. Integrating by parts gives

$$
C_{2h}=C_{2h-2}\,(s\|a\|)^2\frac{2h-1}{D+2h}.
$$

With $z_i=a\cdot u_i$, let $M_k=\sum_i w_i z_i^k$ and $L_k=\sum_i w_i u_i z_i^k$. Measure the scalar and vector integrals $G_k=\int(a\cdot x)^k g(x)\,dx$ and $J_k=\int x(a\cdot x)^k g(x)\,dx$. Binomial expansion and rotation symmetry give

$$
\begin{aligned}
G_k &= \sum_{h=0}^k {k\choose h}C_{k-h}M_h,\\
J_k &= \sum_{h=0}^k {k\choose h}
\left(C_{k-h}L_h+\frac{a}{\|a\|^2}C_{k-h+1}M_h\right).
\end{aligned}
$$

The radial term in the second equation follows from $\mathbb E[Y(a\cdot Y)^l]=a C_{l+1}/\|a\|^2$. Both systems have unit diagonal and can be solved in increasing order.

## Discover the count and recover the centers

Build the Hankel matrices $H_d=(M_{i+j})_{0\le i,j\le d}$. A polynomial with coefficients $v$ has quadratic form $v^TH_dv=\sum_i w_i v(z_i)^2$, using $v(z)$ for its evaluation. Consequently the first singular matrix occurs at $d=r$, the number of distinct projected nodes. Its monic null polynomial is $P(z)=\prod_{j=1}^r(z-t_j)$. This determines the nodes without an input support size. The implementation finds the same first dependence by orthogonalizing univariate polynomials. It needs scalar moments through degree $2r$ and mixed moments through degree $r-1$.

For each real root $t_j$, expand $P(z)/((z-t_j)P'(t_j))=\sum_k c_{jk}z^k$. The mass and barycentre of that projected packet are

$$
m_j=\sum_k c_{jk}M_k,\qquad
b_j=\frac1{m_j}\sum_k c_{jk}L_k.
$$

There is a certificate for termination. Since the original locations are unit vectors, $1-\|b_j\|^2$ is exactly the conditional mean squared distance to $b_j$. A zero value certifies that the entire packet is the single atom $b_j$. A positive value detects a collision even when the number of original atoms is unknown. In that case repeat with another direction. A deterministic sequence that eventually splits every pair is $a(t)=(1,t,\ldots,t^{D-1})$, $t=1,2,\ldots$. Each pair collides only at the finitely many roots of a nonzero polynomial. Thus the procedure halts for every finite positive measure on the unit sphere. The algebraic root step is exact over an exact coefficient field with real root isolation. Conditioning with inexact moments is a separate question.

This uses classical Prony reconstruction of finitely supported measures. Projection followed by linear systems is also used in multivariate exponential analysis. Here the first mixed moments attach each full tensor location to its projected root, and the unit sphere supplies the collision test. [Kunis et al., *A multivariate generalization of Prony's method*](https://arxiv.org/abs/1506.00450) · [Cuyt and Lee, *Multivariate exponential analysis from the minimal number of samples*](https://doi.org/10.1007/s10444-017-9570-8)

## Three-by-three multiplication

Rotate one of the three index bases of the classical trace formula by a rational orthogonal matrix whose first two rows begin $(3/5,4/5)$ and $(-4/5,3/5)$. This yields 27 unit-weight atoms in $D=9^3=729$, including non-coordinate simple tensors. The atoms form an orthonormal family, so all pairs of radius-one balls overlap with positive volume. The acquisition routine integrates the measured field against the test polynomials exactly by summing the integrals over translated balls. The decoder receives only those integrals, the projection, and the radius.

An all-ones projection produces three packets and fails the unit-norm test. A second, fixed-seed integer projection recovers the 27 locations and weights exactly, with no rank or support supplied. For a recovered atom $u$ choose any nonzero entry $u_{i_0j_0k_0}$. The three slices $u_{ij_0k_0}$, $u_{i_0jk_0}$ and $u_{i_0j_0k}/u_{i_0j_0k_0}^2$ give the gate’s two input forms and its output test form. Taking their tensor product checks simplicity. The verifier extracts all 27 gates, compares the recovered measure with the generating one and checks every coefficient of $\operatorname{tr}(ABC)$. This experiment uses exact scan integrals. It recovers the algorithm encoded in the field. Selecting a field from the tensor alone requires an additional construction.

Run `python3 -B scan_inverse.py` with SymPy installed. The checker uses rational projected roots for this fixture. The real-root argument above gives the general result. [Executable check](scan_inverse.py)
