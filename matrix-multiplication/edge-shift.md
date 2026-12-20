# A common block shear for ordinary edges

At base order $n=2d$, compose the three maps of the
[shared closing circuit](orbit-share.md) with the same change of
basis. The [resulting circuit](edge_shift.py) saves $6d^2$ additions.
It has the same number of products and fixed scales. Every signed
equality used by the ordinary paths survives. The saving at base 32 is
1,536 additions per scalar position. With child side 8 that gives
98,304 fewer additions for the real order-256 step using that base.

## The action on all three slots

Write $I=I_d$ and take
$$
 H=\begin{pmatrix}I&-I\\0&I\end{pmatrix},\qquad
 H^{-1}=\begin{pmatrix}I&I\\0&I\end{pmatrix}.
$$
For physical inputs $P,Q$ and trace test $Z$, the old formula applied
to the three conjugates evaluates
$$
 \operatorname{tr}\left(
    HPH^{-1}HQH^{-1}HZH^{-1}
 \right)=\operatorname{tr}(PQZ).
$$
Each new factor evaluates the old one on $M\mapsto HMH^{-1}$. In
particular, a pair of equal or opposite factors has the same relation
after composition. The transpose of the composed third map already
outputs the product in physical coordinates, in the usual trace order.
No input or output change of basis is run separately.

## Eight gates on an ordinary directed edge

Use the [signed block convention](zero-section.md). For one of the
physical matrices $M$, let $S=\operatorname{diag}(I,-I)$ and write
$$
 MS=\begin{pmatrix}x_0&x_1\\x_2&x_3\end{pmatrix}.
$$
Since $SH^{-1}S=H$, the signed blocks seen by the old construction are
$$
 \begin{pmatrix}X_0&X_1\\X_2&X_3\end{pmatrix}
 = H(MS)H
 = \begin{pmatrix}
 x_0-x_2 & x_1-x_3-x_0+x_2\\
 x_2 & x_3-x_2
 \end{pmatrix}.
$$
The circuit never forms the four $X$ blocks. At zero origin the old
diagonal quantities become
$$
 \rho_i=x_0(i,i),\quad c_i=x_2(i,i),\quad
 e_i=x_3(i,i)-x_2(i,i),\quad u_i=x_1(i,i).
$$
Here $u_i$ is the sum of all four signed entries at $(i,i)$.
Let $a,b,c,f$ denote the four adjusted entries on a directed edge
$i\ne j$, and let $A=a+c$, $B=a+b$, $C=c+f$, $E=b+f$ be the
four [path forms](shared-lift.md). Substitution gives
$$
\begin{aligned}
 A&=X_0(i,j)+X_2(i,j)-\rho_i=x_0(i,j)-x_0(i,i),\\
 c&=X_2(i,j)-c_j=x_2(i,j)-x_2(j,j),\\
 C&=X_2(i,j)+X_3(i,j)-c_j-e_j=x_3(i,j)-x_3(j,j),\\
 B&=x_1(i,j)-C .
\end{aligned}
$$
The fourth identity follows because $B+C$ is the sum of the signed
entries at $(i,j)$. The other four gates are
$$
 a=A-c,\qquad b=B-a,\qquad f=C-c,\qquad E=b+f .
$$
The diagonal formulas require just one subtraction for $e_i$.
All subsequent sums of diagonal entries, borders, margins, paths and
closing terms retain the previous gate list with references
redirected to these wires.

| Preparation per slot | Old additions | New additions |
|---|---:|---:|
| $\rho_i,c_i,e_i,u_i$ at one diagonal position | 3 | 1 |
| Four entries and four path forms on one directed off-diagonal edge | 10 | 8 |

Thus a slot saves $2d+2d(d-1)=2d^2$ additions. The dimensions of the
test map are unchanged, so its transpose saves the same amount. The
three-slot saving is $6d^2$. This is an arithmetic comparison with the
prior map, with no implication for elapsed time.

## Exact verification

Run the following in the matrix multiplication directory.

~~~sh
python3 -B -S edge_shift.py 10 16 32 64
~~~

Omit the sizes for all pinned bases. The verifier checks the gate
counts and signed path repetitions. For every tested output form,
coefficients $(p,q,r,s)$ on the four physical blocks at a common pair
of labels must become
$$
 (p+q,\ q,\ -p-q+r+s,\ -q+s)
$$
by the explicit conjugation above. The simultaneous permutations of
ordinary labels commute with $H$, so the
[coefficient representatives](shared-lift.md#verification) still
cover every coefficient. The checker compares 7,488 rational
coefficients per base. At 10, 16 and 32 it also multiplies dense
integer inputs using the new maps and their test transpose and
compares every entry with direct summation.
