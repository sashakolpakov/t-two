# A product-count bound for every matrix order from 10,000

The [weighted-grid certificate](weighted-sections.md#certificate-for-every-order) improves the power-law thresholds, starting at 7,680. This earlier certificate also compares with a separate mixed-input calculator.

Let $R_{\mathbb C}(n)$ be the bilinear rank of square matrix multiplication over the complex numbers. Put $\omega_L=\log_{32}(14180)=2.758313982\ldots$, the exponent of the [pinned LITA-32 recursion](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md#lita). The following bounds apply at **every** integer order in the indicated ranges. The percentages compare with the real-valued power law $n^{\omega_L}$. At powers of 32 this is the exact unmodified recursive count. Elsewhere it is a padding-free reference.

| Starting at order | Upper bound on $R_{\mathbb C}(n)/n^{\omega_L}$ | Saving at least | Certificate intervals before the next threshold | Intervals using a fringe |
|---:|---:|---:|---:|---:|
| 10,000 | 0.99 | 1% | 12 | 6 |
| 12,288 | 0.98 | 2% | 9 | 3 |
| 16,384 | 0.95 | 5% | 20 | 1 |
| 32,768 | 0.92 | 8% | 15 | 0 |
| 65,536 | 0.90 | 10% | 8 | 0 |
| 100,000 | 0.86 | 14% | 70 | 0 |

All 134 intervals are recorded in [order-cover.json](order-cover.json). The construction also strictly improves the [previous scalar calculator](counts.py) for every $n\ge10000$. That is a separate comparison with different margins. Neither comparison implies lower latency. For arithmetic including additions and scalings see the [two explicit schedules](batch-linear.md).

## A finite construction

Choose an outer bilinear scheme of order $d$ with $r_d$ products. At order $s=dt^3$ its products are square matrix multiplications of order $t^3$. Distribute them among $i$ batches of 24 and $j$ batches of 29 with $24i+29j\ge r_d$. Unused slots take zero inputs and are charged in full. The [centered section identities](centered.md) give
$$
C=i(m^9+6m^8+8m^7)+j(m^9+9m^8+32m^7+2m^6),
\qquad m=t+1 .
$$
This works because an identity for arbitrary simultaneous inputs remains valid on the linear subspace imposed by any outer tensor.

At $16{,}384=4\cdot16^3$ the 48 outer terms give exactly two batches of 24, costing **327,450,261,054** complex products. The count has no padding. Since all products are bilinear, repeating that same construction gives the exponent $\log_{16384}(327450261054)=2.73232034\ldots$ for this recursion. The order-by-order bounds above already apply at finite sizes and do not depend on realizing another level of that recursion.

The bases used here are the [small rational schemes](../RESEARCH.md#counts-for-small-matrices) and the [LITA even](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md#lita) and [odd](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md#lita-odd) families. We use their published product counts, including the separately listed 872 at order 11. The small scheme counts at orders 2 through 8 are $7,23,48,93,153,249,336$. The even formula is $(d^3+9d^2+17d+12)/3$ for even $10\le d\le64$. The other odd counts are $(2d^3+21d^2+28d-33)/6$ for odd $9\le d\le31$. The certificate verifies the composition arithmetic. It takes these base decompositions as inputs.

## Closing the gaps between convenient orders

If $n\le s$, pad to $s$. If $n>s$, the $s$-square product handles all monomials $A_{ik}B_{kj}$ with $i,k,j<s$ in zero-based coordinates. With $h=n-s$, split the rest into three rectangular products by the first new index in the order $k,i,j$. Their formats are
$$
(n,h,n),\quad(h,s,n),\quad(s,s,h).
$$
This is an exact partition of all remaining monomials. For a common positive block width $b$, let $a=\lceil n/b\rceil$, $l=\lceil s/b\rceil$, $u=\lceil h/b\rceil$. The fringe costs at most
$$
u(a^2+al+l^2)\,B(b),
\qquad B(1)=1,\quad B(x)=\min_{d} r_d B(\lceil x/d\rceil)\quad (x>1).
$$
Each rectangular block product is thus bilinear. The bound is monotone in $n$ for fixed $b,s$. No part of the interval theorem uses mixed scalar gates.

## Checking all orders without floating-point logarithms

A record is $[a,b,C,[s,C_0,d,t,i,j],w]$. It supplies a circuit of cost $C$ at the integer upper endpoint $b$, including the core cost $C_0$ and any fringe of block width $w$. The circuit also covers every smaller order, by padding. Use
$$
32^{913}<14180^{331},\qquad 14180^{120}<32^{331},
\qquad \frac{913}{331}<\omega_L<\frac{331}{120}.
$$
For a row of the theorem with percentage ceiling $p$ (for example, $p=95$), the [verifier](order_cover.py) checks
$$
(100C)^{331}\le p^{331}a^{913}.
$$
Therefore $C<(p/100)x^{\omega_L}$ for every **real** $x\in[a,b]$. In particular, $\lceil x\rceil\le b$ and there is no loss from rounding the requested order. The verifier checks contiguous coverage from 10,000 through 3,200,000.

For $n>3{,}200{,}000$, take the smallest $j$ with $x=n/32^j\le3{,}200{,}000$. Then $100{,}000<x\le3{,}200{,}000$. Use $j$ outer LITA-32 steps after padding to $32^j\lceil x\rceil$ and apply the indicated circuit to each remaining product. The count is at most $14180^j C<0.86\,n^{\omega_L}$. This proves the last row and completes the extension of every earlier row.

## Comparison with the previous scalar formulas

This comparison uses precisely the family in `counts.py` at commit `820638b`. The lower bounds in this paragraph describe costs of those specified algorithms. They say nothing about a lower bound on unrestricted matrix multiplication.

Every outer base in the calculator costs at least $d^{\omega_L}$ by direct integer comparison using the upper exponent bound, with equality at 32 checked separately. Thus padding and recursion preserve a lower bound of the form $\alpha n^{\omega_L}$ for $0<\alpha\le1$. So does a classical fringe on a smaller square of side $s$, since $n^3-s^3\ge n^{\omega_L}-s^{\omega_L}$ for $n\ge s\ge1$.

Write $h_k=\binom k2$. The private part of a paired leaf alone costs $k^2+kh_k=k^2(k+1)/2$. This exceeds $0.86 k^{\omega_L}$ for all $k$. For $1\le k\le17$ check directly with exponent $331/120$. For $k\ge18$ even $k^3/2$ is sufficient because $18^{29}>2^{120}$. This proves the required 0.86 floor through arbitrary outer powers, including the optional extra Lille factor. It covers all $n\ge100000$.

Through order 100,000 we can use the stronger floor $0.98n^{\omega_L}$.

* With the scalar corrections included, the direct paired leaf and every one-level option pass the same check at 0.98 for widths 1 through 17. Larger widths already pass by the private part.
* At most three explicit LITA-32 factors occur. Check the exact correction counts at depths one through three and leaf widths 1 through 68. This includes the branch with a further Lille factor and inner width $k/4$. Above 68 both widths are at least 18 whenever the branch applies.
* For Lille powers the overhead $(48/4^{\omega_L})^m$ increases with depth $m$. Once $0.86(48/4^{331/120})^m\ge0.98$, the private bound suffices. For the preceding depths the verifier includes the actual $46^m$ correction dimension.

The 0.98 floor covers the interval beginning at 12,288. For every integer from 10,000 through 12,288 the verifier additionally compares the certificate costs directly to the old calculator. The largest ratio in this last finite check is less than 0.966.

## Reproduction

Run `python3 -B order_cover.py 10000 16384 32768 3200001` from this directory to verify the stored certificate and print example plans. `--regenerate` rebuilds the table by searching the padded endpoints and the narrow intervening fringes. The witness search uses conservative choices. A less costly schedule at a specific size is consistent with the theorem. See the [matched batch comparison](batch-comparison.md) for that separate calculation.
