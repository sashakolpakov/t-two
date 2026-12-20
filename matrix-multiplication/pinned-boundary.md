# Sharing the closing triples at the pinned origin

For side $n=2d$ the [revised maps](pinned_boundary.py) save another
$12d+12$ linear operations over the [pinned shear](fixed-origin.md).
At base 32 the reduction is 204 at unchanged rank 14,180. The three
forward maps produce exactly the previous signed factors in order.
The changes also hold for an independent formal origin with all six
exceptional terms restored.

## A single diagonal adjustment

Keep the notation of the pinned lift. Since $e_i=x_3(i,i)-c_i$,
compute $W=\sum_i x_3(i,i)$ directly. Then
$$
 U=\sum_i c_i,\qquad V=W-U,\qquad q=W/t .
$$
This trades the old summation of the $e_i$ and addition $U+V$
for a sum of the same length and a subtraction. The border uses only
$$
 m_i=c_i+\delta,\qquad v_i=x_3(i,i)-m_i=e_i-\delta .
$$
Thus the $d$ individual subtractions that formed $e_i$ disappear in
each slot. The pin and the ordinary entries keep the previous formulas.

## Moving the common shift

Let $(a,b,c,f)$ and $(a',b',c',f')$ be the two border tuples for
$(i,d)$ and $(d,i)$, both including the slot weight
$w=-t$ on the left and $w=1$ otherwise. Put $G=wg$, and let $\ell$
be the weighted line in the [boundary formulas](preweighted_boundary.py).
The last two cyclic triples share a shift $j=G-\ell/2$. Their common
tail has already formed $T=2b'+2b+\ell-3G$ before adding $wu_i$.
Consequently
$$
 a-b'+j=(a+b)-(T+G)/2,\qquad
 f'-b+j=(f'+b')-(T+G)/2 .
$$
Both pair sums occur in earlier triples. In the right and test maps,
forming $T+G$, halving it and taking two differences costs four gates,
equal to the two previous three-term sums. In the left map the two
outputs carry a further factor $-2$. Compute them as
$T+G-2(a+b)$ and $T+G-2(f'+b')$ for five gates instead of six. All
three slots can omit the two common gates for $j$.

Write $p=a'+G$, already needed for $b-p$. With the weighted closing
row $wR_0$, replace $(2G-wR_0)+2a'$ by $-wR_0+2p$.
This drops one addition shared across all labels per slot. Since
$c=f$ in the paired border, the first earlier pair sum $c+f$
supplies both $2f$ and $2c$. This saves one scale per label in each
slot. The left output $-2(p-c)$ becomes $(c+f)-2p$, saving a second
scale on the left.

Two further copies are available directly. The common corner
$Y_2(d,d)+g=-(q+r)$ uses the existing sum that produced $Y_2(d,d)$.
This saves one addition per slot. On the left, the four pair sums
$a'+c'$, $a+b$, $c+f$ and $b'+f'$ are the negatives of the four
ordinary path sums before their half-scales. This saves four additions
per label as in the [shared lift](shared-lift.md).

## Accounting and checks

| Slot | Fewer additions | Fewer scales | Total saving |
|---|---:|---:|---:|
| Left | $6d+3$ | $2d+1$ | $8d+4$ |
| Right | $2d+3$ | $1$ | $2d+4$ |
| Test | $2d+3$ | $1$ | $2d+4$ |
| All | $10d+9$ | $2d+3$ | $12d+12$ |

The transpose dimension correction is unchanged. Relative to the control
used for the pinned shear, the cumulative reduction is
$6d^2+98d-20$ at the untransported base. This is a count of scalar
operations at equal prices.

Run the small checks with standard-library Python.

~~~sh
python3 -B -S pinned_boundary.py 10 12 14 16
~~~

The checker compares 8,424 rational coefficient representatives per
base against the previous circuit using its independent origin and
ordinary-label symmetry. It also checks the shared paths, counts the
actual pinned additions and scales, and compares every pinned output
on dense integer data for the selected bases up to 16. On these small
bases the test transpose also recovers the direct product exactly.
Further even orders through 64 can be passed explicitly.
