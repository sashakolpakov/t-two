# One shared translation in the closing triples

The [closing circuit](orbit_share.py) saves $5d+3$ linear operations
over the [shared lift](shared-lift.md) at base order $n=2d$. The
translation acts on two pairs of border entries at each ordinary label.
All rank-one factors remain equal in their original order.

Fix a slot. Write $(a,b,c,f)$ for the border $(i,d)$ and
$(a',b',c',f')$ for the border $(d,i)$, including weight $-(d-2)$
throughout the left slot. Write $\ell$ for the slot's line wire in
[the closing formulas](preweighted_boundary.py). At zero origin
$j=-\ell/2$, and the common tail already contains
$$
 T=2b'+2b+\ell
$$
before the diagonal term is added. The closing triples use the same
additive translation on two known pair sums,
$$
 \begin{aligned}
 a-b'+j&=(a+b)-T/2,\\
 f'-b+j&=(f'+b')-T/2 .
 \end{aligned}
$$
Both pair sums occur earlier among the emitted factors. In each of
the right and test slots, one new half-scale and two subtractions
replace four additions. In the left slot both requested outputs
carry the extra factor $-2$. Emit $T-2(a+b)$ and $T-2(f'+b')$.
That saves two additions with the same two scales. The remaining
left-side improvement uses the shared lift's $c=f$. The output
$-2(a'-c)$ equals $(c+f)-2a'$. The pair and the double are already
available, saving a scale. All three slots now omit the one-time
scale producing $j$.

| Slot | Fewer additions | Fewer nonunit scales | Net saving |
|---|---:|---:|---:|
| Left | $2d$ | $d+1$ | $3d+1$ |
| Right | $2d$ | $1-d$ | $d+1$ |
| Test | $2d$ | $1-d$ | $d+1$ |
| Total | $6d$ | $3-d$ | $5d+3$ |

Thus the gain assumes equal prices for scales and additions. At base 32
the reduction of 83 comes from 96 fewer additions and 13 more scales.
The transpose correction is unchanged. This construction gives a linear
improvement in the base order.

Run the checker with standard-library Python.

~~~sh
python3 -B -S orbit_share.py
~~~

It retains the circuit before the closing suffix, checks the unchanged
ordinary path sharing and compares exact rational coefficients on the
closing outputs. Simultaneous relabeling of ordinary vertices lets the
input probes use labels 0 and 1. The boundary output label is 0, 1
or a third distinct label represented by 2. All ten center outputs
are checked as well. At 10, 16 and 32 the checker also compares dense
multiplication with direct summation.
