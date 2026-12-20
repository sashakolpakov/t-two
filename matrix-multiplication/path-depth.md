# Taking one more binary step on ordinary paths

At real order 1,024 the [equal-cost control](joint-bound.md) spends
891,175,232 operations including 355,747,840 variable products.
The construction here spends **885,872,256** including **346,866,688**
products. It uses the free-origin 32 map, two common binary steps and
one more step on just the ordinary terms. The extra step saves products.
Moving its change of basis across the last path additions also saves
linear work.

## A smaller interface for the change of basis

Use the [sheared ordinary paths](path-sharing.md) at base $b=2d$ with
$P=d(d-1)$ ordered pairs. Put $\epsilon=1$ for the [pinned
map](pinned-boundary.md) and $0$ for the [free origin](edge-shift.md).
Write $r$ for products and $a$ for the three linear charges including the
test transpose. There are $\rho=12P-6\epsilon$ ordinary terms and
$e=3(P-\epsilon)$ disjoint paths. Their repeated signed directions leave
$m=\rho-e$ ordinary groups per slot. Use $M=r-e$ groups overall,
counting the nonordinary terms separately even if further reuse is possible.

Each full pair uses nine signed directions up to sign in each slot.
Of these, two are final additions
$$
 X'_{ij}=E_{ji}+u_i,\qquad Z'_{ij}=B_{ji}+u_j.
$$
Their operands are already available among the other ordinary directions
and the $d$ diagonal wires. Neither sum feeds a nonordinary output or any
other gate in the chosen maps. At the exceptional pinned pair six
directions remain, with neither sum. Thus a linear change acting on
ordinary directions can be applied to just
$$
 U=m-2(P-\epsilon)+d=7P-\epsilon+d
$$
wires per slot. Recreate the two sums afterwards at their original cost.
Keep unchanged versions of wires needed elsewhere. This is why the
[border-sum reuse](path-sums.md) is **excluded** from these bills.

## Counting the two depths

Let $t=2^i v$, $v=s+h$, $s=2^j k$, $n=bt$ with $i,j,h\ge0$ and
$k\ge1$. Each [binary formula](transported.md#give-both-sides-the-order-two-changes)
changes four entries with one addition in each forward slot. Internally
it expands four to seven with three more additions per slot.

1. Apply the external changes on the $i$ common bits before the base.
   They act on different indices and commute with the base maps.
2. On the $U$ carried wires apply the $j$ further external changes to
   the leading $s$-square inside each of $4^i$ blocks. Complete the
   delayed sums. The combined forward charge so far, before transposition, is
   $$
   F=(a-r+b^2)t^2+\tfrac34(i n^2+j4^i s^2 U).
   $$
3. Expand the common bits internally for all $M$ groups. Only the $m$
   ordinary groups expand the $j$ additional bits. In a given term all
   three slots use the same depth. Leave the nonordinary terms at the
   common depth. Each ordinary contraction uses the
   [three inverse changes on the fringe](binary-fringe.md) when $h>0$.
   Summing the geometric series of internal charges gives
   $$
   I=3\left[(7^i-4^i)v^2M+
   m7^i\big((7^j-4^j)k^2+(3^j-2^j)kh\big)\right].
   $$
4. A leading cube of $8^jk^3$ terms becomes $7^jk^3$ terms. Therefore
   the real product count is
   $$
   R=7^i\left[rv^3-\rho(8^j-7^j)k^3\right].
   $$

Transposing the final test map adds $R-n^2$ by edge counting. The
original outputs span all $n^2$ coordinates, and any unused gates can be
deleted. The total real charge is $F+I+2R-n^2$.

For complex data apply the three-product split at the $Mt^2$ groups
after the delayed sums and before the common internal expansion.
All later transforms are real linear and the repeated signs persist.
The three forward slots need four additions per group in Cartesian
coordinates, or three with the [three-point split](eisenstein.md) and
$9n^2$ exterior work. The test transposition now adds $3R-2n^2$.
Thus there are $3R$ products and the total is
$$
 2F+3I+6R-2n^2+\min(4Mt^2,3Mt^2+9n^2).
$$

## Isolating the effect of delaying the sums

At $v=8$, take $j=1,k=4,h=0$ in place of $j=0,k=8,h=0$.
For an unchanged base and $i$, this removes $64\rho\,7^i$ real
products. The reduction in total real operations is
$$
 7^i(128\rho-144m)-48\cdot4^i U.
$$
At free base 32, $(r,a,e)=(14186,100809,720)$ and
$(\rho,m,U)=(2880,2160,1696)$. At $i=1$ this saves 77,568.
Using $m$ instead of $U$ would cost an extra 11,520 over the shallow
circuit. At $i=0$ even the delayed version costs 23,808 more than
the shallow free circuit, though it still improves on the control.

| Order | Real total | Real products | Complex total | Complex products |
|---:|---:|---:|---:|---:|
| 256 | 20,094,144 | 7,078,912 | 57,832,448 | 21,236,736 |
| 512 | 131,736,192 | 49,552,384 | 385,212,032 | 148,657,152 |
| 1,024 | 885,872,256 | 346,866,688 | 2,616,844,160 | 1,040,600,064 |

For these sizes the products in either field are $110608/113440$ of the
control's count. The [cyclic grid](price-intervals.tsv) is stronger
at 2,048 and 4,096.

The [checker](path_depth.py) locates the delayed gates in all three
signed maps, checks operands, consumers, term ranges and gate counts.
At base 10 it also compares the reordered and ordinary forward maps
and contracts a dense integer trace at order 40 with one common and
one extra bit. This checks 37,226 pinned and 37,520 free terms.

~~~sh
python3 -B -S path_depth.py 10 32
~~~

Pass the other even bases through 64 in small batches to check the
remaining wire counts.
