# A sharp addition bound for the transported binary maps

Fix one forward slot of the [binary formula](transported.py) and take its
$j$-fold tensor power, $j\ge1$. A wire is a linear form on the $4^j$ input
entries. Suppose every nonzero wire has a coefficient vector of the form
$v_1\otimes\cdots\otimes v_j$, with one four-vector per binary axis.
Allow arbitrary scheduling, free copies and even free nonzero scalar
multipliers. Over $\mathbb R$ or $\mathbb C$ the minimum number of two-input
additions for this forward map is
$$
  7^j-4^j+j4^{j-1}.
$$
This gives **41 additions at depth two and 2,401 at depth four**.

## The three slot maps

In the notation of [the transported formula](transported.md#give-both-sides-the-order-two-changes),
set $S=c+d$, $u=S-a$, $T=f-e$, $v=h-T$, $W=y+w$, $r=W+z$.
The orders and signs below follow `factor` in `transported.py`.

| Slot | Raw entries | Seven outputs | Missing raw line |
|---|---|---|---|
| Left | $a,b,c,d$ | $a,b,b-u,d,S,u,d-u$ | $c$ |
| Right | $e,f,g,h$ | $e,g,h,v-g,T,v,v-e$ | $f$ |
| Test | $x,y,z,w$ | $x+r,x,y,-z,W,r,r-y$ | $w$ |

In each row the seven forms have distinct directions. Exactly three are
raw coordinate directions. Those three and the corresponding $S,T$ or $W$
span the four-dimensional space. In particular, each tensor power spans
the full input space. Its $7^j$ output directions are distinct because
proportional nonzero simple tensors have proportional factors on every axis.
Exactly $3^j$ output directions are raw inputs.

## Counting intermediate additions

For a nonzero simple wire let $b$ count its factors on the missing raw
line of its slot. Every required output has $b=0$. An addition with nonzero
simple inputs and nonzero simple result can change a factor direction on
at most one axis. Indeed, if the inputs differ on two axes, flatten along
one of them. The two column factors are independent, as are the two row
factors, so the sum has matrix rank two. Zero wires can be discarded.

For each $2\le k\le j$, track the span of all wires produced so far with
$b<k$. Initially its dimension is
$$
  \sum_{h=0}^{k-1}\binom jh 3^{j-h},
$$
by counting the raw entries with $h$ missing factors. At the end the
dimension is $4^j$. An addition increasing this dimension must use at
least one input with $b\ge k$. The one-axis property forces that input
to have $b=k$ and the result to have $b=k-1$. The result is therefore an
auxiliary wire, and the gate can increase the tracked dimension for only
one such $k$. Summing these necessary increases gives at least
$$
  \sum_{h=2}^j(h-1)\binom jh3^{j-h}
  = j4^{j-1}-4^j+3^j
$$
auxiliary additions. The $7^j-3^j$ nonraw output directions each need
another gate. Adding the two counts proves the lower bound.

## Attainment and scope

Perform all external changes first, at one addition per four-entry fibre
on each axis, for $j4^{j-1}$ additions. Each internal map then uses three
additions per fibre, for
$3\sum_{a=0}^{j-1}7^a4^{j-1-a}=7^j-4^j$ more. Each fibre shares the
other factors, so every intermediate wire meets the hypothesis.

At depth two the same minimum holds with arbitrary intermediate wires.
The 40 required nonraw outputs exhaust any budget below 41, so every
gate would already produce a simple tensor and the lower bound applies.

The count concerns forward maps, including the forward **test** map
before output transposition. It fixes the target directions in the table.
At higher depths the one-axis argument leaves arbitrary mixed intermediate
wires open. Changing the child maps by parent term can also change the
target directions. The result gives no lower bound for unrestricted
matrix multiplication.
