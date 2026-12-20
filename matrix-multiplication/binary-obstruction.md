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
The same bound holds for the larger class of circuits with mixed
intermediates described below.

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
At higher depths the one-axis argument alone leaves mixed intermediate
wires open. Changing the child maps by parent term can also change the
target directions. The result gives no lower bound for unrestricted
matrix multiplication.


## Allowing mixed intermediate wires

Call a wire *simple* if its coefficient vector separates across all binary axes, and *mixed* otherwise. Track the same spans as before using only simple wires seen so far.

Cut the circuit at every simple wire. Keep a copy of that wire as an input wherever it is consumed. In each remaining connected group of gates the internal wires are mixed. A simple output gate that reads two mixed wires joins their groups. Connectivity ignores edge directions. Discard dead gates, zero wires and proportional redundancies. The bound still holds if each group satisfies either condition below.

1. It produces only one simple output. This allows arbitrary intermediate sums and internal reuse.
2. All its simple inputs and outputs agree up to factorwise proportionality outside at most two axes. This allows arbitrary reuse and many simple outputs.

A direct addition of simple wires fits condition 1. These rules also allow **isolated mixed gates with unrestricted fan-out** when each use adds a simple input to give a simple output.

### How far one dependence reaches

In a minimally dependent family of $m$ nonzero simple tensors, at most $m-2$ axes vary in direction. Distinguish one member $u$ and join each other member to the axes where its direction differs from that of $u$. Write $N(B)$ for the axes neighboring a subset $B$ of the other members.

If all other members could be matched to distinct neighboring axes, a product of linear functionals could kill every other member while preserving $u$. Use its matched axis to kill each member, choosing all remaining functionals nonzero on $u$. This contradicts dependence. By Hall's marriage theorem take $B$ maximizing the positive deficiency $|B|-|N(B)|$. The remaining members can be matched outside $N(B)$, since for every subset $C$ of them maximality gives
$$
 |N(C)\setminus N(B)|\ge |C|.
$$
Contract only outside $N(B)$, killing those remaining members and preserving $u$. All members of $B$ share the outside factor directions of $u$. Contraction is injective on the subspace with those outside factors fixed. Thus we have a dependence among $u$ and $B$ in the original space. Minimality forces $B$ to contain all $m-1$ other members, and positive deficiency gives the bound.

### Paying for the dimension increases

Charge one increase to a simple output with $b=t\ge1$ if it increases the span for $k=t+1$. Any extra increases are for $k\ge t+2$. A required target has $t=0$, so all its increases are extra. We show that the extra increases in each group number at most its count $g$ of mixed gates.

Under condition 1 the group has $g+1$ binary gates. At least $g$ input edges are internal, leaving at most $g+2$ boundary inputs. Represent the output by a minimal subset of these inputs. Together they are minimally dependent, so at most $g+1$ axes vary. Each input in this representation has $b\le t+g+1$. For $k>t+g+1$ the inputs already belong to the tracked span. At most $g$ indices from $t+2$ through $t+g+1$ remain.

Under condition 2 let $c$ count missing factors on the fixed outside axes. Every simple boundary wire has $c\le b\le c+2$. The only possible extra increase is at $t=c$, $k=c+2$. All inputs with $b=c+2$ lie on a single line, with both variable factors missing. When each output is formed, all its simple input ancestors in the group except this line already belong to the tracked span for $k=c+2$. Once an output increases that span using the line, the line itself belongs to the span. This gives at most one extra increase across the group. A group with no mixed gate already satisfies condition 1.

Summing and charging the simple auxiliary outputs as before proves the bound. The argument counts each increase when its simple wire appears, allowing the groups to be interleaved in time.

### Why an isolated mixed gate qualifies

Write a mixed sum as $U+V$ with simple summands, absorbing scalars into the factors. They differ on a set $L$ of at least two axes. A simple output using the sum and one further simple input gives a second two-term decomposition of the same mixed tensor. Flattening against a single axis has rank two exactly on $L$, so both decompositions agree on $L$ as a set and on the outside factor directions.

For $|L|=2$ this proves condition 2 for all uses at once. For $|L|\ge3$ flatten along one axis in $L$. The two products on the remaining axes differ on at least two axes. Their span contains just their own two simple directions by the rank argument above. Any other decomposition must use these directions. Independence then determines their partners as well. The simple output was already an input up to scale and can be bypassed.

## Consequence for the real order 128 tie

The matched order-128 plan uses four binary levels and $7^4=2,401$ ordinary products of side eight. Each costs $8^2(2\cdot8-1)=960$. For the fixed scalar maps acting separately at each block address, both encoders and the forward test need at least 2,401 additions each under the conditions above. Require the same conditions on the forward test obtained by reversing the decoder. A live decoder with $a$ additions, 2,401 inputs and 256 outputs reverses with at most $a+256-2,401$ additions, by summing fan-outs minus one. Hence its charge is at least $2,401+(2,401-256)$. The total is at least
$$
 2,401\cdot960+64\big(3\cdot2,401+2,401-256\big)=2,903,232.
$$
The reference attains this. To lower this count by rescheduling these fixed maps requires a connected calculation with multiple simple outputs across at least three varying axes in an encoder or in the reversed decoder. Other product decompositions, different leaf algorithms and joint processing across block addresses remain open.
