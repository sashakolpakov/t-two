# A sharp addition bound for the transported binary maps

At depth two the [index basis argument](binary-grid-barrier.md) gives
the same minimum of 41 even with arbitrary intermediate forms and
arbitrary invertible changes on each four-dimensional matrix index.

The later [coupled circuit](mixed-binary.md) saves 512 additions at real order 128. Its adaptive directions and shared intermediate with two simple outputs together put it outside the hypotheses below.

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
wires open. The next two sections give separate extensions. Neither gives
a lower bound for unrestricted matrix multiplication.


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

## Allowing the child orientation to depend on the parent terms

The same lower bound holds for a tree of different binary formulas, under
the following conditions on one slot. Fix the order of the $j$ tensor axes.
At the root and after every prefix of chosen terms, prescribe seven distinct
directions in the next four-dimensional space. Exactly three must be raw
coordinate lines. Each of the four other directions must have a nonzero
component on the missing coordinate of **that node**. A target is a product
of directions along a path of length $j$. Prescribe all $7^j$ targets.

For example, at each node independently permute the two row, inner and
column indices of the binary product, using the corresponding permutations
in all three slots. These changes preserve the local tensor. The table above
shows that all four nonraw directions in each slot touch its missing
coordinate. This property survives coordinate permutations and nonzero
diagonal rescalings. For a multiplication algorithm, the choices in the
three slots must of course still represent the product. The proof for
each forward map uses only the stated direction conditions.

Assume first that every nonzero wire is simple. We also allow the
single-output groups of mixed gates in condition 1 above, as proved below.
The earlier condition 2 for several outputs on two axes was proved for
fixed target sets. We do not assume that extension for the adaptive tree.

### A span for each deleted axis

Read the factor directions of a simple wire $v$ from the root. Let $h(v)$
be the first axis that fails to match an allowed direction at the current
node, or $\infty$ for a target. There is at most one path matching any
prefix. Write $\pi_k(v)$ for the product of its factors with axis $k$
deleted. This determines a line irrespective of how the scalar of $v$ is
distributed among the factors.

For every $k$, let $H_k$ be the span of $\pi_k(v)$ over the simple wires
seen so far that satisfy **at least one** of the following conditions.

* The factor at $k$ is nonraw, even if an earlier axis failed.
* $h(v)=k$, even if the factor at $k$ is raw.

There are $3^j$ raw target lines. Each of the other $4^j-3^j$ raw inputs
can contribute to only one span, at its first failure. Initially
$\sum_k\dim H_k\le 4^j-3^j$.

At the end, each $H_k$ has dimension $4^{j-1}$. Indeed the directions at
each node span all four coordinates, so by induction the continuations
after any prefix span the entire remaining tensor space. For every prefix
of length $k-1$, take one allowed nonraw direction on axis $k$. The targets
continuing through that direction contribute the chosen prefix tensored
with the full suffix space to $H_k$. Varying the prefix spans the remaining
axes before $k$ as well.

### Charging one simple addition

Suppose the two inputs differ on axis $l$ alone, so that the output $v$
also has the same outside factors. Proportional inputs cannot increase a
span. For $k\ne l$ with nonraw factor, both inputs already contribute to
$H_k$. Their projected span contains $\pi_k(v)$ by linearity, choosing
representatives with identical outside factors.

On axis $l$, if the output matches the tree through $l$ and its factor is
nonraw, it touches the missing coordinate there. At least one input must
touch that coordinate. Such an input either has a nonraw factor or has
the missing raw line as its first failure. Either way the common projection
onto the other axes already lies in $H_l$.

Consequently a target gate contributes zero new dimensions. For an
auxiliary gate there are exactly three cases.

* If $h(v)<l$, both inputs have this same first failure. The projected
  span there is inherited. Only $H_l$ can grow.
* If $h(v)=l$, both conditions in the definition can apply to the same
  axis. Only $H_l$ can grow, by at most one.
* If $h(v)>l$, the valid-prefix argument settles $H_l$. Only $H_{h(v)}$
  can grow, even if the two inputs followed different branches after $l$.

The inclusion of raw first failures in the spans is what keeps a change
of child orientation from giving a second credit to one gate.

### Groups having a single simple output

For a group of $g$ mixed gates with a single simple output $v$, select a
minimal representation of $v$ among its simple inputs. If $v$ is already
an input direction it contributes nothing. Otherwise the dependence bound
above gives a nonempty set $L$ of at most $g+1$ varying axes. Put $l=\min L$.
For each nonraw factor outside $L$, projection of the dependence shows
that the corresponding span is inherited. This also applies at a first
failure earlier than $l$, shared by all the selected inputs.

If $v$ matches the tree through $l$, the span $H_l$ cannot increase. For
a raw factor there is no contribution. For a nonraw factor contract the
dependence on axis $l$ with the functional selecting its missing coordinate.
It is nonzero on the output factor. The inputs agree with the output
before $l$, so every surviving input already contributes to $H_l$. This
proves the claim even when their suffixes differ.

A target therefore contributes at most $|L|-1\le g$ dimensions. For an
auxiliary output the only possible extra contribution outside $L$ is a
first failure later than $l$, in which case $H_l$ cannot grow. Thus at
most $|L|\le g+1$ dimensions are added. Counting at the time of each
simple output allows interleaving the groups.

### Result and check

The necessary dimension gain is at least $j4^{j-1}-4^j+3^j$. Each unit
is paid by a mixed or simple auxiliary gate. None is charged to the
$7^j-3^j$ distinct nonraw target lines, which require separate gates.
Thus the bound $7^j-4^j+j4^{j-1}$ holds under these adaptive choices.
The uniform tree attains it. At depth two it also holds with arbitrary
intermediates, since a budget of 40 would force every gate to produce a
simple target.

The [orientation check](binary_orientation.py) verifies the local tensor
permutations, the one-gate accounting in finite examples, and the
deleted-axis spans in a depth-four tree with varying orientations. Run
`python3 -B -S binary_orientation.py` in this directory.

## Consequence for the real order 128 tie

The matched order-128 plan uses four binary levels and $7^4=2,401$ ordinary products of side eight. Each costs $8^2(2\cdot8-1)=960$. For the fixed scalar maps acting separately at each block address, both encoders and the forward test need at least 2,401 additions each under the conditions above. Require the same conditions on the forward test obtained by reversing the decoder. A live decoder with $a$ additions, 2,401 inputs and 256 outputs reverses with at most $a+256-2,401$ additions, by summing fan-outs minus one. Hence its charge is at least $2,401+(2,401-256)$. The total is at least
$$
 2,401\cdot960+64\big(3\cdot2,401+2,401-256\big)=2,903,232.
$$
The reference attains this. To lower this count by rescheduling these fixed maps requires a connected calculation with multiple simple outputs across at least three varying axes in an encoder or in the reversed decoder. Parent-dependent orientations satisfying the tree conditions cannot lower the total with simple wires or with single-output mixed groups. We can also rule out some changes of leaf algorithm, allowing processing across block addresses.

## A bound for partial changes inside the leaves

Consider $j\ge1$ adaptive binary levels followed by products of side $t$. Keep the tree conditions above, but treat each $t\times t$ leaf as **one vector space** in each slot. A simple wire separates across the $j$ binary axes and that last space. Its last factor can be an arbitrary linear form on the $t^2$ entries. Allow single-output groups of mixed gates as above, including in the reversed decoder.

For parent word $p$ among the $7^j$ words, take any exact bilinear leaf with $r_p$ scalar products and $A_p,B_p,C_p$ distinct nonzero directions in the left, right and forward test maps. Repeated directions count once, even up to rescaling. All three sets span their leaf spaces, since an input that disappears from a slot of matrix multiplication is zero. The outer maps and leaf maps can be evaluated jointly subject to the wire condition. With $n=2^jt$ their total real arithmetic is at least
$$
 \sum_p(A_p+B_p+C_p+2r_p)
       +\big(3j/4-4\big)n^2. \tag{1}
$$

To see this, use only the $j$ deleted-axis spans $H_k$ from the adaptive proof. Their final dimensions sum to $j4^{j-1}t^2$ by the spanning property after every prefix. In a given slot let $T$ be its total distinct target count and $R$ the number of raw targets. The binary prefix distinguishes all words, so for the left slot $T=\sum_p A_p$. A raw input contributes initially to at most one span, and to none if it is a target. Thus the initial sum of dimensions is at most $n^2-R$.

The previous gate argument still applies. Changing only the final factor can add no dimension, since all marks depend only on the common prefix and the projected combination is linear. For a single-output mixed group, include the leaf axis among the varying axes in the dependence argument but give it no span. If it alone varies, the same inheritance argument applies. Otherwise the earliest varying axis is binary and the previous charging bound holds. A wire with valid binary prefix and a leaf direction outside the targets qualifies for the same projection bounds as a target.

The $T-R$ nonraw targets and the necessary dimension increases therefore cost at least $T+(j/4-1)n^2$ additions in each slot, using that slot's own $T$. Reverse the decoder to obtain the test map as above. The transpose correction is $\sum_p r_p-n^2$ for live products. Charging the products themselves gives (1). The model requires evaluation of the prescribed products and maps. Replacing the full tensor by a decomposition that mixes different parent words is outside this bound.

### Cutting the leaf into disjoint boxes

Partition the scalar triples of a leaf into disjoint boxes of row, inner and column sizes $(du,ev,fw)$. A box uses a template of shape $(d,e,f)$ with $r$ products and $A,B,C$ distinct factor directions, expanded with classical $(u,v,w)$ products. Any invertible changes of the three local factor spaces preserving the identity and staying inside the box preserve the direction counts. Allow different templates and box shapes throughout the partition.

Charge each of the $Auv$ left directions weight $fw/t$. Its support lies in the row and inner sets of the box. If a direction occurs in several boxes, fix a nonzero coordinate of that direction. All those boxes contain that same row and inner coordinate. Their column sets must be disjoint. Thus the total weight on any left direction is at most one. The corresponding weights for the $Bvw$ right and $Cuw$ test directions are $du/t$ and $ev/t$. Adding twice the product count shows that the contribution of a leaf to the sum in (1) is at least
$$
 \sum_{\rm boxes}\frac{uvw}{t}\big(fA+dB+eC+2tr\big).
$$
The classical leaf contributes $3t^2+2t^3$. Since $\sum def\,uvw=t^3$, the lower bound on the **excess over classical** is
$$
 \sum_{\rm boxes}\frac{uvw}{t}\,\Delta_t,\qquad
 \Delta_t=fA+dB+eC+2tr-(2t+3)def. \tag{2}
$$
The uniform binary schedule with classical leaves attains (1). Thus any improvement by such a partition must use at least one box with $\Delta_t<0$. The argument allows reuse of the same direction across boxes.

### Which replacements fail at side eight?

For $r\le def$, $\Delta_t\ge\Delta_8$ whenever $t\le8$. A classical scalar has $\Delta_t=0$. For the following exact templates all entries are positive. The [Lille files](catalogue.py) are pinned by compressed-file digest. The table uses their actual proportionality classes.

| Template | $r$ | $A,B,C$ | $\Delta_8$ |
|---|---:|---:|---:|
| Binary | 7 | 7, 7, 7 | 2 |
| Hopcroft–Kerr $(3,2,3)$ | 15 | 15, 15, 15 | 18 |
| Lille 4 | 48 | 48, 48, 48 | 128 |
| Lille 5 | 93 | 90, 90, 90 | 463 |
| Lille 6 | 153 | 145, 145, 145 | 954 |
| Lille 7 | 249 | 237, 237, 237 | 2,444 |
| Lille 8 | 336 | 336, 336, 336 | 3,712 |

In particular at $j=4,t=8$, replacing any $m$ complete leaves by an extra binary level costs at least
$$
 2{,}903{,}232+16m,
$$
because a full binary box has $u=v=w=4$ and contributes $4^3\cdot 2/8=16$ extra operations. Partial boxes from this table cannot beat the baseline either. Other leaf tensors, cancellations across parents and more general mixed circuits remain open.

Run `python3 -B -S leaf_bound.py` to check the binary and rectangular templates and all 2,402 subset sizes. The [checker](leaf_bound.py) also accepts five local compressed [Lille catalogue](https://fmm.univ-lille.fr/) files in order 4 through 8, or `--download` to retrieve them. It checks the digests, all tensor coefficients and all direction counts before testing (2).
