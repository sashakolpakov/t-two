# Coupled changes of basis save one addition in each binary encoder

The three forward maps of an order-eight decomposition with $343$ products
can be evaluated in **326, 326 and 327 signed additions**. Transposing the
third costs $606$. This improves the three-level transported binary maps by
two additions. At order 128 with one more binary level and classical
side-eight leaves, the improvement is 512 real operations, from 2,903,232
to 2,902,720. These are exact arithmetic counts with free signed wires.
They make no claim about elapsed time or optimality.

## Coordinate action

Use the three seven-term lists of [the binary formula](binary-obstruction.md#the-three-slot-maps)
with indices $0,\ldots,6$. Write $r,h,c$ for **bits** selecting exchanges
of the two rows, inner indices and columns of the product, respectively.
In the four-entry row-major lists the corresponding permutations are XOR
by $2r+h$, $2h+c$ and $2r+c$ in the left, right and test slots. These
permutations preserve the trilinear multiplication tensor by simultaneous
renaming of its contracted indices.

Use the unchanged formula on axes one and two. For each resulting term
pair $(i,j)$ choose the following action on axis three.

| $(i,j)$ | Row bit | Inner bit | Column bit |
|---|---:|---:|---:|
| $(0,4)$ | 1 | 1 | 0 |
| $(2,4)$ | 0 | 1 | 0 |
| $(5,4)$ | 0 | 1 | 1 |
| $(6,0)$ | 0 | 1 | 0 |
| $(6,3)$ | 1 | 0 | 0 |
| $(6,4)$ | 0 | 1 | 1 |
| $(6,5)$ | 0 | 0 | 1 |
| All others | 0 | 0 | 0 |

Each of the $49$ pairs receives a full seven-term decomposition of the
same third tensor. Summing over the pairs gives the order-eight tensor,
using interleaved row and column digits. All three slots use the **same**
action for any given pair.

## A shared wire in each input

In each input pick forms with $S+U=A$ and $V=P+\epsilon Q$.
Let $[v,w]$ denote $v\otimes S\otimes w$ on the left and
$S\otimes v\otimes w$ on the right. Use row-major coordinate forms
$(a,b,c,d)$ on the left and $(e,f,g,h)$ on the right.

| Input | $S$ | $U$ | $A$ | $P$ | $Q$ | $\epsilon$ | $V$ |
|---|---|---|---|---|---|---:|---|
| Left | $c+d$ | $a-c-d$ | $a$ | $d$ | $c$ | 1 | $c+d$ |
| Right | $f-h$ | $e-f+h$ | $e$ | $e$ | $f$ | $-1$ | $e-f$ |

Compute the following three additions in each case.
$$
 Z=[S,P]-\epsilon[U,Q],\qquad
 [S,V]=Z+\epsilon[A,Q],\qquad [U,V]=[A,P]-Z .
$$
Both identities follow by expansion. The four inputs and both outputs
are directions of the corresponding slot after the coupled coordinate
changes. The summands of $Z$ have independent factors on both varying
axes, so $Z$ has flattening rank two. Its two consumers give simple
tensors with different factors. The two input calculations use different
wires but depend on one common choice of the seven flips.

This uses two freedoms together. The [fixed-target bound](binary-obstruction.md)
allows a shared mixed gate varying on two axes but fixes the directions.
The adaptive bound allows varying directions but restricts mixed groups
to a single simple output. This circuit has varying directions **and**
a mixed group with two simple outputs.

## A small finite circuit certificate

Normalize every factor by making its first nonzero entry positive.
Restore the product of the three signs on each output wire. In each
slot start with the $4^3=64$ raw words. The allowed new words are the
$343$ target directions and the following helpers.

* Left, nine helpers. Use the left $S$. Take $(S,c,k)$ for $k=a,b,d$, then $(a-c,c,c)$,
  then $(S,v,c)$ for $v=a,b,d$ and $(v,S,c)$ for $v=b,d$.
* Right, nine helpers. Use the right $S$. Take $(f,S,k)$ for $k=e,g,h$,
  then $(f,e-f,f)$, then $(v,S,f)$ for $v=e,g,h$ and $(S,v,f)$ for $v=g,h$.
* Test, eleven helpers. Write $s$ for normalized term
  4, $m$ for the missing raw coordinate of the original formula, and
  $R$ for its three raw target directions. Take $(s,m,k)$ for all four
  raw $k$, then $(s,v,m)$ and $(v,s,m)$ for $v\in R$, then $(s,s,m)$.

Perform synchronous rounds. For each absent allowed word, vary just
one factor. If that factor equals a signed sum of two directions whose
corresponding words were both available before the round, insert the
word with one gate. In round four on both inputs add the two simple outputs
of $Z$ as well, using three gates in total for the pair. All four inputs
are available by the end of round three.

| Slot | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | New simple words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Left | 63 | 44 | 50 | 45 | 30 | 32 | 21 | 25 | 13 | 2 | 325 |
| Right | 63 | 44 | 51 | 43 | 29 | 34 | 20 | 22 | 17 | 2 | 325 |
| Test | 64 | 46 | 56 | 56 | 37 | 34 | 19 | 10 | 5 | 0 | 327 |

Each slot has $27$ raw targets. Hence the table accounts for
$343-27$ new targets plus all helpers in each slot. The extra gate
for $Z$ brings each input total to $326$. The live test tape reverses in
$327+343-64=606$ additions by summing fan-outs minus one.

Run `python3 -B -S mixed_binary.py`. The [verifier](mixed_binary.py)
checks all local tensor coefficients for each action, reconstructs the
synchronous rounds, checks every signed entry of all three linear maps
against the required products of factors, and checks liveness. It also
contracts the actual tapes over the integers, comparing all $64^3$ tensor
coefficients to order-eight multiplication, and runs a dense integer
product through the transposed test map.

## Keeping the saving when appending binary axes

For $j\ge3$, put $q=j-3$ and append $q$ uniform binary axes. Perform
their external basis changes first, apply the depth-three circuit on
each of $4^q$ fibres, then perform the remaining internal maps of those
$q$ axes on each of the $343$ outputs. In a slot of cost $b$ at depth
three, this costs

$$
 \frac{64q\,4^q}{4}+4^q b+343(7^q-4^q)
 =7^j-4^j+j4^{j-1}-(327-b)4^q.
$$

The rank and the test transpose correction are unchanged. Thus the
saving at order $n=2^jt$ with the same side-$t$ leaves is
$2\cdot4^{j-3}t^2=n^2/32$. For $t=8$ this holds at all powers of two from
$64$ upward relative to the corresponding uniform transported binary
schedule. The saving grows quadratically, so its fraction of the binary
schedule tends to zero. It does not prove an advantage over every other
choice of base or leaf.
