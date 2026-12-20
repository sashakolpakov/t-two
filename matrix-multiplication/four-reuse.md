# Order four with the same 48 products and 241 linear gates

Start with the [aligned rank-48 maps](four_left.py). The
[replacement schedule](four_reuse.py) keeps every signed coefficient of
each of the 48 factors in each slot, in order. In particular the 16
left-side relations remain available for sharing.

| Forward map | Old additions | Old scales | New additions | New scales | Saving |
|---|---:|---:|---:|---:|---:|
| Left | 69 | 16 | 68 | 10 | 7 |
| Right | 68 | 15 | 60 | 7 | 16 |
| Test | 69 | 7 | 57 | 7 | 12 |

A subtraction has the price of an addition. Signs and copies are free.
Transposing the test map adds $48-16=32$ additions to the forward price.
Indeed a forward tape with $a$ binary sums and $s$ unary scales has
$2a+s+48$ incoming contributions in reverse. The first contribution to
each of the $16+a+s$ live wires is free, leaving $a+32$ additions and
$s$ scales. The new linear bill is $78+67+64+32=241$, saving 35 over
276. Both schedules still call exactly 48 child products.

## Construction and proof

Regard each wire as a rational vector in dimension 16. A relation
$w_i=w_j+w_k$ permits recovering any one of the three from the other
two for one addition or subtraction. The search considered these
alternative definitions, paid scalings and additional helpers that
occurred in multiple signed sums. It retained definitions admitting a
topological order and eliminated wires unused by the outputs. One
example on the right reuses $w_{100}=w_{78}-w_{84}$ to form
$w_{83}=-w_{100}-w_{94}$, $w_{88}=w_{100}+w_{52}$ and
$w_{76}=w_{64}-w_{100}$. The cost includes the helper itself.

The fixed certificate is the three lists of rules in
[four_reuse.py](four_reuse.py). Their indices refer to the aligned
forward tapes before pruning. Starting at the 48 outputs, the verifier
builds each dependency once and rejects cycles. The signed output vector
of a linear map on all 16 input basis vectors determines that map. The
verifier compares these vectors exactly, checks all 16 left relations,
and compares the transpose on the 48 test basis vectors. It independently
sums the 48 rank-one tensors and checks all $16^3$ entries against matrix
multiplication. The proof uses the fixed schedule alone, with no search
or optimality assumption.

Run with a local copy of the [pinned Lille archive](catalogue.py).

~~~sh
python3 -B -S four_reuse.py --source /tmp/t2lille48.mpl.bz2
~~~

The 35-gate improvement applies per scalar position of the aligned
maps. Comparisons to other methods still require charging the child
products and any padding, basis changes or assembly they use.
