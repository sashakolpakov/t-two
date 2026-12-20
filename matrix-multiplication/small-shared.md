# Sharing signed pairs at fixed product count, orders three through eight

Use the same rank-one terms and factor normalizations as in the
[reference menu](weighted_cover.py). Reuse a scaled input across all rows
that need the same magnitude, with either sign. In each forward map,
count occurrences of pairs $u_i\pm u_j$ with $i<j$, identifying a pair
with its negative. Replace a most frequent pair used in $k\ge2$ rows
by a new wire, preserving its sign in each row. Each substitution costs
one addition and removes one addition from each of the $k$ rows.
The [implementation](small_shared.py) breaks ties by the insertion order
of the pair counters, deleting counters when they reach zero.
Sum the remaining wires in each row.

For a forward slot with $m=d^2$ inputs, $r$ outputs, $a$ additions and
$s$ fixed nonunit scales, a live tape has $2a+s+r$ uses of $m+a+s$
wires, counting the outputs as uses. Reversing it adds the contributions
to each wire, so the transpose costs $a+r-m$ additions and $s$ scales.
The following bills charge that correction on the third slot only.
The forward columns give the three addition counts before transposition.
The final columns compare additions plus fixed nonunit scales, with
signs and copies free.

| Order $d$ | Products $r$ | Forward adds | Adds with transpose | Scales | Original linear | Shared linear |
|---:|---:|---|---:|---:|---:|---:|
| 3 | 23 | 16, 16, 16 | 62 | 0 | 92 | 62 |
| 4 | 48 | 99, 77, 80 | 288 | 54 | 700 | 342 |
| 5 | 93 | 128, 128, 128 | 452 | 12 | 1,049 | 464 |
| 6 | 153 | 207, 217, 198 | 739 | 22 | 2,290 | 761 |
| 7 | 249 | 431, 379, 402 | 1,412 | 127 | 3,736 | 1,539 |
| 8 | 336 | 820, 876, 1,074 | 3,042 | 416 | 14,352 | 3,458 |

These are constructive upper bounds. The counts compare to independent
row evaluation of the same tensors. Reuse is available to either side
of a comparison that permits changes to the linear circuit.

## An explicit order-three certificate

The [local tensor](check.py) is from
[Ballard, Ikenmeyer, Landsberg and Ryder, Appendix A.3](https://arxiv.org/pdf/1801.00843#page=27).
Number the input wires 1 through 9 in row-major order. Each of the
following pairs gives the signed summands of the next wire, in order
from 10 through 25.

~~~text
(4,-7)  (1,3)   (2,-8)   (5,6)   (10,-11)  (9,-12)  (5,9)  (-5,8)
(4,5)   (-7,12) (3,-15)  (1,-10) (8,9)     (6,-9)   (23,14) (-5,-7)
~~~

Read the first slot at the following signed wire indices.

~~~text
16, 1
(9,17,13) (18,-11,-2) (-7,2,-13) (-3,19,10)
(20,7,21) (22,5,24) (25,-14,-15)
~~~

The two singletons remain fixed in each slot. Rotate every triple left
by one position in the second slot and by two in the third. This lists
exactly the two cubes and the seven cyclic orbits. The decoder uses the
transpose of the third slot, with the trace output indices exchanged.
Hence $16+16+(16+23-9)=62$ additions suffice.

## Reproduction

Run the following in this directory for the order-three check using
only this checkout and Python's standard library.

~~~sh
python3 -B -S small_shared.py
~~~

For orders four through eight, use the original compressed Maple tensor
files from the Lille catalogue. The source links are
[4](https://fmm.univ-lille.fr/4x4x4_tensor.mpl.bz2),
[5](https://fmm.univ-lille.fr/5x5x5_tensor.mpl.bz2),
[6](https://fmm.univ-lille.fr/6x6x6_tensor.mpl.bz2),
[7](https://fmm.univ-lille.fr/7x7x7_tensor.mpl.bz2) and
[8](https://fmm.univ-lille.fr/8x8x8_tensor.mpl.bz2).
With these files present, the following command checks all six bases.

~~~sh
python3 -B -S small_shared.py 4x4x4_tensor.mpl.bz2 5x5x5_tensor.mpl.bz2 \
    6x6x6_tensor.mpl.bz2 7x7x7_tensor.mpl.bz2 8x8x8_tensor.mpl.bz2
~~~

The checker enforces the compressed-file SHA-256 digests in
[catalogue.py](catalogue.py), applies [the same order-four basis
change and term normalizations](tile_basis.py) as the original table,
and verifies every coefficient of the resulting trace tensor. For each
map it checks all standard basis inputs against the required coefficient
rows, verifies liveness, and compares both bills to the tables.
