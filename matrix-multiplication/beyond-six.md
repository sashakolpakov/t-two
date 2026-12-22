# When should we use more than six labels?

The answer depends on what we ask the labels to do. Sections 11.2–11.4
of the [paper](../manuscript/balanced-products.pdf) give the proofs.

* **Seven** is the minimum for eight independent products in the
  partition model. No cancellation between products is needed.
* **Eight** is the minimum if we also want two partial sums in each
  of the three slots. This lets us combine leaves before broadcasting
  them over a common omitted coordinate.
* **Nine** becomes useful for a different reason. A three-by-three
  block split has 27 terms. We can carry all of them at once.

These statements concern fixed positive omission sizes, with a common
partition of the labels in each row. The minima count labels needed
for the stated combinatorial properties. They do not minimize tensor
rank or floating-point time.

## Why seven can still be expensive

A seven-label row omits two, two and three digits. For equal digit
lengths, the three index ranges are therefore unequal. The resulting
point products can be long and thin. At order 4,096, the seven-label
example below uses fewer grid points than the six-label cycle, but
each point needs a 32 by 4 matrix times a 4 by 32 matrix. The cycle
multiplies two 8 by 8 matrices at each point.

| Schedule at 4,096 | Products in a row expansion | Grid points | Scalar products | Total operations |
|---|---:|---:|---:|---:|
| Six, cycle with pair reuse | 8 | 31,969,861 | 16,368,568,832 | 39,976,143,168 |
| Seven, four fixed centers | 8 | 5,812,941 | 23,809,806,336 | 57,304,189,440 |
| Eight, eight fixed centers | 8 | 40,790,793 | 20,884,886,016 | 54,303,701,264 |
| Nine, nine fixed centers | 8 | 347,095,365 | 22,214,103,360 | 62,443,844,240 |
| Eight, wider split | 16 | 82,918,607 | 21,227,163,392 | 69,924,453,824 |
| Nine, wider split | 27 | 858,612,642 | 23,182,541,334 | 109,645,524,441 |

The [direct comparison](beyond-six.csv) uses classical point products.
For each order $2^e$ it tries digit lengths $2^i$ for $1\le i\le
1+\lfloor(e-1)/d\rfloor$, where $d$ is the largest omission size.
We pad each dimension separately to a multiple of its block count
times its digit capacity. The table reports circuit upper bounds.
The six-label baseline uses [signed pair reuse](cycle_alias.py).
The wider constructions have no such discount.

## What changes with recursion?

We used [the same stopping rules](grid_crossover.py) above and below
one grid. At a point we can stop classically or pad odd dimensions
to even and split by standard Strassen, paying for all the maps.
A rectangular split with half-sizes $a,b,c$ costs $5ab+5bc+8ac$
in addition to its seven children. At a square node above the grid
we can also decline to use a grid at all.

For the full six-label cycle we try every integer digit length from
two up, with the shifted sections at odd lengths and signed pair
reuse. The nine-label method tries even lengths. Its 27 rows come
from dropping zero-based rows 12 and 13 of the [29-row support](centered.py).
Of the 406 ways to drop two rows, ten allow a cover of size at most
four in all three slots. These covers let us compute four projected
sums per slot. We have made no optimality claim for this deletion.

| Order | Nine versus full six | Nine versus discounted six |
|---:|---:|---:|
| 65,536 | −12.36% | −17.85% |
| 131,072 | −5.18% | −7.16% |
| 262,144 | 3.64% | 1.83% |
| 524,288 | 7.68% | 5.95% |
| 1,048,576 | 10.51% | 8.83% |
| 16,777,216 | 16.49% | 14.93% |

Positive numbers mean fewer arithmetic operations for nine.
The [full results](grid-crossover.csv) include the selected grid order,
digit length and an optimized standard tree without a grid. Zero in
both selection fields means the tree did not use a grid.

The discounted column deliberately favors six. It charges no block
transforms, counts only joins forced by points at which all eight
leaves are present, grants a pair-sharing allowance in every slot,
and keeps the transpose adjustment. The paper shows how adding
$6n^2$ converts the outer Strassen step into multiplication by seven.
Three explicit schedules then prove savings of at least 1%, 5% and
14% at **every power of two** from $2^{18}$, $2^{19}$ and $2^{24}$,
respectively, against this recurrence. The theorem covers the
specified full cycle. It leaves out cuts of the grid, nested grids,
different tensor decompositions and arbitrary sharing across sums.
These large orders are arithmetic examples. The [GPU trials](nine-trials/summary.csv)
cover smaller orders. Six was faster in every paired round.

## How the checker works

In [the support table](beyond_six.py), each integer encodes a set by
its bits. A digit in the center string specifies a slot that always
uses that label. A dash selects the weighted map of Section 7.
On a centered label the two possible partners have different excluded
points. If the active partner excludes $r$, enumerate the other $t$
points as $x_i$. The center takes $e_{x_i}-e_r$ and the partner takes
$e_{x_i}$. Their dot product is the identity. Two omissions leave
the center alone and its sum is zero. On the weighted labels three
omissions also vanish. This proves that the two kinds of label can
be mixed in one product.

For eight rows the program minimizes projected join additions over
binary trees by the [subset recurrence](projected-grid.md#exact-minimum-over-the-binary-trees).
The twelve-row option uses the trees from that proof. Larger examples
use explicit trees. The first seven- and eight-label witnesses were
found by constraint search. The certificates require no solver.

Run the following in this directory with Python and NumPy.

~~~sh
python3 -B check_beyond_six.py
python3 -B check_grid_paper.py
python3 -B beyond_six.py | cmp - beyond-six.csv
python3 -B grid_crossover.py | cmp - grid-crossover.csv
~~~

The first check performs integer contractions on the full small grids,
including a separate matrix per row for the independent examples.
The second reads the manuscript itself and scans all 262,144
exceptional-value patterns to check the printed nine-label polynomials.
