# Why the eight block products use six labels

Six is the smallest number of labels that lets eight rows leave at most
sixteen triples after the partition test in the model below. On six labels
with two digits per index, the [two-cross-term construction](weighted-sections.md#a-single-product-with-two-surviving-cross-terms)
minimizes this count. The [cycle](cycle-eight.md) achieves a different
optimum when we require two stars per slot and distinct edges.

| Labels | Omission sizes | Minimum triples | Mixed triples |
|---:|:---:|---:|---:|
| 3 | 1,1,1 | 116 | 108 |
| 4 | 1,1,2 | 64 | 56 |
| 5 | 1,1,3 | 40 | 32 |
| 5 | 1,2,2 | 26 | 18 |
| 6 | 2,2,2 | 10 | 2 |
| 6, distinct edges with two-star covers | 2,2,2 | 16 | 8 |

## What is being minimized

Each of eight indexed rows partitions the same labels into three nonempty
sets of fixed sizes. A slot omits its set and uses the other two. Pick one
row independently in each slot. Count the ordered choices whose three
omitted sets partition all labels. Of the 512 choices, eight diagonal
choices always count. Rows may repeat unless explicitly excluded.

A label omitted at least twice kills a term by the zero mean of the
remaining section or the zero sum of the weights. A partition passes
this test. The count precedes signs, further cancellations and evaluating
individual grid points. It gives no bound on tensor rank or running time.
In particular the two six-label constructions cancel their mixed terms
because the eight products share blocks. We make no assertion that the
smaller-label minima yield a correct product.

## Exhausting the smaller supports

Up to slot permutation every split through five labels has a singleton.
Sort its label frequencies in decreasing order by renaming labels. Call
them m(i). Within each group of rows with first omission i, enumerate
multisets of m(i) second omissions from the remaining labels. The third
omission is forced. This covers every support up to row order.

Let B and C be the frequency vectors of the second and third omissions.
For disjoint sets j,k let W(j,k) be the frequency of the one label outside
their union, and set W to zero on overlapping sets. The count is the
integer contraction BᵀWC. A family may be skipped when the sum of m(i)²
already reaches the incumbent, since choosing the same row in slots two
and three and any matching singleton in slot one gives that many triples.
The program recounts each minimizing example directly over all 512 choices.

## Six labels and three pairs

A repeated edge in any slot adds at least two mixed choices by exchanging
that slot between the two rows. To rule out counts below ten we can
therefore assume eight distinct edges per slot. For the first family of
eight edges out of fifteen, quotient by all label permutations. This gives
24 representatives. Try all 6,435 second families for each representative.

For every disjoint pair of edges from the first two families, put the
pair in the bucket indexed by the complementary edge. Selecting a third
family costs the sum of its eight bucket sizes. Each selected bucket must
supply one diagonal pair, using each first and second edge once.
A score at most nine forces seven singleton buckets with disjoint row
assignments. Try every such seven. The last two unused edges must be
disjoint and their complement must have bucket size at most two.
None of the 154,440 family pairs permits this completion. The ten-term
example attains the bound.

## Paying for two partial sums

If two labels meet every edge in a slot, each leaf can be assigned to
one of the two labels it omits. The corresponding partial sum is independent
of that coordinate. This is the reason to accept more mixed terms.

For a given pair of centers there are nine incident edges. Choosing eight
distinct ones removes either the edge joining the centers or an edge from
a center to an outside vertex. These two types are each transitive under
relabeling and have different degree sequences. Use one representative
of each in the first slot and all 135 eligible families in each remaining
slot. For every candidate with cost below the incumbent, search the
selected buckets in increasing size, taking one pair per bucket without
reusing an edge on either side. This is exactly the condition for arranging
eight diagonal rows. The minimum is sixteen, achieved by the cycle with
four cancelling pairs.

Run `python3 -B omission_minimum.py` from this directory with assertions enabled.
The [enumerator](omission_minimum.py) checks both existing six-label witnesses.
