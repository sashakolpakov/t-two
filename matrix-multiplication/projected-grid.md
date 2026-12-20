# A twelve-product construction with minimum binary-tree addition counts

For the twelve-row support below, the same three trees minimize the number of additions in the projected sums for **every integer digit length $t\ge2$**. The total linear charge has leading term $4t^9$. Fourteen simultaneous products can still win when the individual matrix blocks get larger. The [single-product comparisons](packing-cover.md) price both options.

The [pruned encoding](live-fibres.md) reduces the cost of the individual axes before these tree sums are formed. The tree comparison below keeps its original scope.

## The construction

Use nine cyclic torsors with $m=t+1$ points each. A row consists of three disjoint triples $U,V,W$ covering the nine labels. In the left, right and output-test slots respectively, omit the indicated triple. Index an input block of the left array by the digits in $V,W$, a right block by $W,U$, and an output block by $V,U$. Each group of three digits has $t^3$ possible values. Our twelve rows are

~~~text
 U   V   W
478 016 235
367 028 145
567 018 234
568 127 034
468 027 135
347 068 125
356 278 014
456 078 123
458 167 023
348 267 015
678 012 345
345 678 012
~~~

The left slot is always active on labels $012$, the right on $345$ and the output test on $678$. Call that always-active slot the center of its label. The remaining two slots are partners, assigned excluded points 0 and 1 in slot order. In any row exactly one partner is active. With its excluded point $r$, let $x_a$ run over the $t$ other points. The center uses $P_a=\delta_{x_a}-\delta_r$ and the active partner uses $E_a=\delta_{x_a}$. The omitted factor is constant one. Both sections on this label use the same origin. Then $\sum P_a=0$ and $\sum P_a E_b=\delta_{ab}$.

Form the sum of encoded arrays in each slot. The bilinear algorithm multiplies the first two sums in order, then applies the transpose of the third map. To see the identity, expand the trilinear pairing. In a mixed term with rows $i,j,k$, any label repeated in $U_i,V_j,W_k$ leaves the centered section alone on that coordinate, killing the term. No label can occur three times. The [support checker](projected_grid.py) checks all $12^3$ choices and finds disjoint triples exactly for $i=j=k$. The surviving contractions use the displayed duality, proving the identity. This works for arbitrary rectangular blocks of formats $(i,j)$ and $(j,l)$ because no left and right factors are exchanged.

The choice of sections is the [two-excluded-point construction](sparse-grid.md) also used on [Solomonik and Bläser's fourteen-row support, Table 8](https://arxiv.org/pdf/2610.26563v2#page=42). Our twelve rows have a different incidence pattern. In each column two labels meet every omitted triple. The pairs $(4,6),(0,7),(1,3)$ work. Hence each column can first form two sums, each independent of some coordinate, and join them only once on the full grid. The fourteen-row column families each require at least three labels.

## How many rows can have that property?

**Twelve is maximal** for nine labels, triples of equal size, one always-active center per label, the disjointness test above and a pair hitting each column. At size twelve there is a single support up to row order and renaming labels within the three normalized center groups.

Here is a finite classification proof. Repeated triples in one column would violate the disjointness test by substituting an equal triple in a diagonal choice. Four always-active labels in one slot would leave at most $\binom53=10$ possible triples in that slot. Thus at twelve rows or more the nine labels divide into three center groups of size three. An extra always-active slot on any label would again force four centers in some slot.

In group $j$ let $X_j$ denote the set omitted by slot $j-1$ modulo three. Slot $s$ omits $X_{s+1}$ and the complement of $X_{s+2}$ in its group. The condition of three omissions makes all $|X_j|$ equal to a common $k$ in each row. For a mixed choice to partition the labels, the two specifications of each $X_j$ must agree. Thus different values of $k$ cannot mix.

The extreme layers $k=0,3$ each have one possible row. At $k=1,2$ encode the singleton or complementary singleton by its symbol in a three-letter alphabet. A layer is now a subset of 27 symbol triples. Each of its three pair projections must be injective. Joining the three pair projections must recover exactly that subset. Both requirements follow from the disjointness test, and conversely every mixed partition would give such a join.

The [classification code](cover_class.py) enumerates these subsets in increasing order and discards any invalid prefix. A repeated pair persists in every superset. An extra triangle likewise persists, since adding that triangle as a row would repeat its edges. The counts of valid layers are

| Rows | 0 | 1 | 2 | 3 | 4 | 5 | 6 | Larger |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Layers | 1 | 27 | 270 | 1,062 | 1,188 | 216 | 36 | 0 |

For a total of at least twelve, both interior layers therefore have at least four rows. Across all 13 possible size profiles, the program tests 184,032 combinations against all 36 pairs per column. Exactly 216 pass, all with profile $(1,5,5,1)$. Each five-row first layer has exactly one partner. The resulting set equals the orbit of the displayed support under the $(3!)^3$ relabelings. The scope of the classification excludes other digit counts, corrections and general tensor decompositions.

## Project the occupied points before forming sums

For a grid point let $D_s$ collect labels at which slot $s$ is the partner excluded by that point. In column $s$, a leaf with omitted triple $u$ is present exactly when $D_s\subseteq u$. Keep only points having some present leaf in **each** column. Let $R$ count them. A point outside this set would either multiply by zero or contribute to no output.

An internal sum node on leaves $S$ omits $O(S)=\bigcap_{i\in S}u_i$. Its table contains just the assignments on the remaining labels that extend to a kept point and have a present leaf in $S$. To test extendibility it suffices to fill the omitted positions with ordinary points, meaning neither excluded point. This is possible since $t\ge2$. Replacing an excluded value with an ordinary one can only shrink the $D_s$, so an extension exists exactly when this particular extension works.

The [counter](projected_grid.py) enumerates $3^9$ patterns. On each label the choices are the two excluded points and the ordinary class of $t-1$ points. A kept pattern with $e$ ordinary positions contributes $(t-1)^e$ to $R$. For a join omitting $O$, charge an addition only if both children have a present leaf and all positions of $O$ are ordinary. Its multiplicity is $(t-1)^{e-|O|}$, since those omitted positions are filled only to test existence. This charges each needed addition once. Each column of the twelve-row support has the same tree cost $H$ before transposition.

| Polynomial in $t-1$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $R$ | 12 | 261 | 1,290 | 2,679 | 2,862 | 1,755 | 648 | 144 | 18 | 1 |
| $H$ | 0 | 129 | 1,062 | 2,757 | 3,324 | 2,153 | 800 | 172 | 20 | 1 |

For $p$ rows, encoding the three centered axes in one column takes at most
$$
S=p(t-1)\sum_{a=0}^2 (t+1)^a t^{5-a}
$$
additions. Each signed sum requires $t-1$ additions with free signs. The partner sections merely place entries. If $H_1,H_2,H_3$ are the three tree costs, use
$$
L=H_1+S,\qquad M=H_2+S,\qquad Z=H_3+S+R-pt^6.
$$
The last formula transposes the **whole** third map, starting at its original inputs. Delete unused intermediates first. Every one of the $pt^6$ test inputs must survive since the diagonal identity depends on it. All $R$ outputs are live. Reversing the edges at a node exchanges sums with fan-out. Counting the incoming edges beyond the first in the two directions gives the difference $R-pt^6$. Charging every original stem addition before transposition is a valid upper bound even when some intermediate stem values die. In particular this argument does not require every centered leaf entry to survive.

For a real block product of format $(i,j,l)$ the map charge is $Lij+Mjl+Zil$. For complex inputs double that amount. At $t=8$ the twelve-row charge before block scaling is $1{,}710{,}900{,}772$, compared with $2{,}620{,}861{,}208$ for the projected fourteen-row construction. A single twelve-row batch computes fewer products, so the comparison for a full matrix includes all remaining work.

## Exact minimum over the binary trees

Fix the sections, the retained grid and one column. Consider all binary addition trees whose leaves are the twelve encoded arrays, each used once. At each node retain the projected table just defined. Write $Q_O(A)$ for the polynomial counting live assignments outside $O$ with at least one present row in $A$. For a split $S=A\sqcup B$, take $O=O(S)$. Both children are broadcast to that same set of coordinates. The addition polynomial of the join is
$$
Q_O(A)+Q_O(B)-Q_O(S).
$$
It depends only on the split and the column. Consequently each coefficient minimum for $S$ is the minimum over its splits of the corresponding join coefficient plus the two child minima, starting with zero at singletons. The [independent verifier](tree_minimum.py) evaluates this recurrence on all nonempty subsets, processing $(3^{12}-2\cdot2^{12}+1)/2=261{,}625$ unordered splits per column. It computes $Q$ by subset sums on masks of present leaves, independently of the witness trees.

In general different coefficients can favor different trees. Here **each supplied tree attains every coefficient minimum simultaneously**. Since $t-1$ is nonnegative, this proves optimality of the projected sum charges for every $t\ge2$. This statement concerns the trees. It leaves open circuits with shared intermediate results outside a tree and changes of the encodings.

There is also a leading-term lower bound for the separate linear maps with these sections. The $(t-1)^9$ all-ordinary points give pairwise nonproportional sums in each column. Changing a label changes an independent source in at least one row, and every row contributes. No such sum is a single source. Each addition can create at most one new projective linear form. Thus a forward map needs at least $(t-1)^9$ additions, and transposition gives at least $(t-1)^9+R-12t^6$ for the output. The resulting lower bound has leading term $4t^9$, attained by the three maps above.

## Reproduction

Run the following from this directory with Python and NumPy.

~~~sh
python3 -B cover_class.py
python3 -B tree_minimum.py
python3 -B projected_grid.py
~~~

The last script checks the support identities, the polynomials, the live additions against explicit array overlaps, and 35,594 output entries in six exact examples. These include Gaussian integer matrices with rectangular noncommuting blocks. The dense arrays simulate the algebra with zeros in discarded entries. The counts come from the projected circuit. The [outer checks and all-order arithmetic proof](packing-cover.md) describe how to assemble a single square product.
