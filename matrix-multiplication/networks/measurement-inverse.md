# Recovering a graph from its measured directions

Given a list of nonzero rational linear forms, the inverse returns vertex potentials and a scaled, oriented edge for every occurrence of a form, or certifies failure by exhaustive search. The inputs may arrive in any order, with independent nonzero scalings, in any common rational coordinate system. No block partition, matrix order, graph, product list or slot labels enter the algorithm.

For a list $f_1,\ldots,f_m$ of rank $r$, the required output is a graph on $r+1$ vertices, a grounded potential $P_0=0$ and $r$ linearly independent potential forms. Each input satisfies

$$
f_j=s_j(P_{v_j}-P_{u_j}),\qquad s_j\ne 0 .
$$

An edge can occur more than once. The test asks for freely variable vertex potentials modulo a constant. A choice of global ground joins the components of any disconnected realization at one vertex without changing any edge differences. Different choices of tree, orientation, grounding and graph realization can give the same measurements. The inverse returns one valid realization.

## Why a tree suffices

Choose any basis of input forms $b_1,\ldots,b_r$ by exact elimination and write each $f_j=\sum_e c_{je}b_e$. In a graph realization the basis edges form a spanning tree after choosing a connected realization. A cycle would give a dependence, and a forest of $r$ edges on $r+1$ vertices is spanning. Every other edge is the sum of the signed tree differences along the path between its endpoints. Thus the support $S_j=\{e:c_{je}\ne0\}$ must be exactly the edge set of a simple path. Its coefficients determine whether the independently rescaled forms can occur on that tree.

First split the search by joining basis indices that occur in the same $S_j$ and taking connected components of this relation. In a graph realization, the edges in one such component form a subtree. Each support is a connected path, and two supports sharing an edge have connected union. Singleton basis components are single edges. Conversely, if each component has a compatible tree and potentials, join those trees at one ground vertex. Since the component basis spans are independent, their non-ground potentials remain independent. This decomposition can make the search much smaller than its total input rank suggests.

## Search and scale test

Two tree paths intersect in a connected path whenever they share edges. Their coefficient vectors must be proportional over the whole intersection, since traversing it agrees up to reversing every sign and multiplying by a common scale. We reject inconsistent ratios before enumerating trees.

For a component with $k$ basis indices, start a tree with its first basis edge. Grow the two sides in breadth-first order, attaching new vertices to parents in order of creation and sorting the children of each parent by edge label. This includes every candidate tree up to vertex names. Rooting any tree at the distinguished edge gives such an ordering. At each step the part of each support already present must be empty or the edge set of a simple path, since the partial tree is connected. A failed test discards every extension.

Orient each tree edge as it was attached. Enumerate the paths and discard a tree if some $S_j$ is missing. On a surviving path write $\sigma_{je}=\pm1$ for the sign of edge $e$ along one traversal. Write its unknown oriented tree difference as $z_e b_e$. The target equation becomes

$$
c_{je}=s_j\,\sigma_{je}\,z_e.
$$

For any reference edge $h\in S_j$ it prescribes

$$
\frac{z_e}{z_h}=\frac{c_{je}\sigma_{je}}{c_{jh}\sigma_{jh}}.
$$

Set one $z_e$ per component to one, propagate the nonzero ratios, and reject if any prescribed ratio disagrees with the propagated values. Path supports alone can accept incompatible scales. Four directions $(1,0),(0,1),(1,1),(1,2)$ illustrate the discrepancy. In any two-edge basis tree both mixed forms would have to follow its single two-edge path, yet their coefficient ratios differ.

For a compatible tree add each $z_e b_e$ to the parent potential to obtain the child's potential. These potentials are independent after grounding because their tree differences are a scaled basis. Recover $s_j$ from any nonzero path coefficient. The [implementation](measurement_inverse.py) independently reconstructs every $s_j(P_{v_j}-P_{u_j})$ in the original ambient coordinates. The necessity and sufficiency of the tests make exhaustive rejection conclusive for rational input. The same ratios give rational potentials whenever a real free-potential realization of rational input exists.

The search is intended for modest component ranks. Before ordering and pruning, the number of possible growth sequences is bounded by $(k-1)!\,k!$ for rank $k$. A high total rank is manageable when the measured directions split into small independent components. This procedure reconstructs measurement geometry. The pairing of left, right and output measurements into actual products requires additional information.

## Reproduction

The default test takes each slot of each [structured multiplication circuit](structured-cubes.md) for $2\le n\le9$. It applies a common invertible shear and coordinate permutation, independently rescales each gate measurement, shuffles all rows and passes only the resulting vectors to the inverse. All 48 inputs reconstruct exactly, including parallel uses. The largest recovered basis component has rank four. On the seven right forms of the order-two Strassen circuit, the recovered graph has five vertices and three triangles sharing one edge. The four-direction rank-two example is rejected. The checker also reconstructs a ten-vertex graph on the thirteen [tetrahedral directions](order-three-cubature.md) and rejects the twenty directions of the [23-product algorithm](two-orbit-residuals.md).

```sh
python3 -B -S matrix-multiplication/networks/measurement_inverse.py
```

To invert another list, pass a JSON file containing an array of coefficient vectors. Integers or quoted fractions such as `"3/7"` preserve exact input values. The output gives the grounded vertex potentials and edges $(u,v,s)$ in input order, using zero-based vertex numbers. A JSON `null` records exhaustive rejection.

```sh
python3 -B -S matrix-multiplication/networks/measurement_inverse.py measurements.json
```
