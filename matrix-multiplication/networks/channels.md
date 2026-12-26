# Where do the channels come from?

Working notes on the choice of a continuous problem. The examples concern exact bilinear algorithms over the reals. All costs count scalar products of a left and a right linear form. Additions, conditioning and data movement need separate treatment.

The most useful test of the network picture may be whether it explains why there are seven products in Strassen's algorithm. Suppose we knew nothing about its seven linear forms. Where would we even look for them?

## 1. What the boundary has to remember

Let $A$ have $m\ge1$ rows and $n\ge2$ columns, and let $B$ be $n$ by $n$. Hold $B$ fixed. The boundary datum is the linear operator $R_B$ sending $A$ to $AB$. It has rank $m\,\mathrm{rank}(B)$.

Allow right measurements $b_e(B)$. A linear response $F_e$ to $A$ on channel $e$ gives the problem

$$
R_B=\sum_e b_e(B)F_e,
\qquad \text{cost}=\sum_e\mathrm{rank}(F_e).
$$

This is an exact price. A rank factorization of $F_e$ gives that many products with the same right factor. Conversely any collection of products with that factor gives an operator of at most that rank. This works for an arbitrary set of admissible measurements, including a continuum from which only finitely many are used. Allowing all measurements gives the ordinary bilinear rank problem.

Take potentials $x_v$ on $n^2+1$ terminals modulo a common shift, in linear bijection with $B$. Write $B=\sum_v x_v Z_v$, where $\sum Z_v=0$. Use the measurements $x_u-x_v$ on oriented edges. Comparing coefficients gives

$$
\operatorname{div} F(v)=R_{Z_v}.
$$

There is the network. Its conserved quantities are operators. The same edge can carry several independent scalar products. A cycle allows any operator to circulate without changing the boundary data.

**Why the usual Green solution misses the saving.** With a scalar conductance on each edge, solving the Poisson problem entry by entry makes each current a scalar linear combination of the demands. Every nonzero current is again $R_C$ for some matrix $C$, and costs at least $m$. At least $n^2$ currents are necessary since the boundary data span that dimension. No choice of positive scalar conductances can beat $mn^2$ this way. The same obstruction holds for any linear routing with coefficients independent of the operator entries. The freedom that matters is the part of the circulation outside the space of right multiplications.

## 2. Even a whole cycle can do nothing

Here is a basis-independent argument. Let $B$ range over a $d$-dimensional linear subspace. If the right forms have at most one linear dependence, the cost is at least $md$.

Discard zero forms. If some current costs at least $m$, restrict $B$ to the kernel of that form and use induction on $d$. The dimension and number of forms each fall by at least one, with the dimension falling by exactly one. The surviving forms still separate the restricted inputs. The induction starts at dimension zero.

Otherwise all currents cost less than $m$. The evaluation image cannot contain a coordinate vector, since that would make one current a nonzero right multiplication. Hence the image is a hyperplane with every coefficient of its equation nonzero. Rescale coordinates to make it the zero-sum hyperplane. The preimages $B_i$ of $e_i-e_0$ form a basis. Each $R_{B_i}$ and each $R_{B_i-B_j}$ is a difference of two currents, hence has rank less than $2m$. Thus $B_i$ and their pairwise differences have rank one.

Two independent rank-one matrices whose difference has rank one share either their left factor or their right factor, up to scale. Comparing any third with the first two forces the same choice throughout. If the matrices are $u v_i^T$, the images of $R_{B_i}$ jointly span dimension $md$ since the $v_i$ are independent. If they are $u_i v^T$, apply the same argument to the transpose operators. This proves the bound.

When the forms split into groups whose spans make a direct sum, restrict the inputs to annihilate all other groups and add the bounds. In particular a graph with free potentials modulo constants and no edge in two simple cycles cannot save any products. Its only relations are the individual cycle sums, on disjoint sets of edges. Additional restrictions on the potentials would change this argument.

A second obstruction concerns the left rows. Write each current in $n$ by $n$ blocks, each block mapping one column of $A$ to one output column. If all the $m$ by $m$ blocks across all channels preserve a common complete flag over the complex numbers, put them in upper triangular form simultaneously. At each diagonal position the currents have to span the full $n^2$-dimensional space of one-row right multiplications. A block upper triangular map has rank at least the sum of the ranks on its diagonal after grouping by flag position. Summing costs gives at least $mn^2$. In particular commuting blocks cannot give a saving. Both obstructions concern the whole representation, and survive a change of row basis.

## 3. A continuous choice with an exact answer

The trace splits off a one-dimensional subspace of the dual of the matrix algebra. Make it the common measurement $b=\mathrm{tr}(B)$. Choose a trace-one matrix $Z_*$ and a basis $Z_i$ of the traceless matrices consisting of rank-one matrices. Define $P_i$ by

$$
B=b Z_*+\sum_{i=1}^{n^2-1} v_i Z_i,
\qquad v_i=\langle P_i,B\rangle_F.
$$

Allow $b$ itself and **every** measurement $v_i-\lambda b$ with $\lambda$ real. Up to rescaling these are whole projective lines through a common point. We have selected the lines, leaving the points on them free. The restriction to these lines is substantial.

The minimum cost is

$$
m(n^2-1)+k.
$$

Here $k$ is the least integer for which there are real maps $E:\mathbb R^m\to(\mathbb R^n)^k$ and $D:(\mathbb R^n)^k\to\mathbb R^m$ such that

$$
DE=I_m,\qquad D(I_k\otimes P_i^T)E
\quad\text{is diagonalizable over the reals for every }i.
$$

Different $i$ may use different eigenbases. In particular $k\ge\lceil m/n\rceil$. At $m=n$ the lower bound $n^3-n+1$ is attained exactly when every $P_i$ is real diagonalizable. In that case the active values of $\lambda$ on line $i$ at minimum cost are precisely its distinct eigenvalues. Products with the same right form are combined and zero currents omitted.

### Why the formula holds

Write $H$ for the current on $b$, and $F_{i\lambda}$ for the others. Coefficient comparison gives

$$
\sum_\lambda F_{i\lambda}=R_{Z_i},\qquad
 H=R_{Z_*}+\sum_{i,\lambda}\lambda F_{i\lambda}.
$$

Each line costs at least $m$. First we can move any excess to $H$ at no increase in total cost. On one line split the currents into $r$ rank-one terms $u_j w_j^T$ with respective parameters $\lambda_j$. Their unweighted sum has rank $m$. If $w_j=\sum_{l\ne j} a_l w_l$, discard term $j$ and replace $u_l$ by $u_l+a_l u_j$. This preserves the unweighted sum. The change in the weighted sum has a common left factor $u_j$, so it costs at most one extra rank on $H$. Do the transpose operation for dependent left factors. When both families are independent the number remaining has to be $m$. Zero terms can simply be removed.

In a minimal factorization of $R_{Z_i}$ all terms have their image in its image and vanish on its kernel. Because $Z_i$ has rank one, that image and the corresponding input quotient are copies of $\mathbb R^m$. In these coordinates the terms resolve the identity into $m$ rank-one maps. Their column and row bases are inverse. Weighting them by $\lambda_j$ therefore gives a map $A\mapsto Q_i A Z_i$ with $Q_i$ real diagonalizable. Conversely its spectral projections give exactly such a resolution, of total cost $m$.

Now write a rank-$k$ factorization $H(A)=\sum_{j=1}^k D_j\mathrm{tr}(E_j A)$, with $D_j$ of size $m$ by $n$ and $E_j$ of size $n$ by $m$. Expand each matrix unit of the right factor in the basis $Z_*, Z_i$. This gives

$$
 H(A)=\left(\sum_j D_jE_j\right)A Z_*
 +\sum_i\left(\sum_j D_j P_i^T E_j\right) A Z_i.
$$

The coefficients are unique since left and right matrix units together give a basis of all operators on $A$. Put the $D_j$ side by side and stack the $E_j$. Coefficient comparison gives exactly the two conditions above. The construction reverses by spectral resolution. This proves the minimum formula.

### Why the nodes are forced in the square case

The reduction just given produces a minimal solution with $m$ terms on each line. Could another optimum use extra terms there? Take the partial trace $\tau$ that sums the $n$ diagonal column blocks of an operator. Thus $\tau(A\mapsto Q A Z)=\mathrm{tr}(Z)Q$ and $\mathrm{rank}\,\tau(H)\le n\,\mathrm{rank}(H)$.

On line $i$ write the sum of the $m+s_i$ rank-one terms as $UV=R_{Z_i}$ and their weighted sum as $U L V$ with $L$ diagonal. If $\mathrm{rank}(U)=m+a$ and $\mathrm{rank}(V)=m+d$, the rank inequality for a product gives $a+d\le s_i$. A change of column basis makes $Z_i$ into $E_{12}$ since it has rank one and square zero. Partial trace is unchanged by this conjugation. The image of $U$ contains the full output column 2 and the row space of $V$ contains all functionals of input column 1. Each diagonal block of $ULV$ outside column 2 has rank at most $a$, and the block at column 2 has rank at most $d$. For $n\ge2$ this yields

$$
 m\le n\,\mathrm{rank}(H)+(n-1)\sum_i s_i.
$$

At $m=n$ and total excess one, $H$ must have rank one and all $s_i$ vanish. Now $DE=I_n$ means the maps are inverse. Each $Q_i$ is similar to $P_i^T$. The parameters in any minimal resolution are its eigenvalues, including multiplicities when counted by rank. This proves the assertion about every optimum.

## 4. The graph that comes out

Take $Z_*=e_n\mathbf1^T$. For $i<n$ use $(e_i-e_n)\mathbf1^T$ and for $i\ne j$ use $-E_{ij}$. The coordinates are $B_{ii}$ for $i<n$ and $B_{ii}-B_{ij}$ for $i\ne j$. The dual matrices are $E_{ii}$ and $E_{ii}-E_{ij}$. Each is an idempotent. Its two eigenvalues are zero and one.

Consequently at $m=n$ the measurements are $b$, and $v_i,v_i-b$ for each $i$. Draw terminals at $0,b,v_i$. The graph has one edge from $0$ to $b$, and a two-edge path between those terminals for each basis direction. Every triangle shares the same edge. The number of edges is smaller than the number of products when $n>2$, since the two spectral ranks on a path are $1$ and $n-1$.

For $n=2$, write $B=((e,f),(g,h))$ by rows. The four nonzero terminal potentials are $e+h,e,e-f,h-g$. Their seven differences along these edges give, up to signs, $e+h,e,h,e-f,h+f,h-g,e+g$. The central product is $(A_{11}+A_{22})(e+h)$. For each other coordinate the two spectral pieces are

$$
(v_i-b)P_i^T A Z_i+v_i(I-P_i^T) A Z_i.
$$

Each costs one product. Add the central product times the identity. The answer is $AB$, a seven-product version of Strassen. The signs and transpose choices need no fitting.

For arbitrary $m$, divide the rows into groups of at most $n$. Every leading principal compression of these $P_i$ is again idempotent, including a possible zero. In each group take the truncated trace times the truncated identity for the central term, equivalently pad the last group with zero rows and retain just its original rows. The achieved cost is $m(n^2-1)+\lceil m/n\rceil$.

The count $n^3-n+1$ in the square case is familiar from [Grochow and Moore](https://arxiv.org/abs/1708.09398). Its relative saving tends to zero. The point of this calculation is the inverse direction. A continuum of allowed right factors has picked a discrete support. The rigidity applies within the specified family only. Connections between matrix extensions and cubature are also classical, as discussed by [Koiran](https://arxiv.org/abs/2401.01302).

## 5. Watch two nodes merge

For $n=m=3$ replace just $Z_1$ by $(e_1-e_3)(1,c,1)$, with the last factor a row. The only changed dual matrices are

$$
P_{12}=c E_{11}-E_{12},\qquad
P_{32}=E_{33}-E_{32}+(1-c)E_{11}.
$$

For $c\ne0$ both are diagonalizable over the reals. The first has nodes $0,c$ and projection $P_{12}/c$ at the latter. As $c$ approaches zero the projections become arbitrarily large. At zero the first matrix is a nonzero nilpotent and the lower bound 25 becomes impossible. Exactly 26 products suffice. Use $I-E_{12}$ at zero and $E_{12}$ at $-1$ on that line before taking transposes. These sum to the identity, have weighted sum $-E_{12}$ and cost four. All other lines still cost three.

The matrix multiplication tensor stayed fixed. The family of admissible measurements changed. This distinction matters when interpreting a collision as an obstruction. In this small example one can see both the blowup of the spectral projections and the extra product required at the collision.

[channels.py](channels.py) checks all coefficients of the resulting bilinear maps by rational arithmetic for $2\le n\le6$, $1\le m\le2n+1$ and for five values of $c$. Its [output](channels.json) records the costs. The tests check constructions. The lower bounds follow from the arguments above.

## 6. The unresolved choice

The [energy calculation](concentration.md) shows that on the seven-edge graph a continuous family of energies can force symmetry breaking. The graph in that calculation is fixed.

We chose one common direction, the trace. That leaves $n^2-1$ lines each carrying at least $m$ products. Any substantial asymptotic improvement must change that choice. A natural variable is a whole subspace of common measurements, with a traceless complement replaced by the common kernel.

There is a precise compatibility question here. If a local coordinate can mix with several common measurements, the same $m$ rank-one terms must now resolve several weighted sums. At cost $m$ the corresponding matrices on the left rows must be diagonal in a **single** real basis on that line. Conversely joint spectral projections suffice. This is local commutativity. The earlier flag obstruction shows why global commutativity would destroy the gain. With several common measurements, moving excess terms into their joint response also has a different cost.

Which intrinsic subspaces of the multiplication tensor permit many such local resolutions while keeping the entire common response cheap? This is the part that choosing a graph at the outset would conceal.
