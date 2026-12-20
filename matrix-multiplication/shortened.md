# Shortening the correction grids

The [centered construction](centered.md) evaluates whole correction grids. Some of those scalar products can be removed. A zero-padded factor can annihilate the last grid point in a direction where centering is unnecessary for that factor. In other directions a constant slot and a centered slot reduce a pairing of length $t+1$ to length $t$.

These are exact bilinear formulas for arbitrary complex inputs. The bounds below count input-dependent complex products. They use different linear maps and smaller grids than the [separate linear-cost calculation](batch-linear.md). Its operation totals and any timings cannot be attributed to the shortened schedule.

| Products in one batch | Order of each product | Full grids | Shortened grids | Saved |
|---:|---:|---:|---:|---:|
| 23 | 8 | 72,171 | 60,810 | 11,361 |
| 24 | 8 | 76,545 | 62,601 | 13,944 |
| 23 | 27 | 753,664 | 682,536 | 71,128 |
| 24 | 27 | 786,432 | 697,480 | 88,952 |
| 23 | 4,096 | 162,904,453,181 | 162,367,544,102 | 536,909,079 |
| 24 | 4,096 | 163,725,130,527 | 163,020,476,311 | 704,654,216 |

Each comparison keeps the same family of tripartitions. Small cases check the identity. Their product counts exceed classical multiplication. As a larger application, the 48-term size-4 outer tensor covers a single square product of order 16,384 with two batches of 24, using 326,040,952,622 products. At order 32,768 the 336-term size-8 tensor takes fourteen of these batches, giving 2,282,286,668,354. Other choices of outer level and batch sizes may improve the bounds.

## Choosing which factors to center

Use the [23 or 24 tripartitions](centered.py) of $F=\{0,\ldots,8\}$. A row $(U_i,V_i,W_i)$ gives the labels omitted from its left, right and output slots respectively. Omission means the factor is constant along that coordinate. Set $m=t+1$. The matrices in each product have order $t^3$.

We use the correction identity of Solomonik and Bläser, [§5.6, equations (82)–(94)](https://arxiv.org/pdf/2610.26563#page=16), with the following choice of local maps and participating rows. Let
$$
P=\begin{bmatrix}I_t\\-\mathbf1^\top\end{bmatrix},\qquad
Q=P(I_t-\mathbf1\mathbf1^\top/m),\qquad
E=\begin{bmatrix}I_t\\0\end{bmatrix}.
$$
Both $P$ and $Q$ have centered columns. Both $P^\top Q$ and $P^\top E$ equal $I_t$. Hence either pair contracts its coordinate exactly in the desired products. A transposed map means ordinary transpose throughout.

In a row the two active slots at a label ordinarily receive $P$ then $Q$ in slot order. Labels 6, 7 and 8 are always active in the left, output and right slots respectively. Give that always-active slot $P$ and its partner $E$. If two mixed rows omit one of these labels, its only active slot still has zero column sums. The [additional assignments](shortened.py) indexed by row, slot and label replace a few other active factors by $E$, with their partners set to $P$. The following check justifies these changes together.

For deletion $D$, the three participant lists initially consist of all rows whose corresponding omitted set contains $D$. For $|D|=2$, restrict each list to the projection on its slot of
$$
\{(i,j,k): U_i\cap V_j=V_j\cap W_k=U_i\cap W_k=D\}.
$$
Products of the resulting lists may include triples outside this set. Check the **entire Cartesian product** by the following test on every ordered triple $(i,j,k)$ of the batch.

* If a label is omitted twice and the remaining active factor uses $P$ or $Q$, summing over the label gives zero. That label is present in every grid that includes the triple.
* Otherwise sum $(-1)^{|D|}$ over precisely the deletions whose three participant lists contain the triple. This is the coefficient relative to the undeleted sum. Deleting an axis constant in all three slots divides by $m$, and the grid weight $(-m)^{|D|}$ restores that magnitude.

The [checker](shortened.py) requires coefficient one on the diagonal and zero on every surviving off-diagonal. For 23 rows the check finds 11,547 killed by centering, 597 canceled by the signed sum and 23 diagonal. For 24 the counts are 13,118, 682 and 24. This proves the cancellation for every positive integer $t$ because the tests depend only on the finite support and the identities above.

## Shortening a grid

First consider a label along which all participants in one slot omit the coordinate. Suppose all participants in another slot are centered on it. Holding the other indices fixed, write those two aggregate fibers as the constant $a$ and the vector $b$, and write the third as $c$. Then
$$
\sum_{\ell=0}^t a b_\ell c_\ell
=\sum_{\ell=0}^{t-1} a b_\ell(c_\ell-c_t).
$$
Restrict the first two slots to the first $t$ coordinates by $E^\top$ and difference the third by $P^\top$. These actions commute across different axes. The output slot receives the transpose of its action during reconstruction.

Now let $S$ consist of the remaining labels evaluated at their final index $t$. A row in one slot vanishes there if **any** label in $S$ uses $E$ on that row. Drop the entire position if, in at least one slot, **every** participant vanishes there. Such zeros persist through the first shortening step because it acts on other labels. Different rows may vanish for different reasons. For example, at deletion $02$ the two left rows disappear jointly when labels 4 and 8 are both final, although neither final label alone kills both rows.

The table describes the resulting grids. A string such as $02$ denotes the set $\{0,2\}$. In the third column each comma-separated set suffices to kill the position when all its indices are final. The fourth column counts retained products. Rows common to the two supports have the same counts.

| Deletion | Labels contracted to $t$ | Minimal sets of final indices to skip | Products |
|---|---|---|---:|
| $02$ | — | $6,7,34,18,48$ | $t^7+5t^6+7t^5+3t^4$ |
| $14$ | — | $6,7,25,08,28$ | $t^7+5t^6+7t^5+3t^4$ |
| $03$ | — | $6,7,8,25$ | $t^7+4t^6+5t^5+2t^4$ |
| $15$ | — | $6,7,8,34$ | $t^7+4t^6+5t^5+2t^4$ |
| $23$ | $4,5$ | $0,6,7,8$ | $t^7+t^6$ |
| $45$ | $2,3$ | $1,6,7,8$ | $t^7+t^6$ |
| $12$ (24 only) | $3,6$ | $5,7,8$ | $t^7+2t^6+t^5$ |
| $04$ (24 only) | $5,7$ | $3,6,8$ | $t^7+2t^6+t^5$ |

The main grid costs $m^9$. All six singleton deletions cost $m^8$ each, except that deletion $3$ in the 23-product schedule skips final sets $28$ and $78$, saving $2m^6-m^5$ by inclusion–exclusion. Every retained pattern $S$ contributes $t^{9-|D|-|S|}$ products. Summing gives
$$
\begin{aligned}
R_{23}(t)&=t^9+15t^8+90t^7+270t^6+475t^5+531t^4+390t^3+184t^2+50t+6,\\
R_{24}(t)&=t^9+15t^8+92t^7+276t^6+488t^5+556t^4+420t^3+204t^2+57t+7.
\end{aligned}
$$
These are upper bounds. Products could still coincide or admit other reductions. Each grid is a restriction of the original size, and at least one correction shrinks strictly in each schedule. Thus both improve the full-grid counts for every $t\ge1$.

## Exact execution

Run `python3 -B shortened.py` with NumPy. The checker enumerates the mixed terms, verifies the coefficients of the two counting polynomials from the surviving index sets, and executes four dense integer cases. It uses $mQ$ and $mE$ in place of $Q,E$ to keep the arithmetic integral. Each diagonal contributes $m^9$ times the desired product. The code divides out this factor and compares every entry to direct multiplication, checking the executed product count separately.
