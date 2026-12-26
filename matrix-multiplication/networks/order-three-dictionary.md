# Recovering 23 products from 24 measurement directions

Suppose we know a list of candidate linear forms on one $3\times3$ matrix. Can we recover which forms to apply in the three slots, how to pair them, and with what signs? For the dictionary below, **minimizing the sum of absolute coefficients uniquely recovers a 23-product algorithm**. Its two cubes and seven cyclic triples emerge even when the optimization treats every ordered triple separately.

## Data supplied to the inverse problem

Use the 20 distinct one-mode directions of the Ballard–Ikenmeyer–Landsberg–Ryder (BILR) decomposition, augmented by all nine coordinate forms and the trace. After removing duplicates there are 24 forms. Thus the algorithm receives a candidate list informed by a known solution. It also receives directions sufficient for ordinary 27-product multiplication. Each form has integer coefficients of greatest common divisor one, and the first nonzero coefficient in row-major order is positive. These conventions fix the scale and sign. The [script](order_three_dictionary.py) lists the one-mode input. The published signed products appear in [BILR, Appendix A.3](https://arxiv.org/abs/1801.00843).

Write $v_0,\ldots,v_{23}$ for the forms in lexicographic order of their coefficient vectors. Set $d_{ijk}=v_i\otimes v_j\otimes v_k$ and $T(A,B,C)=\operatorname{tr}(ABC)$. The following problem has 729 coefficient equations and 13,824 real unknowns.

$$
\min_{x}\ \sum_{i,j,k}|x_{ijk}|
\qquad\text{subject to}\qquad
\sum_{i,j,k}x_{ijk}d_{ijk}=T .
$$

Any number of the forms may be unused. The objective charges coefficient magnitude in the specified primitive normalization. Rescaling forms changes this objective. Minimizing the number of products, minimizing mass on unit Frobenius directions, and learning the one-mode directions from $T$ alone are separate inverse problems. The [right-support result](two-orbit-residuals.md) allows unconstrained left and output directions under its own support hypothesis.

## Recovering and certifying the formula

The [checker](order_three_dictionary.py) supplies a rational dual tensor $Y$ with denominator 60. Its 45 nonzero cyclic coordinate orbits specify all its entries. Each candidate triple's score is $s_{ijk}=\langle Y,d_{ijk}\rangle$. Integer contractions verify the following properties.

| Quantity | Exact value |
|---|---:|
| $\langle Y,T\rangle$ | 23 |
| Ordered triples with $\lvert s_{ijk}\rvert=1$ | 23 |
| Largest $\lvert s_{ijk}\rvert$ among the other 13,801 triples | $54/60$ |
| Rank of the 23 selected tensor columns | 23 |

For every feasible $x$,
$$
23=\sum_{i,j,k}x_{ijk}s_{ijk}\ \le\ \sum_{i,j,k}|x_{ijk}|.
$$
Set $x_{ijk}=s_{ijk}$ on the 23 columns with unit absolute score, and zero elsewhere. Their signed sum matches $T$ in all 729 entries. Thus the bound is attained. At equality the strict score gap forces every coefficient outside those 23 columns to vanish. Linear independence then forces all the remaining coefficients to equal the recovered signs. This proves uniqueness over all real signed coefficients in the full dictionary.

For a concrete reconstruction, the following table gives one triple per cyclic orbit. Include all rotations of each row. Indices are zero-based as defined above.

| Triple | Coefficient | Number of ordered triples |
|---|---:|---:|
| $(7,7,7)$ | $+1$ | 1 |
| $(19,19,19)$ | $+1$ | 1 |
| $(0,5,9)$ | $-1$ | 3 |
| $(2,6,21)$ | $-1$ | 3 |
| $(3,16,9)$ | $+1$ | 3 |
| $(3,18,17)$ | $+1$ | 3 |
| $(8,22,15)$ | $-1$ | 3 |
| $(10,13,14)$ | $-1$ | 3 |
| $(12,23,16)$ | $+1$ | 3 |

For any exact representation of mass at most $23+\delta$, the same dual bound gives an off-support mass of at most $10\delta$. Indeed each unit of absolute coefficient outside the recovered support incurs a gap of at least $1-54/60$.

## Reproduction

The default check uses Python's standard library. It expands the dual tensor, scores every ordered column, checks their signed sum and linear independence exactly, and compares the recovered formula to the published one. From the repository root run

```sh
python3 -B -S matrix-multiplication/networks/order_three_dictionary.py
```

The optional recovery uses NumPy and SciPy to solve the full linear program from the dictionary and $T$, with the stored dual, product triples, signs, and cyclic symmetry absent from the solver inputs. It prints the recovered signed triples and then checks the result against the integer certificate.

```sh
python3 -B matrix-multiplication/networks/order_three_dictionary.py --discover
```
