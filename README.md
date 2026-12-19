# t-two

How many scalar multiplications suffice to multiply two arbitrary complex $n\times n$ matrices exactly? A formula for all entries of $AB$ gives an upper bound. Establishing a minimum also requires a lower bound.

## Counts for small matrices

Each multiplication of two input-dependent complex scalars costs one. Additions and multiplications by fixed constants are free. **Scalar formulas** may mix entries of both inputs in either factor of a product. **Bilinear formulas** use products of the form $L(A)M(B)$, with both forms linear. Their minimum count is the tensor rank $R_{\mathbb C}(n)$.

| Matrix size | Scalar formula | Bilinear formula | Ordinary entry-by-entry formula |
|---:|---:|---:|---:|
| 2 | 7 | 7 | 8 |
| 3 | 21 | 23 | 27 |
| 4 | 46 | 48 | 64 |
| 5 | 85 | 93 | 125 |
| 6 | 141 | 153 | 216 |
| 7 | 217 | 249 | 343 |
| 8 | 316 | 336 | 512 |

**At size 3 the answer to “can 22 multiplications suffice?” is yes for complex scalar arithmetic.** Makarov gave a 22-product formula and Rosowski reduced the count to 21. A 22-product *bilinear* formula over the complex numbers remains a separate open question. The recent rank-23 result of Tomar, Rousseau and Rudich covers integer coefficients and the field with two elements. [Makarov](https://doi.org/10.1016/0041-5553(86)90203-X) · [Rosowski](https://arxiv.org/abs/1904.07683) · [Tomar, Rousseau and Rudich](https://arxiv.org/abs/2612.19539)

## Where the counts come from

For the scalar column, pair columns $j<k$. Form the shared product $s_{jk}=b_{jk}b_{kj}$. For each row $i$, form

$$
p_{ijk}=(a_{ij}+b_{kj})(a_{ik}+b_{jk})-s_{jk}.
$$

Add $p_{ijk}$ to both outputs $ij$ and $ik$. For each output $ij$ add the correction

$$
a_{ij}\left(b_{jj}-\sum_{k\ne j}(a_{ik}+b_{jk})\right).
$$

Expansion gives $\sum_k a_{ik}b_{kj}$ at output $ij$. The construction uses $\binom n2$ shared products, $n\binom n2$ mixed products, and $n^2$ corrections. Their sum is $n(n^2+2n-1)/2$ for every positive $n$. The checker counts the actual gates and expands every output in the polynomial ring on the $2n^2$ input entries. [Rosowski, §2](https://arxiv.org/pdf/1904.07683) · [Scalar checker](matrix-multiplication/commutative.py)

For the bilinear column, size 2 uses Strassen's seven products. At sizes 3 through 8 we checked every one of the $n^6$ coefficients of $\operatorname{tr}(ABC)=\sum_{ijk}a_{ij}b_{jk}c_{ki}$ against the stated decomposition, using exact arithmetic. The coefficients of $c_{ki}$ recover entries $(AB)_{ik}$. Size 3 uses Appendix A.3 of Ballard, Ikenmeyer, Landsberg and Ryder. Sizes 4 through 8 use SHA-256-pinned formulas from the Lille catalogue. [Cyclic size-3 formula](https://arxiv.org/abs/1801.00843) · [Lille collection](https://fmm.univ-lille.fr/) · [48-product formula](https://arxiv.org/abs/2506.13242) · [93- and 153-product formulas](https://arxiv.org/abs/2502.04514)

## Searching for fewer products

- **Scalar formulas.** In the pair construction above, replacing two products by one or three by two is impossible at every size from 3 up when every other contribution is fixed. For sizes 3, 4 and 5 we also ruled out every replacement of four by three. The replacements may use arbitrary complex linear forms and output weights. At size 5 alone there are 2,024,785 quartets, of which 50 needed the final quadratic-form argument. [Proof and counts](matrix-multiplication/local-obstruction.md) · [Exact checker](matrix-multiplication/scalar_reductions.py)
- **Size 3, bilinear.** The 23-term formula has seven cyclic triples and two cubes. Hold six triples fixed and try to replace all five remaining terms with four arbitrary rank-one terms. For each of the seven choices, the remaining tensor has matrix rank five when its last two indices are grouped. Four rank-one terms would give rank at most four. Freeing two triples instead leaves a seven-term budget. Twelve of the 21 choices have matrix rank eight. The other nine pass this necessary test and remain candidates. [Exact ranks and candidate pairs](matrix-multiplication/check.py)
- **Sizes 4 and 5, bilinear.** We grouped terms sharing a proportional factor and factored the matrix in the other two slots. The 48-term formula has distinct factors in each slot. In the 93-term formula, we tried both orderings and both unit signs for every eligible pair, giving 48 changes of basis. After each change we tested each slot for compression. The best counts remained 48 and 93. [Search](matrix-multiplication/reductions.py)
- **Restricting a size-5 formula to size 4.** We deleted one coordinate from each of the three index spaces in all 125 ways. The fewest surviving terms was 53. Compressing shared factors in all six slot orders brought that down to **50**. Deleting the third coordinate in each space was the unique winning restriction. Its 50-term formula passed all 4,096 coefficient checks. The independently verified 48-term construction gives the stronger size-4 bound. [Restriction and compression](matrix-multiplication/restrict.py)

## Bounds for any square size

Given $n$, `counts.py` compares the direct formulas with block decompositions. For a bilinear base of size $d$ using $r$ products, pad to $d\lceil n/d\rceil$ and multiply $r$ smaller blocks recursively. Alternatively take $q=\lfloor n/d\rfloor>0$, recurse on the leading $dq\times dq$ square, and add the $n^3-(dq)^3$ ordinary products outside it. Only bilinear base formulas act on matrix blocks. The innermost scalar computations can exploit commutativity.

For example, $16\times16$ takes at most **2,208** complex scalar products by combining the 48-product size-4 bilinear formula with the 46-product scalar formula at its leaves. The direct scalar formula uses 2,296. In the bilinear model, the program also reports the general Alder–Strassen lower bound $2n^2-1$. [Count calculator](matrix-multiplication/counts.py) · [Alder–Strassen bound](https://epubs.siam.org/doi/10.1137/S0097539703438277)

## Reproduce

From the repository root, use Python 3.10 or later. The catalogue, bilinear reductions and restriction checks fetch the pinned Lille files. The scalar checker, cyclic rank check and count calculator run offline.

```sh
cd matrix-multiplication
python3 -B commutative.py 2 3 4 5 6 7 8
python3 -B scalar_reductions.py 3 4 5 --gates 2 3 4
python3 -B check.py
python3 -B catalogue.py
python3 -B reductions.py
python3 -B restrict.py --compress 5
python3 -B counts.py 3 4 5 9 16 25
```
