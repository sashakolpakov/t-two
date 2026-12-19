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

## What the genus-one torsor contributes

On the manuscript's biquadratic $(1-x^2)v^2+2xv+x^2-1=0$, take two orbits of the four translations by two-torsion. For suitable choices of the two origins, **seven scalar products determine eight products of section values**. The divisor class of the eight points determines exactly when this works. Moving one origin generally restores the eighth independent value. These values occur as actual correction terms inside the block matrix multiplication circuit. [Curve, criterion and matrix construction](matrix-multiplication/two-orbit-interpolation.md)

| Construction on the torsor | Result for arbitrary complex matrices |
|---|---|
| Two four-point orbits | At size 16, two relations save 12 products. The 2,196-product circuit matches all 256 output polynomials. The relations were first found by linear algebra. |
| The same interpolation on a product of curves | At size 64, sharing corrections across two levels takes **104,856** products, down from **105,408** when each outer block is handled independently. The exact evaluator checks all 4,096 entries on a dense fixture. |
| Determinant on pairs of translates | Recovers Rosowski's **21, 46, 85** at sizes 3, 4, 5. [Paired sections](matrix-multiplication/paired-sections.md) |
| Differences of evaluations from a common origin | Recovers the Grochow–Moore simplex formula. Its **25, 61, 121** products at sizes 3, 4, 5 exceed the counts above. [Translated differences](matrix-multiplication/translated-differences.md) |
| Direct orbit trace and Fourier modes | Separated evaluation takes $n^3$ products. Fourier modes give $n$ products for circulants. Retaining the full dense matrix in the tested Fourier construction takes $n^3$. [Separated trace](matrix-multiplication/torsor-sections.md) · [Fourier modes](matrix-multiplication/translation-modes.md) |

The published 14,180-term LITA formula at size 32 gives **99,260** products at size 64 by composition with a seven-product size-2 formula. Among its right factors there are 717 repeated lines. Sharing the corresponding products brings that construction to **98,543**. The checker verifies the rational sharing exactly and the composed circuit on two dense inputs modulo 65,521. This bound uses the published outer tensor identity. The 552-product gain above measures what two-orbit interpolation adds to its own two-level circuit. These are counts of input-dependent scalar products. [Pinned LITA formula and verification protocol](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/README.md) · [Sharing checker](matrix-multiplication/lita_orbits.py) · [Two-level evaluator](matrix-multiplication/orbit_powers.py)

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

- **Shared corrections across blocks.** At size 16, two exact linear relations among the outer tensor's 48 right-factor squares remove 12 scalar products. All 256 outputs agree with ordinary multiplication using **2,196** products. At size 25, changing four pairs of outer summands and sharing corrections on either input gives **7,825**, down from 7,905 for independent leaves. A published size-25 scheme already uses 7,507. [Construction, comparisons and verification](matrix-multiplication/shared-corrections.md)

- **Local replacements in the scalar formula.** At size 3, any improvement of the 21-product circuit must change at least eight contributions. This follows from testing all subsets through seven gates while keeping the other contributions fixed. At sizes 4 and 5 we ruled out every replacement of up to four gates by fewer. At arbitrary sizes from 3 up, the two- and three-gate exclusions have uniform proofs. [Proof and counts](matrix-multiplication/local-obstruction.md) · [Larger subsets at size 3](matrix-multiplication/five_gate.py)
- **Size 3, bilinear.** The 23-term formula has seven cyclic triples and two cubes. Hold six triples fixed and try to replace all five remaining terms with four arbitrary rank-one terms. For each of the seven choices, the remaining tensor has matrix rank five when its last two indices are grouped. Four rank-one terms would give rank at most four. Freeing two triples instead leaves a seven-term budget. Twelve of the 21 choices have matrix rank eight. The other nine pass this necessary test and remain candidates. [Exact ranks and candidate pairs](matrix-multiplication/check.py)
- **Sizes 4 and 5, bilinear.** We grouped terms sharing a proportional factor and factored the matrix in the other two slots. The 48-term formula has distinct factors in each slot. In the 93-term formula, we tried both orderings and both unit signs for every eligible pair, giving 48 changes of basis. After each change we tested each slot for compression. The best counts remained 48 and 93. [Search](matrix-multiplication/reductions.py)
- **Restricting a size-5 formula to size 4.** We deleted one coordinate from each of the three index spaces in all 125 ways. The fewest surviving terms was 53. Compressing shared factors in all six slot orders brought that down to **50**. Deleting the third coordinate in each space was the unique winning restriction. Its 50-term formula passed all 4,096 coefficient checks. The independently verified 48-term construction gives the stronger size-4 bound. [Restriction and compression](matrix-multiplication/restrict.py)

## Bounds for any square size

Given $n$, `counts.py` compares the direct formulas with block decompositions. For a bilinear base of size $d$ using $r$ products, pad to $d\lceil n/d\rceil$ and multiply $r$ smaller blocks recursively. Alternatively take $q=\lfloor n/d\rfloor>0$, recurse on the leading $dq\times dq$ square, and add the $n^3-(dq)^3$ ordinary products outside it. Only bilinear base formulas act on matrix blocks. The innermost scalar computations can exploit commutativity.

For example, at $16\times16$ the direct scalar formula costs 2,296, independent size-4 leaves cost 2,208 and sharing their corrections gives **2,196**. The calculator includes the product-curve construction and the size-32 LITA base with its repeated right factors. In the bilinear model it also reports the general Alder–Strassen lower bound $2n^2-1$. [Count calculator](matrix-multiplication/counts.py) · [Alder–Strassen bound](https://epubs.siam.org/doi/10.1137/S0097539703438277)

## Two-orbit kernel versus LITA on Apple M5

**Interpolation reduced median GPU time in one of six cases.** The complete kernel ran faster than both of our factored LITA implementations in all six cases. The same kernel with interpolation disabled also beat both LITA implementations in all six. Direct Metal was fastest throughout.

### Measured GPU time

Each time is the median in **milliseconds per batch** of independent dense complex64 products. Lower is faster. The on and off columns use the same kernel with two-orbit interpolation enabled or disabled. The throughput ratio divides the faster LITA median by the on median for the same batch, using unrounded times. For example, at size 16 and batch 8,192, $16.8558/2.7856=6.05$ to two decimal places.

| Matrix size | Batch | On (ms) | Off (ms) | LITA (ms) | Packed LITA (ms) | Best LITA time / on time | PyTorch bmm (ms) | Direct Metal (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16×16 | 256 | 0.710 | 0.604 | 1.786 | 1.495 | 2.11× | 0.959 | **0.426** |
| 16×16 | 2,048 | 1.258 | 1.253 | 5.144 | 4.057 | 3.22× | 1.330 | **0.587** |
| 16×16 | 8,192 | 2.786 | 3.503 | 24.822 | 16.856 | 6.05× | 4.042 | **1.085** |
| 32×32 | 64 | 0.688 | 0.673 | 1.715 | 2.307 | 2.49× | 0.628 | **0.322** |
| 32×32 | 512 | 3.062 | 2.687 | 8.829 | 6.440 | 2.10× | 1.598 | **0.696** |
| 32×32 | 1,024 | 2.505 | 2.346 | 10.179 | 7.773 | 3.10× | 1.871 | **0.603** |

At size 16 and batch 8,192, interpolation reduced median time by 20.5% and won 15 of 24 paired rounds. In the other five cases, enabling it increased median time by 0.4% to 17.5%. The 2.10–6.05× ratios describe the two complete implementations compared in each row. The on/off timings show how much of that advantage can be attributed to interpolation.

### Arithmetic per matrix pair

These counts charge one multiplication of two input-dependent complex scalars. They exclude additions, constant coefficients, memory transfers and kernel launches. The orbit circuit mixes both inputs in some factors. LITA uses bilinear products, with one linear form from each input.

| Matrix size | Interpolation on | Interpolation off | Saved by interpolation | LITA | On versus LITA |
|---:|---:|---:|---:|---:|---:|
| 16×16 | 2,196 | 2,208 | 12 | 2,228 | 1.44% fewer products |
| 32×32 | 15,372 | 15,456 | 84 | 14,180 | 8.41% more products |

At size 16 a single Metal dispatch uses 48 block products with 16 lanes per $4\times4$ leaf. Each leaf forms 16 row corrections and 24 mixed products. The six pure products per leaf contribute to all four rows. Two orbit relations let the shader recover their incident sums for two leaves during output accumulation. This gives $48(16+24)+46\cdot6=2,196$ scalar products, down from 2,208 without interpolation. LITA uses 2,228 bilinear products. The saving of 12 scalar products costs extra sums, shared memory and masked lanes on this GPU. [Kernel](matrix-multiplication/orbit_kernel.py) · [Orbit identity](matrix-multiplication/two-orbit-interpolation.md)

The mixed products require commuting scalars. For example, an inner summand in the reverse order gives $E_{21}E_{12}=E_{22}$ where a product of arbitrary matrix tiles would need $E_{12}E_{21}=E_{11}$. At size 32 we use a bilinear Strassen step above the scalar kernel. The first dispatch fuses input sums into seven size-16 products and a second assembles the result. This costs 15,372 input-dependent complex products against LITA's 14,180. The scalar counts measure a different quantity from bilinear rank.

The LITA reference factors the published rational formulas into a shared lift, adjusted entries and short per-product sums. Setup checks every factored row against the pinned generator over the rationals. The two inputs share the preparation kernels. A third kernel computes the two final linear forms and their product. Three sparse gathers recover the output. The packed variant adds one dispatch. [Published LITA generator](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py) · [Metal reference](matrix-multiplication/lita_factored.py)

Each median uses 24 synchronized runs in randomized, balanced orders after three warmups. All methods start with the same contiguous resident inputs and preallocated workspace. Timings include packing, computation and output assembly. Across the six batches, the largest relative Frobenius errors against CPU complex128 were $3.68\times10^{-6}$ for the orbit kernel, $5.93\times10^{-5}$ for factored LITA and $1.10\times10^{-7}$ for direct Metal. Both size-16 orbit settings also passed all 131,328 coordinate and coordinate-pair probes exactly. [Benchmark](matrix-multiplication/orbit_bench.py) · [Samples, order and errors](matrix-multiplication/orbit-bench.json)

## Tile kernels and changes of basis

The following experiments measure a single large matrix product. They vary the bases in the three matrix index spaces and the choice of dense tile kernel.

Each product of a bilinear formula can operate on whole matrix tiles and use a dense matrix-multiply kernel (GEMM). For example, the size-4 formula forms 48 pairs of tiles and accumulates their products into 16 output tiles. Its practical cost also includes forming those tile sums, memory traffic and scheduling. GPU implementations of Strassen illustrate how the linear operations can be fused into a GEMM kernel. [Huang, Yu and van de Geijn](https://arxiv.org/abs/1808.07984)

The ordered bases in each of the three index spaces form a torsor under $\mathrm{GL}_4$. Changing them coherently preserves $\operatorname{tr}(ABC)$. We searched this freedom for sparser tile sums, then absorbed the transformations into the formula's coefficients. Fourteen elementary shears keep the 48 tile products and reduce additions from **960 to 504** when each linear form is evaluated separately. The counts include input preparation and output accumulation. The comparison is with direct evaluation of the original coefficient tables. Dumas, Pernet and Sedoglavic give an addition schedule with shared intermediates using 289 additions and 26 binary shifts. [Basis search and exact verifier](matrix-multiplication/tile_basis.py) · [Published straight-line program, §7](https://arxiv.org/html/2506.13242v7#S7)

On an Apple M5, the sparse basis reduced median latency against the original basis at all four tested sizes. Native PyTorch MPS complex matrix multiplication was faster than both. This experiment applies the bilinear formula to 48 **complex GEMM tiles**. The 2,196-product construction above uses a different implementation at its leaves. [Metal kernels](matrix-multiplication/gpu_tiles.py) · [Timings and errors](matrix-multiplication/gpu-tiles-result.json)

| Complex64 matrix size | Native GEMM | Original basis, 48 tiles | Sparse basis, 48 tiles |
|---:|---:|---:|---:|
| 256 | 0.834 ms | 0.990 ms | 0.922 ms |
| 512 | 2.210 ms | 3.205 ms | 3.065 ms |
| 1,024 | 7.116 ms | 10.937 ms | 9.726 ms |
| 2,048 | 47.162 ms | 61.629 ms | 53.581 ms |

Both tiled kernels prepare the inputs, execute a batched multiply, and accumulate into a preallocated output. Timings include all three steps. Each median uses 12 synchronized, interleaved runs after warm-up, with inputs and workspace resident on the device. Against a CPU complex128 reference at size 2,048, relative Frobenius errors were $8.11\times10^{-7}$ for native, $1.64\times10^{-6}$ for the original basis and $3.28\times10^{-6}$ for the sparse basis.

### Complex multiplication through three real kernels

The classical 3M decomposition provides another bilinear kernel choice. Write $A=X+iY$ and $B=U+iV$. Compute $P=XU$, $Q=YV$, and $R=(X+Y)(U+V)$. Then $AB=(P-Q)+i(R-P-Q)$. We tested three real FP32 GEMMs on the Apple M5 with complex64 input and output. The timings include packing the interleaved complex inputs into real matrices and combining the outputs. Both the scalar field and the kernel implementation matter for interpreting the count of three. [3M in high-performance matrix multiplication](https://www.cs.utexas.edu/~flame/pubs/blis5_toms_rev2.pdf) · [3M measurements](matrix-multiplication/gpu-gauss-result.json)

| Complex64 matrix size | Native complex GEMM | 3M, one batched call | 3M, three calls |
|---:|---:|---:|---:|
| 256 | 0.805 ms | 0.675 ms | 0.715 ms |
| 512 | 2.089 ms | 1.629 ms | 1.753 ms |
| 1,024 | 4.831 ms | 3.832 ms | 3.946 ms |
| 2,048 | 39.717 ms | 35.251 ms | 32.810 ms |

The batched implementation reduced median time by 11–22% against native in this run. The three-call implementation gave the lowest median at 2,048 with 17.4% lower latency. Its relative Frobenius error there was $1.15\times10^{-6}$ compared with $8.11\times10^{-7}$ for native. The experiment remeasured native in the same interleaved trials as 3M. Absolute native times varied between runs.

### Combining the sparse basis with real kernels

We fused the 48 tile combinations with 3M input packing, executed the resulting 144 real tile products in a single batched GEMM, and fused 3M reconstruction with output accumulation. The comparison includes the faster standalone 3M route from the preceding experiment at each size. Each route ran 12 times in balanced order. [Hybrid measurements](matrix-multiplication/gpu-hybrid-result.json)

| Complex64 matrix size | Native | Standalone 3M | Original basis + 3M | Sparse basis + 3M |
|---:|---:|---:|---:|---:|
| 1,024 | 3.416 ms | **2.668 ms** | 6.165 ms | 4.456 ms |
| 2,048 | 45.431 ms | **36.095 ms** | 49.565 ms | 39.697 ms |

The basis change cut median time by 19.9% at size 2,048 relative to the original-basis hybrid. That moved the implementation below native by 12.6%. At size 1,024 the hybrid still took longer than native. Standalone 3M was fastest at both sizes. At 2,048, relative Frobenius errors against the same CPU complex128 reference were $8.11\times10^{-7}$ for native, $1.15\times10^{-6}$ for standalone 3M and $4.61\times10^{-6}$ for the sparse hybrid.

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
python3 -B paired_sections.py
python3 -B translated_differences.py
python3 -B translation_modes.py
python3 -B orbit_match.py 3 4 5 6 7 8
python3 -B curve_corrections.py 4 4
python3 -B orbit_powers.py --levels 2 --inner 4
python3 -B tile_basis.py --search
python3 -B square_orientation.py 4 4 --tile-basis
python3 -B square_orientation.py 5 5 --flips
```

The LITA comparison additionally requires NumPy. Run `python3 -B lita_orbits.py` in the same directory to fetch the pinned archive and verify the sharing and dense fixtures.

The hardware runs used PyTorch 2.12.1 with MPS on macOS 26.4.1. The orbit benchmark also requires NumPy and runs the SHA-256-pinned upstream LITA Python generator during setup. Run from the same directory.

```sh
python3 -B orbit_bench.py --output orbit-bench.json
python3 -B gpu_tiles.py --strategy tiles --sizes 256 512 1024 2048 --rounds 12
python3 -B gpu_tiles.py --strategy gauss --sizes 256 512 1024 2048 --rounds 12
python3 -B gpu_tiles.py --strategy hybrid --sizes 1024 2048 --rounds 12
```
