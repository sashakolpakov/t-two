# A retained arithmetic saving at finite matrix orders

For **every integer order from 17,000 upward** there are explicit schedules using fewer real arithmetic operations than the minimum of the recursive family below. The guaranteed reductions start at **2% for complex inputs** when both sides may convert to three real products, and **1% for real inputs**. Under direct complex arithmetic the guarantee starts at order 10,000.

The reference can change bases or stop at any depth. It includes 28 even LITA sizes, Strassen–Winograd and six other small bilinear bases. The additional operation available to the new schedules is simultaneous evaluation of several subproducts. Both sides include padding, all additions, subtractions, fixed nonunit scalings and reconstruction. These are exact-arithmetic comparisons between specified circuits. They establish neither GPU throughput nor an optimum over all matrix algorithms.

The [extension to a square core and three rectangular products](rim-cover.md) lets both sides optimize a narrow remainder. That option lowers the sufficient thresholds to 10,000 for complex inputs with conversion and 13,500 for real inputs at a guaranteed saving of 0.5%.

## Finite orders

Each number in the two cost columns counts **real operations for one square matrix multiplication**, including any padding. Negative savings are losses. The last column recomputes the best reference with its fixed scalings made free, keeping every charge on the candidate. The candidate column always uses a batch, even when falling back to the reference would be cheaper.

### Complex inputs with three-real-product conversion available

| Order | Reference | With batching | Saving | Saving against free scales |
|---:|---:|---:|---:|---:|
| 1,024 | 2,889,751,552 | 4,051,709,556 | -40.21% | -44.29% |
| 2,048 | 19,563,332,608 | 23,750,855,842 | -21.40% | -23.47% |
| 3,072 | 60,185,113,600 | 67,467,176,280 | -12.10% | -13.45% |
| 4,096 | 134,283,615,232 | 139,475,150,808 | -3.87% | -4.89% |
| 6,144 | 414,805,765,120 | 404,675,579,040 | 2.44% | 1.76% |
| 8,192 | 929,346,454,528 | 851,633,954,048 | 8.36% | 6.76% |
| 10,000 | 1,674,187,678,048 | 1,534,601,888,000 | 8.34% | 2.82% |
| 12,288 | 2,875,038,576,640 | 2,503,743,956,160 | 12.91% | 8.31% |
| 16,384 | 6,280,393,535,096 | 5,486,937,500,672 | 12.63% | 8.15% |
| 17,000 | 6,924,592,988,160 | 6,540,914,153,400 | 5.54% | 1.23% |
| 32,768 | 41,352,327,262,208 | 37,382,671,781,888 | 9.60% | 6.80% |
| 65,536 | 278,910,657,400,832 | 232,093,975,662,864 | 16.79% | 15.28% |
| 131,072 | 1,910,152,068,067,328 | 1,472,403,803,373,312 | 22.92% | 22.11% |

### Real inputs

| Order | Reference | With batching | Saving | Saving against free scales |
|---:|---:|---:|---:|---:|
| 1,024 | 1,000,190,976 | 1,528,847,435 | -52.86% | -59.36% |
| 2,048 | 6,668,872,704 | 8,452,796,079 | -26.75% | -29.93% |
| 3,072 | 20,422,261,760 | 23,703,879,330 | -16.07% | -18.14% |
| 4,096 | 45,352,252,416 | 49,413,832,854 | -8.96% | -10.55% |
| 6,144 | 139,710,817,280 | 142,948,770,600 | -2.32% | -3.38% |
| 8,192 | 312,146,340,864 | 298,126,466,944 | 4.49% | 3.68% |
| 10,000 | 566,377,317,529 | 533,853,413,320 | 5.74% | 4.13% |
| 12,288 | 964,995,660,800 | 866,808,962,400 | 10.17% | 9.13% |
| 16,384 | 2,163,746,681,856 | 1,885,973,095,936 | 12.84% | 9.60% |
| 17,000 | 2,401,782,185,236 | 2,260,962,766,368 | 5.86% | 1.91% |
| 32,768 | 14,370,533,167,104 | 12,688,866,310,144 | 11.70% | 7.71% |
| 65,536 | 95,315,915,452,416 | 84,258,942,831,432 | 11.60% | 9.23% |
| 131,072 | 646,100,141,297,664 | 526,633,734,612,096 | 18.49% | 17.22% |

### Direct complex arithmetic

| Order | Reference | With batching | Saving | Saving against free scales |
|---:|---:|---:|---:|---:|
| 1,024 | 3,334,436,352 | 4,271,079,300 | -28.09% | -31.31% |
| 2,048 | 22,676,126,208 | 25,347,985,168 | -11.78% | -13.42% |
| 3,072 | 69,855,408,640 | 72,732,401,472 | -4.12% | -5.20% |
| 4,096 | 156,073,170,432 | 149,063,233,472 | 4.49% | 3.68% |
| 6,144 | 482,497,830,400 | 433,404,481,200 | 10.17% | 9.13% |
| 8,192 | 1,081,873,340,928 | 942,986,547,968 | 12.84% | 9.60% |
| 10,000 | 1,915,849,270,400 | 1,739,660,421,680 | 9.20% | 4.65% |
| 12,288 | 3,286,435,543,040 | 2,888,806,971,840 | 12.10% | 8.06% |
| 16,384 | 7,185,266,583,552 | 6,344,433,155,072 | 11.70% | 7.71% |
| 17,000 | 7,930,722,785,280 | 7,563,730,238,352 | 4.63% | 0.85% |
| 32,768 | 47,657,957,726,208 | 42,129,471,415,716 | 11.60% | 9.23% |
| 65,536 | 323,050,070,648,832 | 263,316,867,306,048 | 18.49% | 17.22% |
| 131,072 | 2,219,127,960,803,328 | 1,681,971,970,447,872 | 24.21% | 23.52% |

The [older comparison](batch-linear.md) at 16,384 and 32,768 specifies fixed LITA compositions. The optimized reference here can be much cheaper. The [rank calculation](order-cover.md) also has a different objective, minimizing products while ignoring the linear maps. For instance at 4,096 a product-count improvement coexists with an arithmetic loss against the complex reference that allows conversion.

## Guaranteed reductions

Each bound holds at **every** subsequent integer order. Values are conservative. An empty claim in the final column means the proof for that band only compares the fully priced schedules.

| Input model | Starting order | Normal reference | Reference with free fixed scalings |
|---|---:|---:|---:|
| Complex, conversion available | 17,000 | 2% | — |
| | 30,000 | 4% | 2% |
| | 32,768 | 5% | 2% |
| | 60,000 | 8% | 5% |
| | 131,072 | 10% | 10% |
| Real | 17,000 | 1% | — |
| | 30,000 | 4% | 1% |
| | 40,000 | 5% | 2% |
| | 60,000 | 8% | 5% |
| | 131,072 | 10% | 10% |
| Direct complex | 10,000 | 0.1% | — |
| | 12,288 | 1% | — |
| | 20,000 | 2% | — |
| | 26,000 | 4% | 2% |
| | 32,768 | 7% | 5% |
| | 65,536 | 8% | 8% |

## The common reference

Let $w=1$ for real inputs and $w=2$ for complex inputs. An entry addition, subtraction or fixed real scaling costs $w$ real operations. A direct scalar product costs one real operation or six real operations respectively. Copies, signs on coefficients, transpositions and permutations are free. We count a multiply and add as two operations even on hardware with fused instructions. The cost omits data movement, storage management, any choice of precision and numerical compensation.

A base of order $d$ has $r_d$ block products, $a_d$ linear additions and $s_d$ nonunit fixed scales across both inputs and the output. Its cost on subblocks of order $m$ is $r_d F(m)+w(a_d+s_d)m^2$.

* The order-two Strassen–Winograd schedule uses seven products and 15 additions. For example for row-major blocks $a,b,c,d$ and $e,f,g,h$, form $s_1=c+d$, $s_2=s_1-a$, $s_3=a-c$, $s_4=b-s_2$, $t_1=f-e$, $t_2=h-t_1$, $t_3=h-f$, $t_4=t_2-g$. Use $p=(ae,bg,s_4 h,d t_4,s_1 t_1,s_2 t_2,s_3 t_3)$. Form $u=p_1+p_6$, $v=u+p_7$, $z=u+p_5$. The output is $(p_1+p_2,z+p_3,v-p_4,v+p_5)$.
* The [order-three cyclic tensor](check.py) of [Ballard, Ikenmeyer, Landsberg and Ryder](https://arxiv.org/pdf/1801.00843#page=27) gives $(23,92,0)$. Sizes four through eight use the [Lille tensors](https://fmm.univ-lille.fr/), with the sparse change of basis at four and normalized terms at five through eight.
* All even orders 10 through 64 use the [pinned LITA generator](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py) with the same three sparse stages per slot. For $d=2j$ their counts are
$$
r_d=(8j^3+36j^2+34j+12)/3,\quad
a_d=(56j^3+699j^2+580j+102)/3,\quad
s_d=144j^2+180j+146.
$$
The [base checker](practical_bases.py) gives the stage counts and checks this finite range against the generator. The underlying published LITA identities are taken as inputs. Counting generator rows does not prove the identities.

For the real and direct complex references, take the exact minimum
$$
F(n)=\min\left\{ w(2wn-1)n^2,\ \min_{d}\{r_dF(\lceil n/d\rceil)+w(a_d+s_d)\lceil n/d\rceil^2\}\right\},
$$
using only the first option for $n=1$. A path ends with a classical multiplication at its chosen size. Padding is to whole blocks, and the maps charge the entire padded computation. Each of the $r_d$ products has the same dimension, so independent recursive optimization costs exactly $r_d$ times the minimum.

For complex inputs with conversion, also allow $3F_{\mathbb R}(n)+5n^2$ at **each** complex node. This is the three-real-product identity with $P=AC$, $Q=BD$, $S=(A+B)(C+D)$ and output $(P-Q)+i(S-P-Q)$ for $(A+iB)(C+iD)$. The five linear maps are charged. The second comparison sets $s_d=0$ everywhere in this reference only, including in its real subtrees. Write $F_0$ for that minimum. The minimum of these monotone schedules is nondecreasing, by induction using the ceiling recurrence.

This family permits arbitrary depths, variable bases and arbitrary classical stopping sizes. It does not optimize shared additions across levels, specialized rectangular decompositions, odd LITA bases, external batch algorithms, or alternative transformations of the same tensor. The [separate product comparison](batch-comparison.md) includes published batch formulas.

## Charging the extra operation

Choose an outer base $d$, a batch size $p$ of 14 or 24, a digit length $t$ and an inner block size $k$. The padded order is $b=dq$ with $q=kt^3$. Write $(R,A)$ for the products and scalar linear operations in the [sparse 14-product grid](sparse-grid.md) or the [full 24-product grid](batch-linear.md). The 24-product counts here use the full schedule to include the verified linear maps. The [shortened corrections](shortened.md) have separate product-only bounds.

Every point of the grid now computes a matrix product of order $k$ with the same reference options, including conversion when admitted. The linear maps repeat on $k^2$ entries. This lifts a bilinear identity to matrices because each term preserves left-to-right multiplication order. Inputs shared by the outer decomposition impose only a linear restriction on an identity for arbitrary batches.

Let $r_d=ph+u$, $0\le u<p$. A batch costs $J=R F(k)+wAk^2$. The total charged at $b$ is
$$
T_b=w(a_d+s_d)q^2+hJ+\min\{uF(q),J\}.
$$
The last choice covers leftover terms individually or pays for a full batch padded with zero inputs. The search takes $6\le t\le25$, $1\le k\le64$, $r_d\ge p$, and keeps the cheapest sufficient endpoint, dropping dominated choices. The program stops generating $k$ after the first endpoint beyond the proof window for each fixed $p,t,d$. The proof needs only feasible schedules.

**Worked example.** At 8,192 with conversion, choose $(d,p,t,k)=(4,14,8,4)$. This gives 48 blocks of order 2,048, in three groups of 14 plus six ordinary products. Each occupied point costs $3(2\cdot4-1)4^2+5\cdot4^2=416$ real operations. For the six singles the optimal recursion uses 32 followed by conversion, three Winograd levels and a classical real order-eight leaf. Substitution gives 851,633,954,048 operations. The best unbatched schedule costs 929,346,454,528.

### How much comes from the excluded points?

Hold every choice in that example fixed, including the linear trees. The full grid keeps every product, even those with structurally zero contribution. With a single excluded point shared by the two partners, the [mask count](sparse_grid.py) retains 379,191,296 products per batch. Two different excluded points retain 378,519,960. The per-slot sum trees have identical occupancy counts in both cases. Only the joint mask changes.

| Grid decision at 8,192 | Operations for the complete complex product |
|---|---:|
| Evaluate all grid points | 862,741,814,240 |
| Skip zeros, same excluded point | 852,471,781,376 |
| Skip zeros, distinct excluded points | 851,633,954,048 |

So the change from one to two excluded points saves 837,827,328 operations. Most of the improvement over the recursive reference is already present with full batching. The full-grid control here uses our maps on the published support. It is not a timing of the authors' code.

## Proof for every order

Put $\omega=\log_{32}14180$. The computation uses the integer inequalities
$$
32^{913}<14180^{331},\qquad 14180^{120}<32^{331},
\qquad 913/331<\omega<331/120.
$$

**A lower bound on the reference.** With $\lambda=19/4$ for real inputs, $81/10$ for direct complex and $7$ for complex with conversion, we claim
$$
F(n)\ge F_0(n)\ge w(\lambda n^\omega-21n^2/2).
$$
This bounds the cost of the defined recursive family only. For $n\le40{,}000$, [the verifier](arithmetic_cover.py) evaluates the free recurrence for each input model, substitutes $331/120$ in the lower bound and checks by clearing denominators and raising to power 120.

For larger orders, the classical option suffices because $2wn-1\ge\lambda n^{\omega-2}-21/2$. Indeed $n^{3-\omega}>n^{1/5}>8$ and $\lambda<16w$. For a recursive step put $m=\lceil n/d\rceil\ge625$. The right-hand side of the claimed lower bound increases above $n=40{,}000$. By induction it suffices to show
$$
2\lambda (r_d-d^\omega)m^{\omega-2}\ge21(r_d-d^2)-2a_d.
$$
At order 32 the left side is zero and the right side is negative. For all other bases the checker verifies
$$
250\lambda(r_d-d^{331/120})\ge\max(0,21(r_d-d^2)-2a_d)
$$
by integer powering. Use $m^{\omega-2}\ge625^{3/4}=125$ to conclude. In the conversion model the additional option costs at least $3(19/4)n^\omega-(53/2)n^2$ by the real bound. This exceeds $14n^\omega-21n^2$ since $n^{\omega-2}>22$. This completes the induction.

**Finite bands.** For the next uncovered integer $a$, select an endpoint $b\ge a$ with least cost $T_b$. The same circuit covers every order from $a$ to $b$ by zero padding. Comparing its full price with $F(a)$ and, where claimed, $F_0(a)$ proves the band percentage on this whole interval by monotonicity. Continue at $b+1$ or at the next band boundary. There are 127 finite intervals for direct complex, 184 for real and 154 for complex with conversion. The proof includes odd orders.

**Unbounded extension.** Let $M$ be 65,536 for direct complex and 131,072 for the other two models. For each model we verify a contiguous cover of the real interval $[M,32M]$ by **closed** intervals $[a,b]$ whose endpoints satisfy
$$
T_b+14wb^2\le \rho w\lambda a^{913/331}
$$
where $\rho=0.92$ for direct complex and $0.90$ otherwise. The checker clears denominators and raises to power 331. There are 513, 616 and 673 intervals respectively in the same model order as above.

For any $n\ge M$, take the least $j\ge0$ with $x=n/32^j\le32M$. Then $x\in[M,32M]$. Choose the covering interval containing $x$ and pad to $N=32^jb$. Each extra LITA-32 layer above a circuit of side $l$ uses $r=14180$ copies and adds $w(139234+39890)l^2$ operations. Since $139234+39890\le14(r-32^2)$, the cost $T$ of the resulting circuit satisfies
$$
T+14wN^2\le r^j(T_b+14wb^2)
\le \rho w\lambda n^\omega.
$$
Using $N\ge n$ and $14\ge21\rho/2$ now gives $T\le\rho F_0(n)$. This includes the entire price of extra levels and padding, even for a nonintegral $x$.

## Reproduction and limits

From this directory run

```sh
python3 -B sparse_grid.py
python3 -B batch_linear.py
python3 -B arithmetic_cover.py 1024 2048 3072 4096 6144 8192 10000 12288 16384 17000 32768 65536 131072 4194305
```

The arithmetic verifier needs NumPy, uses integer inequalities for all certificates and prints the padded order, outer base, batch choice, point scheme, single-product schedule and two reference paths. In each path the last number is the classical order. The last example goes beyond all three finite windows. The optional `python3 -B practical_bases.py --verify` regenerates the source counts using the pinned data, network access and PyTorch. The published inputs are explicit in the code.

The exact small fixtures test the algebra. The large costs follow from the circuits and inequalities. Real-device performance also depends on memory traffic, available parallelism, vectorization and numerical stability. See the [14-product storage calculation](sparse-grid.md#traversal-and-working-storage) for the scope of the table sizes.
