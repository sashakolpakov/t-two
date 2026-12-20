# Moving a triangle weight in a matrix multiplication tensor

**Reweighting alone saves at least 0.01% of the real arithmetic at every order from 148 for complex inputs and 210 for real inputs** in the recursive family below. Both sides already reuse the same sums and have the same weighted row and column entries available. They tie at 147 complex and 209 real. This is a small but persistent effect.

The [revised circuit](transported.md#what-changes-in-the-linear-maps) reuses the partial signed margins and shares a difference across reversed edges. T remains the reference for that comparison.

The comparison uses three circuits for the same [pinned LITA formulas](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py).

* **P** uses the [previous factored linear maps](practical_bases.py).
* **S** shares intermediate expressions and keeps each triangle weight in its original factor.
* **T** uses the same intermediate expressions and redistributes the weights by rank-one tensor symmetry.

The combined reduction from P to T is at least **0.6%** at every order from 165 complex and 228 real. Most of this reduction comes from the new evaluation of the linear maps. Only the S to T comparison isolates the factorization torsor. If fixed scalings cost zero, S and T tie at every order. Each base keeps its original number of bilinear products. The optimizing recursion may change.

## One full matrix product

Charge one operation for a real addition, subtraction, multiplication or fixed scaling by a nonunit magnitude. Signs and copies are free. Complex multiplication costs six, complex addition or scaling by a real constant costs two. A fused multiply-add counts as two. Padding, map evaluation and output reconstruction are included. These are exact circuit prices under those rules. Throughput, memory traffic and numerical error need separate measurements.

### Complex inputs

| Order | P | S | T | Total, 1 − T/P | Reweighting, 1 − T/S |
|---:|---:|---:|---:|---:|---:|
| 147 | 14,023,926 | 14,023,926 | 14,023,926 | 0.000% | 0.0000% |
| 148 | 14,416,706 | 14,325,900 | 14,286,900 | 0.900% | 0.2722% |
| 256 | 63,883,520 | 59,993,472 | 59,878,784 | 6.269% | 0.1912% |
| 512 | 436,569,088 | 403,327,488 | 402,868,736 | 7.719% | 0.1137% |
| 1,024 | 2,889,751,552 | 2,756,785,152 | 2,754,950,144 | 4.665% | 0.0666% |
| 2,048 | 19,563,332,608 | 19,031,467,008 | 19,024,126,976 | 2.756% | 0.0386% |
| 3,072 | 60,185,113,600 | 58,989,302,784 | 58,972,001,280 | 2.016% | 0.0293% |
| 4,096 | 134,283,615,232 | 132,156,152,832 | 132,126,792,704 | 1.606% | 0.0222% |
| 4,608 | 185,728,188,416 | 182,900,697,120 | 182,447,527,968 | 1.766% | 0.2478% |
| 6,144 | 414,805,765,120 | 395,681,989,120 | 394,876,355,072 | 4.805% | 0.2036% |
| 8,192 | 929,346,454,528 | 865,675,724,288 | 863,932,007,936 | 7.039% | 0.2014% |
| 10,000 | 1,657,851,312,896 | 1,511,002,593,600 | 1,508,203,927,632 | 9.027% | 0.1852% |
| 12,288 | 2,875,038,576,640 | 2,640,605,870,080 | 2,637,383,333,888 | 8.266% | 0.1220% |
| 16,384 | 6,280,393,535,096 | 5,779,056,945,152 | 5,772,082,079,744 | 8.094% | 0.1207% |

### Real inputs

| Order | P | S | T | Total, 1 − T/P | Reweighting, 1 − T/S |
|---:|---:|---:|---:|---:|---:|
| 209 | 12,217,167 | 12,217,167 | 12,217,167 | 0.000% | 0.0000% |
| 210 | 12,480,090 | 12,293,904 | 12,255,684 | 1.798% | 0.3109% |
| 256 | 21,185,280 | 20,921,536 | 20,864,192 | 1.516% | 0.2741% |
| 512 | 149,280,000 | 138,137,344 | 137,907,968 | 7.618% | 0.1660% |
| 1,024 | 1,000,190,976 | 933,707,776 | 932,790,272 | 6.739% | 0.0983% |
| 2,048 | 6,668,872,704 | 6,402,939,904 | 6,399,269,888 | 4.043% | 0.0573% |
| 3,072 | 20,422,261,760 | 19,824,356,352 | 19,815,705,600 | 2.970% | 0.0436% |
| 4,096 | 45,352,252,416 | 44,288,521,216 | 44,273,841,152 | 2.378% | 0.0331% |
| 4,608 | 62,672,191,488 | 61,326,229,504 | 61,307,355,136 | 2.178% | 0.0308% |
| 6,144 | 139,710,817,280 | 137,319,195,648 | 137,284,592,640 | 1.737% | 0.0252% |
| 8,192 | 312,146,340,864 | 304,151,526,144 | 303,279,667,968 | 2.841% | 0.2867% |
| 10,000 | 556,105,855,488 | 526,336,310,995 | 525,240,438,243 | 5.550% | 0.2082% |
| 12,288 | 964,995,660,800 | 908,905,968,640 | 907,294,700,544 | 5.979% | 0.1773% |
| 16,384 | 2,163,746,681,856 | 1,988,724,120,576 | 1,985,236,687,872 | 8.250% | 0.1754% |

### What happens to the earlier batches?

Give both sides T at every eligible recursion. Compare its optimized unbatched price, including the rim option, with an explicit [projected batch](packing-cover.md) for the whole order. For this separate check the batch column minimizes over 12 and 14 rows, digit sizes 4 through 13 and the square, rectangular and eligible paired schedules. It omits peeled batches and older schedules. Negative savings mean the displayed batch costs more. The full algorithm can always keep T instead.

| Order | Complex batch | Saving vs T | Real batch | Saving vs T |
|---:|---:|---:|---:|---:|
| 2,048 | 19,446,833,834 | -2.22% | 7,069,851,476 | -10.48% |
| 3,072 | 58,028,657,778 | 1.60% | 20,685,149,744 | -4.39% |
| 4,096 | 126,801,958,624 | 4.03% | 44,677,533,380 | -0.91% |
| 4,608 | 188,238,141,378 | -3.17% | 64,247,525,490 | -4.80% |
| 6,144 | 374,677,763,040 | 5.12% | 130,968,634,160 | 4.60% |
| 8,192 | 835,232,807,680 | 3.32% | 281,015,462,784 | 7.34% |
| 10,000 | 1,454,624,059,343 | 3.55% | 514,133,873,000 | 2.11% |
| 12,288 | 2,458,868,630,400 | 6.77% | 843,927,062,720 | 6.98% |
| 16,384 | 5,456,451,178,496 | 5.47% | 1,870,729,934,848 | 5.77% |

At order 4,096 the real batch that previously beat P by 0.82% loses its advantage against T. Even the best whole-order batch in this table costs 0.91% more than T. At 6,144 the tested batches beat T for both types. The earlier consecutive-order theorem for batching uses P. Its threshold does not automatically carry over to T. A [new certificate](section-total.md) gives a 0.5% guarantee against T from 25,250 for both types, including weighted batches and optional remainders.

## The factorization torsor

Fix a nonzero rank-one tensor with three ordered factors over a field. Its ordered factorizations form a torsor under
$$
H=\{(\alpha,\beta,\gamma)\in(\mathbb F^\times)^3:\alpha\beta\gamma=1\}.
$$
Indeed each one-factor flattening fixes the line of the corresponding vector. Any second factorization therefore differs by three uniquely determined scalars, and equality of the tensors forces their product to be one. Here all the changes are real, including for complex matrices. The order of the two input factors never changes.

Write the base order as $d=2D$ with $5\le D\le32$, and put $s=D$, $t=D-2$. The ordinary vertices $0,\ldots,D-1$ have weight one. The closing vertex $s$ has weight $\tau=-t$. Use the generator's adjusted coordinates $Y_b(i,j)$, $b=0,1,2,3$, on each of the three input spaces of the trace form. The three spaces have separate wires. The output map uses the transpose of the third factor.

For a permutation $(i,j,k)$ of three vertices, take each of
$(b,a,c,\epsilon)=(0,2,1,1),(3,1,2,-1)$. Multiply the following triples componentwise by $(w_i,w_j,\epsilon w_k)$.

* For $i<j<k$ or $i>j>k$, include $(f,f,f)$ where $f=Y_b(i,j)+Y_b(j,k)+Y_b(k,i)$.
* For every permutation include the mixed triple
$$
\begin{aligned}
(&Y_a(j,k)+Y_c(k,i)-Y_b(i,j),\\
 &Y_a(i,j)+Y_c(j,k)-Y_b(k,i),\\
 &Y_a(k,i)+Y_c(i,j)-Y_b(j,k)).
\end{aligned}
$$

This gives 16 terms per unordered triple. Exactly $8D(D-1)$ terms involve $s$. In each such term, act by
$$
(\tau/w_i,\ 1/w_j,\ 1/w_k)\in H.
$$
The new weights are $(\tau,1,\epsilon)$. Compute the weighted off-diagonal coordinates in the first space once and use them in every affected sum. The other triangles keep their unweighted inputs. Of the $4D(D+1)$ directed coordinates, the $4D$ entries touching $s$ in blocks 0 and 3 already have weighted copies from the margins. This leaves **$4D^2$** extra scalings. At order 32 the triangle charge falls from 1,920 to 1,024. Each saved scaling becomes a whole block scaling in recursion.

### A matching lower bound for these three-term forms

Hold the three directed coordinates of every form fixed as formal variables. In each slot one may scale the completed form separately, or form it from scaled entries shared in that slot. Allow the already weighted margin entries in both circuits. This model excludes other shared partial sums, changes of coordinates and additional relations among actual adjusted entries. The bound concerns extra scaling gates for these triangles alone.

In a single slot and a fixed unordered triangle, each directed edge occurs twice per block. For blocks 0 and 3 one use is pure and one mixed. For blocks 1 and 2 both are mixed. To see this, the two monotone orders trace opposite cycles. In the mixed terms each ordered pair appears once at each of the three positions as the permutation varies, and the two choices of $b$ exchange the roles of blocks 1 and 2. Hence an ordinary directed entry occurs twice among triangles through $s$, and an entry touching $s$ occurs $2(D-1)$ times.

With S each of the affected terms has one scaled slot. Its ordinary entry in that slot occurs in no other scaled form there. In the first slot the scaled mixed terms have $i=s$ and ordinary block $a$, and in the third they have $k=s$ and ordinary block $c$. The scaled pure terms in these slots use blocks 0 and 3. In the middle slot $j=s$ gives only mixed forms with ordinary block $b$. The ordinary pair and the block fix the permutation and the variant in each case. Thus even sharing individual scaled entries cannot lower S below one scaling per affected term.

For arbitrary reweighting at least one factor of each affected term must carry a scalar of magnitude different from one. Choose one such slot per term. Put $z=1/(2(D-1))$. For a completed-form scaling charge the gate $1/2+z\le1$. For a form using preweighted entries distribute charges as follows.

| Entry | Charge per use |
|---|---:|
| Ordinary, block 0 or 3, pure form | $1/2+z$ |
| Ordinary, block 0 or 3, mixed form | $1/2-z$ |
| Ordinary, block 1 or 2 | $1/2$ |
| Touching $s$, block 0 or 3 | $0$ |
| Touching $s$, block 1 or 2 | $z$ |

Every form receives $1/2+z$. In a mixed form the ordinary entry in block 0 or 3 leaves two charged arms, and an ordinary entry in block 1 or 2 leaves one. The incidence counts bound the charge on each paid entry by one, even allowing all its uses to share a single scaling. Thus the extra cost is at least
$$
8D(D-1)(1/2+z)=4D^2.
$$
T attains it. This restricted optimum says nothing about the best unrestricted linear circuit or the minimum rank of matrix multiplication.

## Shared linear maps and their prices

Start from the signed $2\times2$ array of blocks $X_0,X_1,X_2,X_3$ in row order, negating the right column. Append to each row its sum across both blocks divided by $2t$, shared between the two blocks. Do the same for columns. The common corner is the sum of the $2D$ row extensions divided by $2t$, which is the signed grand total divided by $4t^2$. Define
$$
g=\big(X_0(0,0)+X_1(0,1)+X_2(1,0)+X_3(1,1)\big)/3.
$$
For ordinary $i$ take $\rho_i=X_0(i,i)+X_2(i,i)$, $C_i=X_2(i,i)+g$ and $E_i=X_3(i,i)-g$. Complete these with
$$
\rho_s=\sum_{i<s}\rho_i/t,\qquad E_s=-g-X_1(s,s)-\rho_s,\qquad
C_s=\sum_{i<s}(C_i+E_i)/t-E_s.
$$
For each $(i,j)$ set
$$
Y=X+(-\rho_i+C_j,\ \rho_i+E_j,\ -C_j,\ -E_j).
$$
On ordinary diagonals use $Y_0=Y_3=g$, $Y_2=-g$. Also $Y_1(s,s)=-g$. For blocks 0 and 3 form the weighted row and column sums $R_b(i)=\sum_j w_jY_b(i,j)$ and $L_b(i)=\sum_j w_jY_b(j,i)$. They share the scaled corner within each block.

For a directed ordinary pair $i\ne j$, write $(a,b,c,f)$ for $Y(i,j)$, and primes for the reverse pair. Precompute $A=a+c$, $B=a+b$, $C=c+f$ and $E=b+f$ for each direction, with $C,E$ here denoting edge sums. Use
$$
u_i=Y_1(i,i)+g,\quad \pi=b+c'-g,\quad
h_\ell=2(Y_\ell(j,i)+g)-R_\ell(j)-L_\ell(i).
$$
Include the cyclic rotations of each triple
$$
(-C,E,h_3),\quad (C,\pi,E'+A+u_i),\quad
(A,h_0,B),\quad (-A,B'+C+u_j,\pi).
$$
At $(0,1)$ substitution gives $\pi=3g-3g=0$, so omit the second and fourth triples. Per slot each directed pair costs four additions for the pair sums, six for the two $h$ values, two for $\pi$ and four for the other two sums. The exceptional pair saves six additions. The remaining boundary and center terms come directly from the pinned generator.

Let $q=16\binom{D+1}{3}$ and $r=q+12D(D-1)-6+26D+10$. The following counts cover all three forward maps. For the last two rows expand the generator's short forms in $g$, adjusted entries and margins, collecting like terms before charging each coefficient. The streaming check counts every gate for all 28 bases.

| Stage | Additions | S scales | T scales |
|---|---:|---:|---:|
| Signed extension and adjustment parameters | $3(8D^2+4D+3)$ | $3(4D+4)$ | same |
| Adjusted entries | $3(6(D+1)^2-4D-2)$ | 0 | same |
| Weighted margins | $12D(D+1)$ | $12D+6$ | same |
| Triangles | $6q$ | $8D(D-1)$ | $4D^2$ |
| Ordinary directed pairs | $3(16D(D-1)+D-6)$ | $6D(D-1)$ | same |
| Boundary | $198D$ | $156D$ | same |
| Center | 78 | 96 | same |

Transposing the third map adds $r-4D^2$ additions to its price. Indeed, for $a$ binary and $b$ unary gates the reversed wires carry $2a+b+r$ contributions to $a+b+4D^2$ nodes. The first contribution per node is free. Delete unused gates if necessary, which can only lower the charge. All input coordinates are required because the trace pairing with arbitrary products is nondegenerate. The final prices are
$$
a_S=a_T=6q+r+98D^2+201D+81,\qquad
s_T=10D^2+174D+114,\quad s_S=s_T+4D(D-2).
$$

| Order 32 | Bilinear products | Additions | Fixed scales |
|---|---:|---:|---:|
| P | 14,180 | 139,234 | 39,890 |
| S | 14,180 | 107,845 | 6,354 |
| T | 14,180 | 107,845 | 5,458 |

## Why the saving persists through optimized recursion

Let $F_X(n)$ be the cost before splitting a rim, $X\in\{P,S,T\}$. Use the [same recursion choices](packing-cover.md#the-reference) for each $X$. Let $w=1$ for real and $w=2$ for complex input. The minimum includes these branches.

1. Classical stopping costs $w(2wn-1)n^2$.
2. A square base with order $d$, rank $r$ and combined map charge $a$ costs $rF_X(m)+wa m^2$, $m=\lceil n/d\rceil$. All 35 choices are available, including Winograd, the six other bases of orders 3 through 8 and the 28 LITA bases.
3. With $x=\lceil n/3\rceil$, $y=\lceil n/2\rceil$, $h=\lceil n/6\rceil$, the Hopcroft–Kerr option costs $15(F_X(x)+4F_X(h))+w(34xy+36x^2)$.
4. A complex problem may switch to three real products for $3F_{X,\mathbb R}(n)+5n^2$. The separate direct-complex control omits this choice.

Use the classical value at $n=1$. Every branch is nondecreasing by induction, and hence so is the minimum. The base prices imply $F_T\le F_S\le F_P$ pointwise.

### A difference bound with a quadratic allowance

For $X=P,S$ put $\delta_P=11400/10^6$, $\delta_S=190/10^6$, and $K=53$. We claim that for every $n\ge M$,
$$
 F_X(n)-F_T(n)\ \ge\ \delta_X\big(F_X(n)+Kwn^2\big). \tag{1}
$$
The [integer verifier](weighted_cover.py) checks every $n$ from $M$ through $64(M-1)$. Here are the minima of the observed difference divided by the parenthesized price, in parts per million rounded down.

| Model | $M$ | Last checked | P | S |
|---|---:|---:|---:|---:|
| Real | 225 | 14,336 | 12,896 | 214 |
| Complex with conversion | 161 | 10,240 | 11,712 | 191 |
| Direct complex | 97 | 6,144 | 13,021 | 204 |

For larger orders, follow the branch attaining $F_X$ and use T on its children. All square children are at least $M$. Prove the real result first, so the same-size real subproblem in a conversion is already covered.

* Classical stopping cannot win. With $m=\lceil n/2\rceil\ge20$, one Winograd level and classical leaves cost $w(14wm+8)m^2<w(2wn-1)n^2$, by substituting $n\ge2m-1$.
* For a square branch, the base table satisfies $a\le K(r-d^2)$, checked separately for each circuit. Thus $Krm^2\ge K n^2+a m^2$. The child allowances pay both the parent allowance and its map charge. T's own map is no dearer.
* For the rectangular branch, $h\ge x/2$, $n\le3x$ and $y\le2x$. Hence $15(x^2+4h^2)-n^2\ge21x^2$ while $34xy+36x^2\le104x^2$. The allowance suffices since $21K\ge104$.
* For conversion, $3Kn^2\ge2Kn^2+5n^2$.

These are inequalities for a feasible T plan. Minimizing over T's own choices preserves (1).

### An optional rim on both sides

Let $G_X$ take the smaller of $F_X(n)$ and all [single-rim prices](rim-cover.md) with core side $7n/8\le s<n$ and tile side $1\le b\le n$. The three remaining products have dimensions $(n,n-s,n)$, $(n-s,s,n)$, $(s,s,n-s)$. For each triple round the dimensions up in units of $b$ to $i,j,l$ and pay
$$
 il\big(jF_X(b)+(j-1)wb^2\big).
$$
Add $F_X(s)$ and $wn^2$ for the core and merge.

For either reference $X$ and $s\ge16$ we have
$$
 F_X(\lfloor8s/7\rfloor+1)\le (19/10) F_X(s). \tag{2}
$$
The verifier checks $16\le s\le1024$. For larger $s$ use an optimal branch at $s$ also at a larger side $v$ satisfying $7v\le8s+7$. Classical stopping is excluded as above. Simultaneous ceiling division by any branch divisor $d$ preserves this relation, since
$$
 7\lceil v/d\rceil\le(8s+7+7(d-1))/d\le8\lceil s/d\rceil+7.
$$
Each smaller child side is at least 16, so induction applies to each child price. Every quadratic map term grows by a factor at most $(8/7+1/16)^2<19/10$. For conversion use the real bound first. This proves (2).

For an optimal reference split with $s\ge M$, (2) gives $G_X(n)\le F_X(n)\le(19/10)F_X(s)$. Keep the same split and apply (1) to its core. No tile gets more expensive. Thus T saves at least $10\delta_X/19$ of the entire reference price, giving **0.6% against P** and **0.01% against S**. The same holds without a split.

For $n>\lfloor8(M-1)/7\rfloor$ every legal core has $s\ge M$. In the remaining short ranges the verifier compares its pruned minimum to a second implementation enumerating **every** legal core and tile directly. It also checks failure of the respective margin immediately before each threshold.

| Model | Exhaustive interval | From order for 0.6% vs P | From order for 0.01% vs S |
|---|---:|---:|---:|
| Real | 209–256 | 228 | 210 |
| Complex with conversion | 147–182 | 165 | 148 |
| Direct complex | 99–109 | 100 | 100 |

For larger point reports the pruning is exact. Writing $h=n-s$, the tile products alone cost at least $(n^2+ns+s^2)\lceil h/b\rceil F_X(b)/b^2$. For $b\le h$ relax the ceiling to $h/b$ and for $b\ge h$ use one. Prefix minima of $F_X(b)/b^3$ and suffix minima of $F_X(b)/b^2$, rounded down, then exclude unaffordable cores. Individual tiles are skipped only when the first bound exhausts the budget.

## Reproduction

Run from this directory with standard-library Python. For the two source checks supply a local copy of the pinned generator with the optional flag shown below, or omit that flag to download and hash-check it.

~~~sh
python3 -B -S weighted_cover.py 147 148 209 210 256 512 1024 2048 3072 4096 4608 6144 8192 10000 12288 16384
python3 -B -S weighted_lita.py --audit --source /path/to/lita.py
python3 -B -S weighted_lita.py --verify --source /path/to/lita.py 10 16 32
~~~

The first command proves the integer inequalities on the finite ranges and prints the requested examples. The second streams both circuits at every even base from 10 to 64, checks edge incidence capacities and recounts the forward gates. The third compares the lift and short forms symbolically to the pinned source at the three requested sizes. It also tests a dense integer pair at each size with exact rational intermediates, checks every output entry against classical multiplication and compares the values of all 17,102 tensor terms on the three deterministic probes. The general argument uses the original matrix multiplication identities and proves preservation under the stated changes. The examples alone would not establish those identities.
