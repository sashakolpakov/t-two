# Keeping the advantage between convenient block sizes

**Every integer order from 10,000 for complex inputs and 13,500 for real inputs admits at least a 0.5% saving** in arithmetic against the optimized reference below. The complex result lets both sides switch to three real products at any recursive subproblem. With direct complex arithmetic alone the guarantee starts at 7,500. These are sufficient thresholds. There are smaller orders with gains and others with losses.

The [square recursion comparison](arithmetic-cover.md) gives larger guarantees on its own range. Here **both sides can also peel off a narrow rim once**, using any integer core side $s\ge7n/8$ and any square tile side from 1 through $n$. A smaller square calculation can then bridge the interval before the next good padded size. The reference considers every legal split, including those that do not align with our grids. All the bounds refer to arithmetic on one dense product. No wall times are inferred.

The [later comparison with projected sums and a rectangular base](packing-cover.md) strengthens both sides and lowers the sufficient thresholds. The tables here retain the original square-base menu.

## Matched point comparisons

The reference columns minimize the stated recursion and optional split. Each candidate is a feasible circuit with at least one aggregate. Both use the same input type and arithmetic rules. Negative savings mean the candidate costs more. The units are real additions and multiplications, with subtractions charged as additions.

| Order | Complex reference | Complex with batches | Saving | Real reference | Real with batches | Saving |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2,889,751,552 | 4,051,709,556 | -40.21% | 1,000,190,976 | 1,528,847,435 | -52.86% |
| 2,048 | 19,563,332,608 | 23,750,855,842 | -21.40% | 6,668,872,704 | 8,452,796,079 | -26.75% |
| 3,072 | 60,185,113,600 | 67,467,176,280 | -12.10% | 20,422,261,760 | 23,703,879,330 | -16.07% |
| 4,096 | 134,283,615,232 | 139,475,150,808 | -3.87% | 45,352,252,416 | 49,413,832,854 | -8.96% |
| 6,144 | 414,805,765,120 | 404,675,579,040 | 2.44% | 139,710,817,280 | 142,948,770,600 | -2.32% |
| 8,192 | 929,346,454,528 | 851,633,954,048 | 8.36% | 312,146,340,864 | 298,126,466,944 | 4.49% |
| 10,000 | 1,657,851,312,896 | 1,534,601,888,000 | 7.43% | 556,105,855,488 | 533,853,413,320 | 4.00% |
| 12,288 | 2,875,038,576,640 | 2,503,743,956,160 | 12.91% | 964,995,660,800 | 866,808,962,400 | 10.17% |
| 13,500 | 3,758,417,067,996 | 3,484,670,540,576 | 7.28% | 1,293,950,545,650 | 1,193,994,543,832 | 7.72% |
| 16,384 | 6,280,393,535,096 | 5,486,937,500,672 | 12.63% | 2,163,746,681,856 | 1,885,973,095,936 | 12.84% |
| 16,500 | 6,467,064,284,428 | 6,285,877,435,936 | 2.80% | 2,261,199,163,376 | 2,209,847,253,136 | 2.27% |
| 17,000 | 6,924,592,988,160 | 6,540,914,153,400 | 5.54% | 2,401,782,185,236 | 2,260,962,766,368 | 5.86% |

## The common option

Use the [unpeeled recurrences](arithmetic-cover.md#the-common-reference), writing $F$ for the appropriate fully priced cost and $w=1$ or $2$ for real or complex inputs. The unpeeled reference may use any of the 35 bases on any level, or stop at any size for ordinary multiplication. Let $n>s$, $h=n-s$. After computing the core, split the remaining monomials $X_{ik}Y_{kj}$ by the first index outside the core in the order $k,i,j$. The three rectangular formats are
$$
(n,h,n),\quad(h,s,n),\quad(s,s,h).
$$

For a common tile side $b$, put $a=\lceil n/b\rceil$, $l=\lceil s/b\rceil$ and $u=\lceil h/b\rceil$. The three padded rectangles require $P=u(a^2+al+l^2)$ square products and have $Q=a^2+ua+lu$ output tiles in total. Sum the contributions into each output tile using one free first copy. Crop each rectangle. The last two output strips and the core are disjoint and partition the output, so the first rectangle requires one more addition on each of the $n^2$ entries. The additional cost is
$$
D(n,s,b)=P F(b)+w\big[(P-Q)b^2+n^2\big].
$$
The matched reference is
$$
G(n)=\min\big\{F(n),\ \min_{\lceil7n/8\rceil\le s<n,\ 1\le b\le n}(F(s)+D(n,s,b))\big\}.
$$
The core and the tiles do not peel recursively. No separate rectangular algorithm is assumed. The new schedule can replace $F(s)$ by the [cost of a batched circuit](arithmetic-cover.md#charging-the-extra-operation) at the same side. The tile computation and recombination remain identical.

For example the complex reference at 10,000 improves from 1,674,187,678,048 to 1,657,851,312,896 operations by using $s=9984$ and $b=16$. The candidate pads to 10,240. Its saving against the stronger denominator is 7.43%. At 16,500 the complex construction instead uses a 16,384 core and side-256 tiles for the remainder.

## Finite certificate through 19,999

A lower bound makes it possible to check an entire interval at once. Let $L=20{,}000$. With $h>0$ set
$$
z(h)=\min_{1\le b\le L}\frac{F(b)}{b^2}\max(1,h/b),\qquad z(0)=0.
$$
This is nondecreasing. The verifier rounds the per-volume and per-area costs down to multiples of $10^{-6}$ using integer division. For $b\le h$ it uses the running minimum of $F(b)/b^3$ times $h$, and for $b\ge h$ the suffix minimum of $F(b)/b^2$. A final suffix minimum gives a nondecreasing minorant $z_-(h)$. Then
$$
B(n)=\left\lfloor\min_{0\le h\le\lfloor n/8\rfloor}
 \left[F(n-h)+(n^2+n(n-h)+(n-h)^2)z_-(h)\right]\right\rfloor
\le G(n)
$$
for $n\le L$. Indeed $u\ge\max(1,h/b)$ for $h>0$ and $a^2+al+l^2\ge(n^2+ns+s^2)/b^2$. This lower bound even discards all additions of the rim.

To verify monotonicity of $B$, increase $n$ by one. For each old eligible core its area multiplier and thickness only grow. Some small cores may leave the range. The only newly available larger core is the new full side, whose reference cost is at least the old full cost. Thus $B$ cannot decrease.

For every interval $[x,y]$, the [verifier](rim_cover.py) supplies either a single padded circuit or a fixed smaller core and tile side, valid throughout. It upper-bounds recombination by charging $w b^2$ per tile product, which dominates the actual charge since $Qb^2\ge n^2$. This upper bound increases weakly with $n$ for a fixed split. The verifier requires $200T(y)\le199B(x)$, using integers only. It covers 33 intervals for complex with conversion, 13 for real, and 39 for direct complex. No search optimality is required on the candidate side.

## Extension from 20,000

For $n\ge20{,}000$ every eligible core has $s\ge17{,}500$. Write $\omega=\log_{32}14180$ and use the same $\lambda$ as in the [lower bound proof](arithmetic-cover.md#proof-for-every-order). The reference satisfies
$$
F(s)\ge w(\lambda s^\omega-10.5s^2)\ge0.99 w\lambda s^\omega,
\qquad
F(n)\le1.25w\lambda n^\omega.
$$
For the first inequality's 0.99 factor use $\lambda\ge19/4$ and $s^{\omega-2}>s^{3/4}>1000$. For the upper bound the program covers $[15000,32\cdot15000]$ with 349 closed intervals. From the left endpoint $a$ take $b=\lfloor1.01a\rfloor$ and check
$$
F(b)+14wb^2\le1.25 w\lambda a^{913/331}.
$$
The same paid LITA-32 extension proves the upper bound for every larger order. The recursive reference can always use that sequence of bases and its own minimal padding can only reduce the work.

If the optimum does not split, the previous theorem applies directly. Otherwise
$$
\frac{F(s)}{G(n)}\ge\frac{F(s)}{F(n)}
\ge \frac{0.99}{1.25}(7/8)^3>\tfrac12.
$$
The batched calculation saves at least 1% on that core in all three models. Replacing the core while keeping precisely the same remainder therefore saves at least 0.5% of the entire reference. The same reasoning transfers half of each stronger core saving once $7n/8$ is past its threshold. For example from order 69,000 onward the real and conversion-enabled complex guarantees against $G$ are at least 4%.

## Reproduction

Run `python3 -B rim_cover.py --print-intervals 1024 2048 3072 4096 6144 8192 10000 12288 13500 16384 16500 17000`. The verifier rebuilds all three square proofs, checks the finite and infinite covers, and prices the example orders. For the individual reference minima it skips a core or tile only when a lower bound already reaches the incumbent. The checks use integer arithmetic throughout.

For an end-to-end algebra check, run `python3 -B batch_composition.py` with NumPy and network access to the [pinned Lille tensors](catalogue.py). The order-101 example uses a 96-square core with the order-four tensor in its sparse basis. Its 48 products of order 24 split into three batches of 14 with $(t,k)=(2,3)$ and six individual products. The five remaining rows and columns use tiles of side four. With denominators cleared, all 10,201 Gaussian integer entries from the three-real-product calculation agree with an independent four-real-product calculation. The example tests how the maps, padding and remainder fit together. The large-order counts come from the recurrences.
