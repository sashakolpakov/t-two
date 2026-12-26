# How much can another level save on the same sparse graph?

One signed level removes one eighth of the scalar products. Two remove $15/64$ and three remove $169/512$. These fractions hold even if the support density tends to zero, provided the nonzero blocks stay full. The cost of the maps and the size of the transformed arrays depend on how many paths share each block.

## Counts on the cycle

Take the [permuted cycle](theory.md#a-connected-example-with-sparse-output) with 16 groups. Each input has 32 participating blocks. There are 64 paths and 48 reachable output blocks. At each block side $L$ the comparison uses exactly those same paths and input entries. The first two sides come from the [one-level study](summary.csv). The third admits the D2 and two-strip HS2 formulas. All entries below are arithmetic or array counts.

| $L$ | Circuit | Scalar operations | Saved vs direct | Extra leaf arrays, GiB | Map boundary, GiB |
|---:|:---|---:|---:|---:|---:|
| 2,048 | Direct | 1,099,310,301,184 | — | 0 | 0 |
| | Signed 1 | 962,458,550,272 | 12.45% | 3.06 | 4.81 |
| | Signed 2 | 843,227,070,464 | 23.29% | 5.36 | 7.11 |
| | Signed 3 | 739,798,679,552 | 32.70% | 9.38 | 11.13 |
| 4,096 | Direct | 8,795,287,715,840 | — | 0 | 0 |
| | Signed 1 | 7,698,124,898,304 | 12.47% | 12.25 | 19.25 |
| | Signed 2 | 6,740,162,641,920 | 23.37% | 21.44 | 28.44 |
| | Signed 3 | 5,905,542,283,264 | 32.86% | 37.52 | 44.52 |
| 2,560 | Direct | 2,147,169,075,200 | — | 0 | 0 |
| | Signed 1 | 1,879,651,123,200 | 12.46% | 4.79 | 7.52 |
| | Signed 2 | 1,646,375,731,200 | 23.32% | 8.37 | 11.11 |
| | Signed 3 | 1,443,664,691,200 | 32.76% | 14.65 | 17.39 |
| | D2 | 1,088,935,165,952 | 49.29% | 27.28 | 30.01 |

At $L=2560$, D2 saves **24.57% against HS2**, whose arithmetic count equals Signed 3. The comparison includes 21,015,560,192 map operations for D2 and 6,704,332,800 for HS2. Neither 2,048 nor 4,096 is divisible by 20. The [counts for all measured widths](../orders/README.md) take leading squares of side 2,040 and 4,080, respectively, and evaluate the remaining strips directly. This saves 48.50% and 49.02% of arithmetic against direct sparse paths, with no padding. Sparse D2 timings remain open.

## Proof for arbitrary block supports

Let $a,b$ count participating blocks in the two inputs, $T>0$ the paths and $D$ the reachable output blocks. Write $X=a+b+D$. Each path multiplies two full blocks of side $L$. For an outer formula of side $s$ dividing $L$, put $u=L/s$. Let $R$ be its product count and $\alpha,\beta,\gamma$ the left, right and output map charges per leaf position. Count additions, subtractions, multiplications and nonunit scales once each.

Prepare each participating input once. Accumulate products with the same gate and destination over the inner indices. By linearity we can apply the output map once per destination. There are $RTu^3$ classical leaf multiplications, $RTu^2(u-1)$ additions inside dots and $R(T-D)u^2$ between paths. Thus

$$
C=2RTu^3+[\alpha a+\beta b+(\gamma-R)D]u^2,
\qquad C_0=(2TL-D)L^2.
$$

For $j$ signed levels, $s=2^j$, $R=7^j$. At level $i+1$ there are $7^i$ parents, each with $4^{j-1-i}$ leaf positions per quadrant. The [signed formulas](theory.md#arithmetic-for-independent-cubes) cost five additions on each input and eight on recovery. Consequently

$$
(\alpha,\beta,\gamma)=(5,5,8)\sum_{i=0}^{j-1}7^i4^{j-1-i}
=(5,5,8)\frac{7^j-4^j}{3}.
$$

Substituting and subtracting consecutive counts gives

$$
\frac{C_j}{L^2}=2TL(7/8)^j-D+\frac{5X}{3}[(7/4)^j-1],
\qquad
C_j-C_{j+1}=\frac{L^2}{4}(7/4)^j(TL/2^j-5X).
$$

A further compatible split pays exactly when the current leaf side exceeds $5X/T$. For a single path this threshold is 15. For the cycle it is $35/4$, since $a=b=2q$, $T=4q$ and $D=3q$. The arithmetic threshold reflects reuse of both input and output maps.

For D2 use $s=20$, $R=3990$ and [map charges](theory.md#transferring-the-dense-d2-versus-hs2-comparison) $(11309,10856,11946)$. HS2 splits the three-level leaves into two equal row strips with shared right operands. It preserves the three-level arithmetic count and requires $L/8$ even. The exact differences are

$$
\begin{aligned}
C_0-C_{\rm D2}&=\frac{L^2}{400}(401TL-11309a-10856b-8356D),\\
C_{\rm HS2}-C_{\rm D2}&=\frac{L^2}{6400}(2191TL-134444a-127196b-87196D).
\end{aligned}
$$

Since $a,b,D\le T$, D2 saves arithmetic against direct for every multiple of 20 from 80 onward, and against HS2 for every multiple of 80 from 160 onward. One isolated path attains the worst case in both bounds. At fixed support the respective savings tend to $401/800$ and $2191/8575$ as compatible $L$ grows.

## Coefficients and traffic

Let $\Phi$ sum the products of squared norms of the three coefficient vectors of each **scalar** bilinear term. Direct multiplication has $\Phi_0=TL^3$. Each signed step has score $8+6\cdot4=32$. Scores multiply under tensor products because squared norms multiply. Expanding classical leaves and summing over paths therefore gives $\Phi_j=T u^3 32^j$. Reusing linear maps leaves the expanded terms unchanged. The ratios $\Phi_j/\Phi_0$ at depths one through three are **4, 16 and 64** at every side in the table. For D2 the [identity-coordinate score](../mean-search.json) gives $\Phi_{\rm D2}/\Phi_0=29278484.009\ldots/20^3\approx3659.81$. This coefficient price describes sensitivity to independent term errors, with no deterministic rounding guarantee.

Suppose the three transformed arrays are all materialized in FP32. They occupy $4XRu^2$ bytes in addition to the original arrays, excluding scratch space. The table counts one read or write per scalar at each outer boundary of the two input maps and the recovery map, totaling $4X(L^2+Ru^2)$ bytes. Direct multiplication has no such maps. This convention omits the leaf products' own traffic, internal passes and cache effects. It gives a logical volume for this schedule. Streaming strips can reduce simultaneous storage.

For example, at $L=4096$ the third level saves an additional 834,620,358,656 operations over the second. Materializing **every** signed level separately moves $4XL^2\sum_{i=0}^{j-1}[(7/4)^i+(7/4)^{i+1}]$ bytes through the maps under the same read and write convention. That rises from 52.94 GiB to 111.89 GiB. Whether such a trade pays in elapsed time requires a separate experiment.

## When both methods share the maps

[Theorem 26](../../../manuscript/harmonic.pdf#page=69) gives an arithmetic guarantee for **every pair of supports** of nonzero full square blocks of side $L=2^k$, $k\ge 11$. The weighted circuit saves **at least 23.24%** against every common depth of the shared signed formula above, including direct paths. Each scheme can reuse any transformed block wherever it participates. Both use classical leaves. Neither a memory limit nor a device throughput model enters this comparison.

### Why the dense bound needs a different argument

The dense 24.73% result compares a portfolio of weighted grids with a specified class of Strassen trees. Applying a dense tree independently on every sparse path charges many linear maps repeatedly. A sparse competitor can share those maps, so that independent-path guarantee leaves this question open.

Even on dense inputs, the D2 timing measures a separate comparison. At order 10,240 the [CUDA schedules](../repro/counts.csv) charge 1,078,953,508,864 operations to D2 and 1,440,826,982,400 to three-level HS2. Ten signed levels with leaves of side ten cost 705,558,976,900. The weighted grid costs 505,508,808,975. D2 therefore saves 25.12% against HS2 and costs 52.92% more than ten levels. The [selection audit](../bridge/README.md) checks the prescribed grid and control separately.

### Proof of the shared bound

Write $x=X/T$, so $0<x\le3$ since each path touches two input blocks and one output. Define $P_L=C_L+(D+5X/3)L^2$. Putting one shared signed split above seven copies of the same circuit costs $7C_{L/2}+(5X+3D)(L/2)^2$, hence $P_L=7P_{L/2}$. Above side 2,048 every minimizing common signed depth splits, since $5x\le15$. Put the same signed prefix on our weighted circuit. It suffices to compare shifted bills at $S=2048$. The shift is positive and identical, so subtracting it preserves a strict upper ratio below one.

At side $S=Qu$ use the uncut weighted grid of order $Q=2t^2$, with $u$ the side of its classical leaves. Let $V$ be the unscaled left or right map charge and $e_A,e_B,e_Z$ the additional weights and lost reuse counted by [the digit program](../heavy.py). The price triple in leaf positions is

$$
(\alpha,\beta,\gamma)=(V+e_A,V+e_B,V+e_Z+R-Q^2).
$$

The last two terms in $\gamma$ come from transposing the test map. Signs depend on the grid point alone and can be applied after the path sum. Set $M=V+\max(e_A,e_B,e_Z)$. The general formula bounds the shifted weighted bill divided by $TS^2$ by $W(x)$ below. The signed bill at depth $j$ is $B_j(x)$ in the same units.

$$
W(x)=\frac{2uR+Mx}{Q^2}+\frac53x,\qquad
B_j(x)=2S(7/8)^j+\frac53x(7/4)^j.
$$

| $x$ | $t$ | $u$ | $R$ | $M$ | Upper ratio, left endpoint | Upper ratio, right endpoint |
|---|---:|---:|---:|---:|---:|---:|
| $[0,1]$ | 32 | 1 | 1,517,767,301 | 1,684,024,327 | 0.767586 | 0.757296 |
| $[1,3]$ | 16 | 4 | 31,969,861 | 38,193,927 | 0.754682 | 0.767489 |

At each endpoint the table rounds $W/\min_j B_j$ upward. For $x=0,1,3$ the minimizing depths are 11, 9 and 8. For each fixed $j=0,\ldots,11$, $W(x)-0.7676B_j(x)$ is affine on each interval. It is negative at both endpoints and hence everywhere on the interval. Either grid works at equality $X=T$. The [checker](shared_bound.py) verifies all 48 inequalities by rational arithmetic, derives the map prices from the original code and independently checks the unshifted recurrences.

### How much is due solely to sharing?

Hold the inner formula fixed. The independent schedule runs it once per path and merges the $T$ blocks into $D$ outputs. Subtract the shared cost with $L=su$. The saving is

$$
u^2[(T-a)\alpha+(T-b)\beta+(T-D)(\gamma-R+s^2)].
$$

This separates the arithmetic saved by reusing the maps from that saved by changing the multiplication circuit. On the 16-group cycle at side 2,048 the three comparisons give the following counts.

| Circuit | Repeating maps per path | Sharing each map | Fewer operations from sharing |
|---|---:|---:|---:|
| One signed level | 962,877,980,672 | 962,458,550,272 | 0.044% |
| Two signed levels | 844,380,504,064 | 843,227,070,464 | 0.137% |
| Weighted, $t=16,u=4$ | 378,635,645,952 | 329,936,104,704 | 12.862% |

The weighted price is 69.99% below direct paths and 25.97% below the best shared signed depth (eight). D2 with direct strips is 27.03% above that same eight-level bill. The weighted program would take 213.42 GiB for simultaneous FP32 storage of the three transformed arrays.

The [original streamed CUDA implementation](../bridge/grid/README.md) uses 28.71 GiB of workspace and repeats no point products. This original schedule lost all eight rounds against depth eight and all eight against direct paths. [Fusing the input joins](../bridge/grid/sweep.md) saved 3.34% against the original shared depth-eight tree and took 90.33% longer against the fused tree. The two controls have identical arithmetic costs. The [array references](../bridge/grid/access.csv) of the fused programs amount to 648.02 GiB for the grid and 325.64 GiB for the tree. The [hardware counters](../bridge/grid/traffic/README.md) give a smaller ratio of 1.891 for actual DRAM traffic. Almost the entire excess comes from reads.

[Projecting the products on chip](../bridge/grid/traffic/README.md#shared-projection-on-the-cycle) and skipping intermediate signed copies lowered the logical count to 361.62 GiB. This version beat fused depth eight by 8.76% and the previous grid by 52.07%.

In the [§20.20 benchmark](../bridge/grid/leaf10/confirmation.md), the tiled grid saved **32.88% against fused depth eight**, 355.58 ms versus 529.72 ms. Direct paths won their own comparison in all 12 rounds, 49.58 ms against 357.08 ms. Although the grid used 69.99% fewer operations, it took 7.19 times as long in the median paired ratio. Both comparisons used seeds 64001–64003 after tuning.

The [earlier two-seed comparison](../bridge/grid/traffic/tiled-pairs.csv) measured a 26.00% saving against the preceding shared projection with identical outputs. The stage and counter measurements below describe those earlier inputs.

The [counter measurements](../bridge/grid/traffic/tiled-transfer.csv) distinguish program references from DRAM traffic. At unchanged arithmetic, the tiled grid reduced the former by 1.73% and the latter by 37.41% against shared projection. The two grids moved 186.47 and 297.94 GiB through DRAM in this measurement. Fused depth eight moved 334.62 GiB. The [stage times](../bridge/grid/traffic/tiled-stages.csv) come from separate calls.

For a cycle with $q\ge3$ groups and block width $L$, $(a,b,T,D)=q(2,2,4,3)$. At fixed $L$ the direct, shared signed and weighted bills are each proportional to $q$. The [one-level controls](../bridge/README.md) isolate sharing on a fixed signed circuit. The weighted comparison measures the complete shared circuit.

The theorem selects $t=16,m=3$ at $x=7/4$ and adds a signed prefix above side 2,048. For example, at side 4,096 it costs 2,312,505,522,944 operations on the cycle. The separate uncut search selects $t=32,m=5$ there at 2,307,150,239,552 operations. These choices cannot stand in for one another in a timing test.

The [width table](weighted-cycle.csv) prices uncut even-$t$ grids without a signed prefix at every measured width, plus a theoretical extension at side 8,192. It includes losses of 2.10% and 5.88% versus the best compatible signed depth at sides 1,792 and 2,816. Neither side satisfies the theorem. [Change the control interactively](../orders/all-orders.html).

## Reproduce the table

Run the standalone [counter](depths.py) from this directory. The first command prints the table data as CSV. The others change the cycle size or supply the counts $a,b,T,D$ of a different graph. The caller supplies feasible counts. The script skips incompatible formulas and checks the differences above with integer arithmetic.

~~~sh
python3 -B -S shared_bound.py
python3 -B -S weighted_cycle.py | cmp - weighted-cycle.csv
python3 -B -S depths.py
python3 -B -S depths.py --q 24 --sides 4096
python3 -B -S depths.py --support 1 1 1 1 --sides 80 160 2560
~~~
