# Which circuit wins at a fixed minimum leaf width?

At dense order 10,240, D2 saves **25.12%** of arithmetic against three levels of signed Strassen. Allow every compatible signed depth with leaves at least 256 wide and that advantage falls to **2.75%**. Lower the minimum to 128 and six levels become eligible. D2 then costs **10.30% more**. The same change of control matters on a sparse graph.

## Least arithmetic in each comparison

A leaf is a classical square product. S followed by a number gives the signed recursion depth. W gives the digit length $t$ of a weighted grid of order $2t^2$. D2 uses the fixed order-20 formula. The headings give minimum leaf sides. The first column of results allows leaves down to individual scalars.

| Input | Matrix order | Stored block side $L$ | 1 | 64 | 128 | 256 |
|:---|---:|---:|---:|---:|---:|---:|
| Dense | 5,120 | 5,120 | W16 | S6 | D2 | D2 |
| Dense | 10,240 | 10,240 | W32 | W8 | S6 | D2 |
| Dense | 20,480 | 20,480 | W32 | S8 | W8 | S6 |
| Cycle | 8,192 | 512 | W16 | S3 | S2 | S1 |
| Cycle | 16,384 | 1,024 | W16 | S4 | S3 | S2 |
| Cycle | 32,768 | 2,048 | W16 | D2 | S4 | S3 |
| Cycle | 40,960 | 2,560 | W16 | D2 | D2 | S3 |
| Cycle | 65,536 | 4,096 | W32 | S6 | D2 | S4 |

The [full table](policy.csv) gives integer operation counts, leaf sides and FP32 array sizes. Every candidate uses the same support. The signed control includes direct multiplication at depth zero and every uniform depth $j$ with $2^j$ dividing $L$ and $L/2^j$ at least the minimum. W uses the [uncut weighted maps](../../sparse/weighted_cycle.py) with $m>1$ and $2t^2$ dividing $L$. The cases here have no odd square divisor greater than one, so only even $t\ge4$ qualify. The wider construction in [§16.2](../../../../manuscript/harmonic.tex) also uses padding, edge boxes and other outer splits. Its uniform guarantee concerns a different library.

D2 takes a square core of side $F=20\lfloor L/20\rfloor$ and pays for the remaining strips at direct prices. The minimum applies to its regular square leaves $F/20$. Direct fringe terms may use narrower dimensions. If every dimension of every call must meet the minimum, exclude D2 on rows with a nonzero strip at minima 64 or higher. Blank costs mark unavailable methods. Positive percentages mean fewer operations than the indicated control, with rounding to four decimal places. No execution time is inferred.

## Counting and a depth threshold

Write $(a,b,T,D)$ for participating left blocks, right blocks, paths and reachable output blocks. Dense uses $(1,1,1,1)$. The [permuted 16-group cycle](../../sparse/theory.md#a-connected-example-with-sparse-output) uses $(32,32,64,48)$. Put $X=a+b+D$. Count each scalar addition, subtraction, multiplication and nonunit scale once. Signs and copies are free.

For an outer formula of order $s$ with $R$ products, map charges $(\alpha,\beta,\gamma)$ and leaf side $u=L/s$, the shared cost is

$$
C=2RTu^3+[\alpha a+\beta b+(\gamma-R)D]u^2.
$$

The formula charges $RT$ classical products, $R(T-D)$ tile additions to sum products at common destinations and one transform per participating block. Direct costs $C_0(L)=(2TL-D)L^2$. For D2 use $(s,R,\alpha,\beta,\gamma)=(20,3990,11309,10856,11946)$ on $F$ and add $C_0(L)-C_0(F)$. For signed depth $j$ the parameters are $s=2^j$, $R=7^j$ and $(5,5,8)(7^j-4^j)/3$ for the maps. A further compatible split helps exactly when $L/2^j>5X/T$ by the [depth identity](../../sparse/depths.md).

**For every nonempty support, when $64$ divides $L$ and $L\ge1856$, an eligible D2 costs less than the best eligible signed depth exactly when depth six is excluded.** This compares these two families only, before any cap on arrays.

To see this, write $C_*$ for the polynomial D2 price on the entire side $L$, even when $20$ does not divide $L$. Its formal saving over direct is

$$
G(L)=L^2[401TL-11309a-10856b-8356D]/400 .
$$

The actual D2 bill exceeds $C_*$ by $G(L)-G(F)$, between zero and $1203T(L-F)L^2/400$ in this range. Indeed $G$ is increasing here and the negative quadratic term only reduces that difference. For $32\mid L$, the remainder is at most 16. Since $a,b,D\le T$, substitution in the shared cost gives

$$
\begin{aligned}
(C_5-C_{\rm D2})/(TL^2)
&\ge 11599L/409600-103310/25600-1203\cdot16/400 >0
&& (32\mid L,\ L\ge1856),\\
(C_6-C_{\rm D2})/(TL^2)
&\le -327383L/3276800+6380749/102400 <0
&& (64\mid L,\ L\ge640).
\end{aligned}
$$

The first five splits reduce cost because $5X/T\le15$. With depth six excluded every eligible signed choice costs at least $C_5$, even if depth five itself is inadmissible. With depth six allowed the best choice costs at most $C_6$.

## Why small blocks change the weighted comparison

Two matched widths give exact differences on any support. Here $u$ is the common leaf side in each pair.

$$
\begin{aligned}
C_{\rm W4}-C_5&=u^2(19644Tu+10090a+12278b+11938D),\\
C_7-C_{\rm W8}&=u^2(6436Tu+292422a+265258b+268398D).
\end{aligned}
$$

Both expressions are positive. At minimum 64 or higher, only W4 can qualify on these cycle widths, and S5 always costs less whenever W4 qualifies. W8 needs $L\ge8192$ at minimum 64. At dense order 10,240 it shares leaf side 80 with S7 and saves 0.99% against that control. At minimum 1, W32 saves 28.35% against S10 using leaves of side five.

## Storage sensitivity

The main table has no memory cap. Common inputs and outputs cost $4XL^2$ bytes. Fully materializing both transformed inputs and the accumulated leaf results adds $4XRu^2$ bytes, zero for direct. Direct fringe updates use the original output. The model excludes indices, transient map scratch, library buffers and validation. It accounts for logical arrays, with no conversion to measured peak memory or data traffic.

The CSV columns starting with **cap48** apply a separate illustrative limit of 48 GiB to the sum of these arrays and reselect from **all** eligible plans. At dense order 10,240 with minimum 64, W8 and S7 would need 59.85 and 60.08 GiB. S6 wins under the cap at 34.83 GiB. At cycle width 4,096 with minimum 128, the unrestricted D2 layout would need 76.28 GiB. The cap selects S3 at 44.52 GiB. Streaming or overwriting arrays changes this comparison. The original [GPU schedules](../../repeat-hs2/README.md) batch products and reuse buffers.

## Reproduction

Run the [checker](check.py) here with Python 3.10 or later. It uses the standard library and local pricing routines, verifies both cycle layouts, recomputes the weighted charges and exact comparison coefficients, then checks the CSV byte for byte. Add the write option only to regenerate the CSV.

~~~sh
python3 -B -S check.py
python3 -B -S check.py --write
~~~
