# A cheaper Hopcroft–Kerr split by changing the three index bases

The 15 rectangular products can use **$20xy+22x^2$** outer linear operations instead of $22xy+21x^2$. Here $x=\lceil n/3\rceil$, $y=\lceil n/2\rceil$. The saving is
$$
 x(2y-x)\ge x^2>0.
$$
The two encoders each save one operation on $x\times y$ entries and the decoder spends one extra operation on $x\times x$ entries. All product slots, child dimensions and inner merges stay the same. One operation is a real addition or subtraction. Signs and copies are free.

## Paired transformations

Use the [Hopcroft–Kerr formula](https://fmm.univ-lille.fr/2x3x3.html) in the [stored rotation](hk_maps.py). Write $U_s,V_s,W_s$ for the coefficient arrays of its three forms, of shapes $3\times2$, $2\times3$, $3\times3$ in trace order. Choose an ordered basis on each contracted index. The choices form a torsor for $\mathrm{GL}_3\times\mathrm{GL}_2\times\mathrm{GL}_3$. Use
$$
 P=\begin{pmatrix}0&0&1\\0&1&-1\\1&0&0\end{pmatrix},\quad
 Q=\begin{pmatrix}0&1\\1&0\end{pmatrix},\quad
 R=\begin{pmatrix}0&1&1\\0&0&-1\\1&0&0\end{pmatrix}.
$$
Replace the forms simultaneously by
$$
 P^T U_s Q,\qquad Q^{-1} V_s R,\qquad R^{-1} W_s P^{-T}.
$$
The adjacent basis and dual basis cancel on each contracted index. For instance the middle index contributes $\sum_h Q_{ha}(Q^{-1})_{bh}=\delta_{ab}$. The same calculation on the other two indices proves that the sum of all 15 terms is unchanged. The changes are absorbed directly into the new forms.

## Signed addition circuits

In each slot use variables $a,b,c,\ldots$ in row-major order, starting afresh in each slot. Compute the auxiliary forms in order and emit the 15 entries indicated in the original term order.

**Left.** Put $u=e+f$, $v=c-u$, $w=c-e$, $x=d+v$, $y=b+x$, $z=y-w$, $m=a+e$, $l=a+u$. Emit
$$
 (u,x,b,a,d,b+l,f,-v,c,w,a+y,l,y,z,m).
$$
**Right.** Put $u=c-f$, $v=b+u$, $w=v-e$, $x=w-d$, $y=b+c$, $z=y-x$, $m=a-c$, $l=a-u$. Emit
$$
 (y,-f,d,a,e,z,-w,v,b,u,m,-x,-l,d-l,a+x).
$$
Both use eight auxiliary gates and two final gates. Each now has five raw directions. The earlier [eleven-addition lower bound](aligned-maps.md) concerns the original lists with four raw directions.

**Test.** Put $u=d-g$, $v=b+c$, $w=f-i$, $x=w-h$, $y=a-(b+d)$. Emit
$$
 (h+i-d,-h-u,y,y-(c-g),e,d,f-v,x,e+x,b+w,u,v-d,u-b,b,v).
$$
The six auxiliary and ten final gates give 16 additions. All nine inputs occur. Transposition reverses $2\cdot16+15$ edges into $16+9$ destinations, costing $16+15-9=22$ additions.

## Prices and scope

Use $w=1$ for real data or $2$ for either complex internal mode. Each coordinate uses the displayed maps. Let $p$ price linear work and $q$ price variable products. At [shared-path depth](price-curves.md) $k$ each linear operation has coefficient $3^kp$. The full rectangular branch, including the 15 unchanged merges and $h=\lceil n/6\rceil$, has charge
$$
 15\big(T_k(x)+4T_k(h)\big)+3^kpw(20xy+37x^2).
$$
Thus every use of this branch saves $3^kpw x(2y-x)$ when the children are retained. This holds independently of the value of $q$ and gives equality at $p=0$. A strict global conclusion requires that a minimizing control recipe actually uses this branch or has another strict improvement.

For two real examples take $p=1$. Compare the control with its full [tiled border](weighted_cover.py) against this single changed branch using the same inner square plans.

| Order | Product price | Control before border | Control with border | Changed branch |
|---:|---:|---:|---:|---:|
| 30 | 1 | 48,900 | 48,837 | 48,700 |
| 18 | 4 | 25,299 | 25,299 | 25,227 |

Run `python3 -B -S hk_gauge.py`. The [verifier](hk_gauge.py) checks duality, all 45 transformed forms against the source, the 324 tensor coefficients, every column of the transpose, the gate counts and both examples.
