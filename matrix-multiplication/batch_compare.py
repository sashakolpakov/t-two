"""Compare two exact batch menus on the same outer tensors and padding."""
from collections import Counter
from functools import cache

import shortened
import sparse_grid
from centered import PROFILE, certificate
from counts import upper_bound
from order_cover import BASES, blocks, ceil_div


# Solomonik and Bläser, arXiv:2610.26563v2, Table 3 (exact rows only).
PUBLISHED = {6:(2,(1,4)), 14:(3,(1,)), 28:(3,(1,9,35,4)),
             38:(4,(1,)), 105:(4,(1,12,66,124,3))}


def root(q, degree):
    t = 1
    while t**degree < q:
        t += 1
    return t


def menu(q, extended, mixed=False, pruned=False):
    prices = {1:min(blocks(q), upper_bound(q,True)[0]) if mixed else blocks(q)}
    offers = list(PUBLISHED.items())
    if extended:
        offers += [(p,(3,c)) for p,c in PROFILE.items()]
    for p,(degree,coefficients) in offers:
        m = root(q, degree)+1
        charge = sum(c*m**(3*degree-i) for i,c in enumerate(coefficients))
        if charge < prices.get(p, p*prices[1]):
            prices[p] = charge
    if extended and pruned:
        t = root(q, 3)
        for p, bound in ((13, sparse_grid.rank_bound), (14, sparse_grid.rank_bound),
                         (23, shortened.rank_bound), (24, shortened.rank_bound)):
            charge = bound(p, t)
            if charge < prices.get(p, p*prices[1]):
                prices[p] = charge
    return prices


def solve(r, q, extended, mixed=False, pruned=False):
    """Cover at least r slots, paying full price for any partly filled group."""
    prices = menu(q,extended,mixed,pruned)
    cost, parent = [0], [0]
    for k in range(1,r+1):
        price,p = min((c+cost[max(0,k-p)],p) for p,c in prices.items())
        cost.append(price)
        parent.append(p)
    groups = Counter()
    k = r
    while k > 0:
        groups[parent[k]] += 1
        k -= parent[k]
    return cost[-1], dict(groups)


def square(n, extended, allow_fringe=False, pruned=False):
    best = menu(n,False,allow_fringe)[1],1,n,{1:1},()
    for d,r in sorted(BASES.items()):
        q = ceil_div(n,d)
        candidates = [(q,())]
        if allow_fringe:
            small = root(q,3)-1
            if small and 10*d*small**3 >= 9*n:
                candidates.append((small**3, mixed_fringe(n,d*small**3)))
        for width, rim in candidates:
            prices = menu(width,extended,allow_fringe,pruned)
            extra = sum(x[0] for x in rim)
            if all(c*r >= (best[0]-extra)*p for p,c in prices.items()):
                continue
            charge, mix = solve(r,width,extended,allow_fringe,pruned)
            if charge+extra < best[0]:
                best = charge+extra,d,width,mix,rim
    return best


def winograd(a,b,c):
    return b//2*(a*c+a+c)+(b%2)*a*c


@cache
def mixed_fringe(n,core):
    """Cover a rectangular product by a bilinear d-base then paired inner scalars."""
    def rectangle(x,y,z):
        return min((r * winograd(ceil_div(x,d),ceil_div(y,d),ceil_div(z,d)),d)
                   for d,r in [(1,1),*BASES.items()])
    h = n-core
    return rectangle(n,h,n),rectangle(h,core,n),rectangle(h,core,core)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", nargs="*", type=int)
    parser.add_argument("--pruned", action="store_true", help="include shortened and sparse grids")
    args = parser.parse_args()
    orders = args.orders
    if args.pruned:
        for p in (13, 14):
            sparse_grid.certificate(p)
        for p in (23, 24):
            shortened.plan(p)
    if any(n < 1 for n in orders):
        parser.error("matrix orders must be positive")
    for p in PROFILE:
        certificate(p)
    for n in orders or (1024,2048,3072,4096,6144,8192,10000,12288,16384,24576,32768,65536):
        print(f"n={n}, previous mixed menu {upper_bound(n,True)[0]}")
        for rim in (False,True):
            old, new = [square(n,more,rim,args.pruned) for more in (False,True)]
            print("fringe option" if rim else "padded only",old,new,
                  f"{1-new[0]/old[0]:.3%}")


if __name__ == "__main__":
    main()
