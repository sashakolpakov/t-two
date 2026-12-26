"""Stream five pairs of output rows for block masks at the Hexagon orders."""
from itertools import product

from structured_cubes import pack_gates
from structured_metal import check_gates

Q = 10
MASKS = ("general","upper","tridiagonal")
SEEDS = (20261222,20261223)


def allowed(h,j,mask):
    if mask not in MASKS:
        raise ValueError(mask)
    return mask=="general" or (h<=j if mask=="upper" else abs(h-j)<=1)


def groups(mask,packed):
    """A group owns two complete output rows. No output accumulation across groups."""
    for s in range(0,Q,2):
        rows = (s,s+1)
        paths = {(i,h,j) for i,h,j in product(rows,range(Q),range(Q))
                 if abs(i-h)<=1 and allowed(h,j,mask)}
        cols = [j for j in range(Q) if all(allowed(h,j,mask) for h in rows)]
        tiles = [(rows,rows,pair) for pair in zip(cols[::2],cols[1::2])] if packed else []
        gates = list(pack_gates(paths,tiles))
        check_gates(gates,None,paths)
        assert len(gates)<=60
        yield gates


if __name__=="__main__":
    for mask,bills in zip(MASKS,((280,255),(154,144),(80,75)),strict=True):
        sizes = [[len(g) for g in groups(mask,packed)] for packed in (False,True)]
        assert tuple(map(sum,sizes))==bills
        print(mask,sizes,bills)
