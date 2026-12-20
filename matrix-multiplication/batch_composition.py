"""Execute the nine-coordinate aggregate inside an outer tensor over the integers."""
from math import prod
import numpy as np

import catalogue
from centered import small_batch, rank_bound
from tile_basis import scaled_tensor, sparse_outer, normalize


def fixture(d, n, batches):
    terms = catalogue.load_scheme(d)
    if d == 4:
        terms = sparse_outer(terms)
    elif d == 8:
        terms = [normalize(term) for term in terms]
    catalogue.verify(d,terms)
    q = 8
    slots, scales = scaled_tensor(terms)
    u,v,w = np.array(slots, dtype=object)
    rng = np.random.default_rng(6100+n)
    a,b = rng.integers(-3,4,(2,n,n)).astype(object)

    def blocks(x):
        matrix = np.pad(x, ((0,d*q-n),)*2)
        return matrix.reshape(d,q,d,q).transpose(0,2,1,3).reshape(d*d,-1)

    def lift(x, rows):
        data = (rows @ blocks(x)).reshape(len(rows),q,q)
        return np.pad(data, ((0,sum(batches)-len(rows)),(0,0),(0,0)))

    left, right = lift(a,u),lift(b,v)
    products = []
    offset = 0
    for size in batches:
        end = offset+size
        z,scale = small_batch(left[offset:end],right[offset:end])
        if scale != 3**9:
            raise ArithmeticError("unexpected output normalization")
        products.extend(z)
        offset = end
    packed = np.stack(products[:len(terms)]).reshape(len(terms),-1)
    # Lille's output slot is transposed at the block level.
    z = (w.T @ packed).reshape(d,d,q,q).transpose(1,2,0,3).reshape(d*q,d*q)
    expected = np.pad(a@b, ((0,d*q-n),)*2)*prod(scales)*3**9
    if not np.array_equal(z,expected):
        raise ArithmeticError("wrong recombined product")
    print(f"n={n}, {d*q} padded, {len(terms)} terms in {len(batches)} batches, "
          f"{sum(rank_bound(p,2) for p in batches)} gates, all {z.size} entries correct")


def gaussian_fixture():
    """Whole-product check of the 14-row grids, three-real-product conversion and rim."""
    from projected_grid import execute as projected
    from sparse_grid import execute, point_products

    d, k, t = 4, 3, 2
    q = k*t**3
    s = d*q
    n, tile = s+5, 4
    rng = np.random.default_rng(8171)
    x, y = rng.integers(-3, 4, (2,n,n,2)).astype(object)
    terms = sparse_outer(catalogue.load_scheme(d))
    catalogue.verify(d,terms)
    slots, scales = scaled_tensor(terms)
    u, v, w = np.array(slots, dtype=object)

    def lift(a, rows):
        blocks = a[:s,:s].reshape(d,q,d,q,2).transpose(0,2,1,3,4)
        return (rows @ blocks.reshape(d*d,-1)).reshape(len(rows),q,q,2)

    a, b = lift(x,u), lift(y,v)
    parts = [execute(t,k,a[i:i+14],b[i:i+14]) for i in range(0,42,14)]
    parts.append(point_products(a[42:], b[42:]))
    packed = np.concatenate(parts).reshape(len(terms),-1)
    core = (w.T @ packed).reshape(d,d,q,q,2).transpose(1,2,0,3,4).reshape(s,s,2)

    def rectangular(left, right):
        m, inner = left.shape[:2]
        out = right.shape[1]

        def pad(arr):
            return np.pad(arr, [(0, -size % tile) for size in arr.shape[:2]]+[(0,0)])

        padded_x, padded_y = pad(left), pad(right)
        r, l = padded_x.shape[0]//tile, padded_x.shape[1]//tile
        c = padded_y.shape[1]//tile
        aa = padded_x.reshape(r,tile,l,tile,2).transpose(0,2,1,3,4)
        bb = padded_y.reshape(l,tile,c,tile,2).transpose(0,2,1,3,4)
        if inner != right.shape[0]:
            raise ArithmeticError("mismatched rectangle")
        z = point_products(aa[:,:,None], bb[None,:]).sum(axis=1)
        return z.transpose(0,2,1,3,4).reshape(r*tile,c*tile,2)[:m,:out]

    den = prod(scales)
    z = den*rectangular(x[:,s:], y[s:,:])
    z[:s,:s] += core
    z[s:,:] += den*rectangular(x[s:,:s], y[:s,:])
    z[:s,s:] += den*rectangular(x[:s,:s], y[:s,s:])
    xr, xi, yr, yi = (arr[...,j] for arr in (x,y) for j in (0,1))
    expected = np.stack((xr@yr-xi@yi, xr@yi+xi@yr), axis=-1)
    if not np.array_equal(z, den*expected):
        raise ArithmeticError("incorrect assembled Gaussian matrix product")
    alternate = np.concatenate([projected(t,a[i:i+12],b[i:i+12]) for i in range(0,48,12)])
    repacked = (w.T @ alternate.reshape(len(terms),-1)).reshape(d,d,q,q,2)
    if not np.array_equal(repacked.transpose(1,2,0,3,4).reshape(s,s,2), core):
        raise ArithmeticError("incorrect four-batch core")
    print(f"n={s}, four projected batches of 12 agree with the complete core")
    print(f"n={n}, core {s}, 3 batches of 14 plus 6 singles, rim {n-s}, "
          f"all {n*n} Gaussian integer entries exact")


if __name__ == "__main__":
    fixture(4,31,[24]*2)
    fixture(8,64,[24]*14)
    fixture(8,63,[24]*2+[29]*10)
    fixture(5,39,[23,24,28,29])
    gaussian_fixture()
