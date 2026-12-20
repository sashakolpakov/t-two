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


if __name__ == "__main__":
    fixture(4,31,[24]*2)
    fixture(8,64,[24]*14)
    fixture(8,63,[24]*2+[29]*10)
    fixture(5,39,[23,24,28,29])
