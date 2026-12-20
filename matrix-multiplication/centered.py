"""Exact certificates for simultaneous multiplication on nine finite torsors.

Each three-digit group is a set of omitted coordinates, one group per
tensor slot. The supports are data. No optimizer is needed for verification.
"""
from collections import Counter
from itertools import product


def parse(data):
    return tuple(tuple(sum(1 << int(i) for i in mask) for mask in line.split())
                 for line in data.strip().splitlines())


SUPPORTS = {
    24: parse("""
478 023 156
124 567 038
017 346 258
234 157 068
348 257 016
035 267 148
058 137 246
347 025 168
028 467 135
128 047 356
378 045 126
345 167 028
015 237 468
578 236 014
047 123 568
037 145 268
012 457 368
078 134 256
178 036 245
247 056 138
278 456 013
158 367 024
357 126 048
148 067 235
"""),
    29: parse("""
027 135 468
234 167 058
368 147 025
578 016 234
138 456 027
024 157 368
178 025 346
567 034 128
026 578 134
048 125 367
235 078 146
135 278 046
568 124 037
268 015 347
018 267 345
067 458 123
034 156 278
124 378 056
245 038 167
167 045 238
246 035 178
357 246 018
458 236 017
267 013 458
347 068 125
356 478 012
014 237 568
038 146 257
145 238 067
"""),
}

# Deleting row 11 in each list also yields useful partial batches.
for size in (24, 29):
    SUPPORTS[size-1] = SUPPORTS[size][:10] + SUPPORTS[size][11:]
PROFILE = {23: (1, 6, 6, 0), 24: (1, 6, 8, 0),
           28: (1, 9, 30, 1), 29: (1, 9, 32, 2)}


def bits(mask):
    return [i for i in range(9) if mask >> i & 1]


def certificate(p, verbose=False):
    """Check all p^3 choices and correction coefficients with exact integers."""
    rows = SUPPORTS[p]
    if len(rows) != p or any(len(set(col)) != p for col in zip(*rows)):
        raise ArithmeticError("wrong number of products or repeated omission set")
    for u, v, w in rows:
        if (u | v | w) != 511 or any(s.bit_count() != 3 for s in (u, v, w)):
            raise ArithmeticError("not a tripartition of nine labels")

    counts = Counter()
    for i, j, k in product(range(p), repeat=3):
        a, b, c = rows[i][0], rows[j][1], rows[k][2]
        replicated = a & b & c
        twice = ((a & b) | (b & c) | (a & c)) ^ replicated
        if twice:
            counts["centered"] += 1
        elif i == j == k:
            counts["diagonal"] += 1
        elif not replicated:
            raise ArithmeticError(f"unresolved mixed choice {i,j,k}")
        else:
            counts[replicated] += 1
    diagonal = counts.pop("diagonal")
    centered = counts.pop("centered")
    sizes = tuple(sum(counts[r] for r in counts if r.bit_count() == s) for s in range(1,4))
    if diagonal != p or diagonal + centered + sum(sizes) != p**3:
        raise ArithmeticError("incorrect census")
    # Solve on actual intersections. A subset absent as a full intersection
    # need not be included. Validate that all surviving weights are signs.
    corrections = {0: 1}
    for r in sorted(counts):
        weight = -sum(v for d,v in corrections.items() if d & r == d)
        if weight:
            if weight != (-1)**r.bit_count():
                raise ArithmeticError("correction requires a different weight")
            corrections[r] = weight
    for r in counts:
        if sum((-1)**s.bit_count() for s in corrections if s & r == s) != 0:
            raise ArithmeticError("incorrect cancellation")
    profile = tuple(sum(s.bit_count() == i for s in corrections) for i in range(4))
    if profile != PROFILE[p]:
        raise ArithmeticError(f"changed rank profile {profile}")
    if verbose:
        print(f"{diagonal} diagonal, {centered} centered, {sizes} replicated, {profile}")
    return tuple(sorted(corrections))


def rank_bound(p, t):
    if t < 1:
        raise ValueError("expected a positive integer")
    return sum(c * (t+1)**(9-i) for i,c in enumerate(PROFILE[p]))


def small_batch(x, y):
    """Execute a t=2 batch in exact rational arithmetic, including all corrections."""
    import numpy as np

    t, m = 2, 3
    q = t**3
    p = len(x)
    if x.shape != (p,q,q) or y.shape != x.shape:
        raise ValueError("expected matching 8-by-8 blocks")
    x, y = x.astype(object), y.astype(object)
    rows = SUPPORTS[p]
    corrections = certificate(p)
    primal = np.vstack([np.eye(t, dtype=object), -np.ones((1,t), dtype=object)])
    dual = primal @ (m*np.eye(t, dtype=object) - 1)
    if (np.any(primal.sum(axis=0)) or np.any(dual.sum(axis=0)) or
            not np.array_equal(primal.T @ dual, m*np.eye(t))):
        raise ArithmeticError("incorrect primal and dual maps")

    def along(a, j, mat):
        return np.moveaxis(np.tensordot(mat, a, axes=(1,j)), 0, j)

    def encode(a, u, v, w, slot):
        # Row, inner and column coordinates belong to V, W, U respectively.
        axes = (bits(v)+bits(w)) if slot == 0 else (bits(w)+bits(u))
        data = a.reshape((t,)*6)
        for j, label in enumerate(axes):
            mat = dual if slot == 1 and w & (1 << label) else primal
            data = along(data,j,mat)
        ordered = data.transpose(np.argsort(axes))
        return ordered.reshape(tuple(m if j in axes else 1 for j in range(9)))

    left = [encode(a,*row,0) for a,row in zip(x,rows)]
    right = [encode(b,*row,1) for b,row in zip(y,rows)]
    result = np.zeros((p,)+(m,)*6, dtype=object)
    charged = 0
    for d in corrections:
        shape = tuple(1 if d >> j & 1 else m for j in range(9))

        def aggregate(arrays, slot):
            out = np.zeros(shape, dtype=object)
            for row, data in zip(rows, arrays):
                if row[slot] & d == d:
                    out += data
            return out

        z = aggregate(left,0) * aggregate(right,1)
        charged += z.size
        for i, (u,v,w) in enumerate(rows):
            if w & d == d:
                marginal = z.sum(axis=tuple(bits(w)))
                result[i] += (-m)**d.bit_count() * marginal
    decoded = []
    for i, (u,v,w) in enumerate(rows):
        a = result[i]
        for j in range(6):
            a = along(a, j, dual.T)
        axes = bits(v)+bits(u)
        order = [sorted(axes).index(j) for j in axes]
        decoded.append(a.transpose(order).reshape(q,q))
    if charged != rank_bound(p, t):
        raise ArithmeticError("wrong scalar gate count")
    return np.stack(decoded), m**9


def fixture(p):
    import numpy as np

    q = 8
    rng = np.random.default_rng(3800+p)
    x, y = rng.integers(-1, 2, (2,p,q,q), dtype=np.int64)
    actual, scale = small_batch(x,y)
    if not np.array_equal(actual, scale*(x@y)):
        raise ArithmeticError("wrong batch product")
    charged = rank_bound(p,2)
    print(f"{p} products of order {q}, all {p*q*q} entries correct, {charged} gates")


if __name__ == "__main__":
    for batch in sorted(SUPPORTS):
        certificate(batch, verbose=True)
        fixture(batch)
