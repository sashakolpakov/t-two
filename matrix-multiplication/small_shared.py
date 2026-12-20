"""Short signed linear maps at fixed rank for BILR 3 and Lille 4..8.

Run with no arguments for BILR, or supply the five pinned compressed Lille
archives in increasing order for all six bases. No network access.
"""
from collections import Counter
from itertools import combinations


# Product count, signed additions including transpose, fixed nonunit scales.
SHARED = {
    3: (23, 62, 0),
    4: (48, 288, 54),
    5: (93, 452, 12),
    6: (153, 739, 22),
    7: (249, 1412, 127),
    8: (336, 3042, 416),
}


def cyclic():
    """Expand the two fixed cubes and seven order-three orbits in check.py."""
    import check

    def vector(text):
        row = check.coordinate_form(text)
        return tuple(row.get(k, 0) for k in range(9))

    terms = [(vector(text),)*3 for text in check.CUBES]
    for texts in check.ORBITS.values():
        triad = tuple(map(vector, texts))
        terms.extend(triad[i:] + triad[:i] for i in range(3))
    return terms


def linear_map(vectors):
    """Rows are signed sets of distinct wires, up to a final sum per row."""
    from weighted_lita import Tape

    tape = Tape(len(vectors[0]))
    scaled = {}
    rows = []
    for vector in vectors:
        row = {}
        for i, x in enumerate(vector, 1):
            if x:
                k = i, abs(x)
                if k not in scaled:
                    scaled[k] = tape.scale(*k)
                row[scaled[k]] = 1 if x > 0 else -1
        rows.append(row)

    def key(row, i, j):
        return min(i, j), max(i, j)*row[i]*row[j]

    # The key (i, ±j) counts both a signed pair and its negation.
    freq = Counter(key(row, i, j) for row in rows for i, j in combinations(row, 2))
    while freq:
        a, b = max(freq, key=freq.get)
        if freq[a, b] < 2:
            break
        u = tape.add(a, b)
        for row in rows:
            if a not in row or abs(b) not in row or key(row, a, abs(b)) != (a, b):
                continue
            sign = row[a]
            # Delete exactly the counts of pairs touching a removed wire.
            for i in (a, abs(b)):
                for j in row:
                    if i != j:
                        pair = key(row, i, j)
                        freq[pair] -= 1
                        if not freq[pair]:
                            del freq[pair]
                del row[i]
            row[u] = sign
            for j in row:
                if u != j:
                    freq[key(row, u, j)] += 1
    tape.outputs = [tape.total(i*s for i, s in row.items()) for row in rows]
    return tape


def verify(n, path=None):
    """Reconstruct the exact tensor and certify the unchanged-rank bill."""
    import catalogue
    from practical_bases import LILLE
    from tile_basis import normalize, sparse_outer

    if n == 3:
        terms = cyclic()
        expected = (23, 92, 0)
    else:
        if path is None:
            raise ValueError("supply a local Lille archive")
        terms = catalogue.load_scheme(n, path)
        terms = sparse_outer(terms) if n == 4 else [normalize(t) for t in terms]
        expected = LILLE[n]
    catalogue.verify(n, terms)
    rank, m = len(terms), n*n
    entries = [x for t in terms for row in t for x in row if x]
    if (rank, len(entries)-2*rank-m, sum(abs(x) != 1 for x in entries)) != expected:
        raise ArithmeticError("incorrect unshared bill")
    adds, scales = rank-m, 0
    for rows in zip(*terms):
        tape = linear_map(rows)
        for i in range(m):
            if tape.apply([int(i == j) for j in range(m)]) != [row[i] for row in rows]:
                raise ArithmeticError("incorrect signed map")
        # Every wire must reach an output. This makes the transpose
        # correction exactly rank-m for the third slot.
        live = set(map(abs, tape.outputs))
        for k in range(len(tape.gates)-1, -1, -1):
            if m+1+k not in live:
                raise ArithmeticError("dead wire")
            x, y, _ = tape.gates[k]
            live.add(abs(x))
            if y is not None:
                live.add(abs(y))
        if len(live) != m+len(tape.gates):
            raise ArithmeticError("unused input")
        adds += len(tape.gates) - tape.scales
        scales += tape.scales
    if (rank, adds, scales) != SHARED[n]:
        raise ArithmeticError("incorrect shared bill", n, rank, adds, scales)
    print(n, rank, adds, scales, adds+scales, flush=True)
    return rank, adds, scales


if __name__ == "__main__":
    import sys
    if len(sys.argv) not in (1, 6):
        raise SystemExit("Supply five local Lille archives in order 4..8, or none.")
    print("n rank additions scales linear")
    verify(3)
    for d, archive in enumerate(sys.argv[1:], 4):
        verify(d, archive)
