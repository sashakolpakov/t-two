"""Exact checks of the tetrahedral three-by-three identity and path incidence."""
from fractions import Fraction
from itertools import combinations, permutations, product
from math import sqrt


VERTICES = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
ENTRIES = tuple(product(range(3), repeat=2))
PAIRS = tuple(permutations(range(4), 2))
TRACE = tuple(int(i == j) for i, j in ENTRIES)


def edge(i, j):
    """Four times the coefficient matrix for the directed measurement."""
    return tuple(VERTICES[i][a] * (VERTICES[j][b] - VERTICES[i][b])
                 for a, b in ENTRIES)


def rank(rows):
    """Row echelon reduction over the rationals."""
    data = [list(map(Fraction, row)) for row in rows]
    height = 0
    for column in range(len(data[0])):
        pivot = next((i for i in range(height, len(data)) if data[i][column]), None)
        if pivot is None:
            continue
        data[pivot], data[height] = data[height], data[pivot]
        for i in range(height + 1, len(data)):
            if data[i][column]:
                ratio = data[i][column] / data[height][column]
                data[i] = [a - ratio * b for a, b in zip(data[i], data[height])]
        height += 1
        if height == len(data):
            break
    return height


def check_identity(forms):
    cycles = [(forms[i, j], forms[j, k], forms[k, i])
              for i, j, k in permutations(range(4), 3)]
    for a, b, c in product(range(9), repeat=3):
        i, j = ENTRIES[a]
        k, l = ENTRIES[b]
        m, h = ENTRIES[c]
        value = 64 * TRACE[a] * TRACE[b] * TRACE[c]
        value += sum(left[a] * right[b] * output[c] for left, right, output in cycles)
        assert value == 64 * int(j == k and l == m and h == i)
    for j, k in PAIRS:
        # Omit the common nonzero normalization in this rank calculation.
        current = [[sum(forms[i, j][a] * forms[k, i][b] for i in range(4)
                        if i != j and i != k) for b in range(9)] for a in range(9)]
        assert rank(current) == 2
        # C is trace-paired with the output, so C's two indices are reversed.
        for r, s in ENTRIES:
            assert sum(current[3*r+h][3*h+s] for h in range(3)) == 0


def check_graph(forms):
    rays = [TRACE] + [forms[pair] for pair in PAIRS]
    assert rank(rays) == 9
    expected = set()
    for j in range(4):
        group = [n for n, (_, target) in enumerate(PAIRS, 1) if target == j]
        assert tuple(sum(rays[n][a] for n in group) for a in range(9)) == tuple(
            -4 * x for x in TRACE)
        expected.add(tuple([0] + group))
    observed = {indices for indices in combinations(range(13), 4)
                if rank([rays[i] for i in indices]) < 4}
    assert observed == expected
    assert all(rank([rays[i] for i in triple]) == 3
               for triple in combinations(range(13), 3))
    return sorted(observed)


def check_path_restrictions(forms):
    for j, vertex in enumerate(VERTICES):
        a, b, c = vertex
        plane = ((b, -a, 0), (c, 0, -a))
        path_values = []
        joint_rows = []
        for u in plane:
            # Use B=u x_j^T. The factor four relative to y_j leaves ranks intact.
            right = [u[r] * vertex[s] for r, s in ENTRIES]
            assert sum(right[3*k+k] for k in range(3)) == 0
            measured = [sum(v*w for v, w in zip(forms[pair], right)) for pair in PAIRS]
            assert all(value == 0 for pair, value in zip(PAIRS, measured) if pair[1] != j)
            assert sum(measured) == 0
            path_values.append(measured)
            for r, s in ENTRIES:
                joint_rows.append([int(i == r) * u[h] * vertex[s] for i, h in ENTRIES])
        assert rank(path_values) == 2
        assert rank(joint_rows) == 6


def check_weights(forms):
    assert sum(v*v for v in TRACE) ** 3 == 27
    assert all(Fraction(sum(v*v for v in form), 16) == Fraction(3, 2)
               for form in forms.values())
    for a, b in ENTRIES:
        vertex_sum = sum(x[a]*x[b] for x in VERTICES)
        edge_sum = sum((VERTICES[j][a] - VERTICES[i][a]) *
                       (VERTICES[j][b] - VERTICES[i][b]) for i, j in PAIRS)
        assert vertex_sum == 4 * int(a == b)
        assert edge_sum == 32 * int(a == b)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for this check.")
    forms = {pair: edge(*pair) for pair in PAIRS}
    check_identity(forms)
    groups = check_graph(forms)
    check_path_restrictions(forms)
    check_weights(forms)
    central, peripheral = sqrt(27), sqrt(27/8)

    def cost(p):
        return central**p + 24 * peripheral**p

    lo, hi = 0.0, 1.0
    for _ in range(55):
        mid = (lo + hi) / 2
        if cost(mid) < 27:
            lo = mid
        else:
            hi = mid
    print("729 exact coefficients. Twelve rank-two currents plus the trace channel.")
    print("Dependent quadruples (trace = 0, then lexicographic edges):", groups)
    print(f"Total mass {cost(1):.8f}, cost at p=0.1 {cost(.1):.8f}, crossing p≈{hi:.8f}")
