"""Pack and verify dense two-by-two products in two structured matrix products."""
from collections import Counter
from itertools import combinations, permutations, product
from math import comb, factorial


def support(n, upper=False, dense_left=False):
    """Triples index A[i,h] B[h,j] in output C[i,j]."""
    return {(i, h, j) for i, h, j in product(range(n), repeat=3)
            if (dense_left or abs(i - h) <= 1) and (not upper or h <= j)}


def cubes(n, upper=False):
    """A maximum packing of monomial-disjoint coordinate two-cubes."""
    for s in range(0, n - 1, 2):
        # s+1 is the largest inner index of this pair.
        start = s + 1 if upper else 0
        for j in range(start, n - 1, 2):
            yield (s, s+1), (s, s+1), (j, j+1)


# Each row is one actual product. The first two four-vectors give the
# linear forms on a two-by-two A and B and the last distributes the
# product to a two-by-two C. Within each matrix the order is row-major.
STRASSEN = (
    ((1, 0, 0, 1), (1, 0, 0, 1), (1, 0, 0, 1)),
    ((0, 0, 1, 1), (1, 0, 0, 0), (0, 0, 1, -1)),
    ((1, 0, 0, 0), (0, 1, 0, -1), (0, 1, 0, 1)),
    ((0, 0, 0, 1), (-1, 0, 1, 0), (1, 0, 1, 0)),
    ((1, 1, 0, 0), (0, 0, 0, 1), (-1, 1, 0, 0)),
    ((-1, 0, 1, 0), (1, 1, 0, 0), (0, 0, 0, 1)),
    ((0, 1, 0, -1), (0, 0, 1, 1), (1, 0, 0, 0)),
)


def gates(n, upper=False):
    yield from pack_gates(support(n, upper), cubes(n, upper))


def pack_gates(paths, tiles):
    """Realize chosen two-cubes and the scalar remainder in any index labeling."""
    remaining = set(paths)
    for rows, inner, cols in tiles:
        tile = set(product(rows, inner, cols))
        if len(rows) != 2 or len(inner) != 2 or len(cols) != 2 or len(tile) != 8:
            raise ValueError('The seven-gate stencil requires two distinct indices per axis')
        if not tile <= remaining:
            raise ValueError('A tile overlaps a previous tile or leaves the support')
        remaining -= tile
        slots = [list(product(rows, inner)), list(product(inner, cols)),
                 list(product(rows, cols))]
        for coefficients in STRASSEN:
            yield [{ij: value for ij, value in zip(slot, stencil) if value}
                   for slot, stencil in zip(slots, coefficients)]
    for i, h, j in sorted(remaining):
        yield [{(i, h): 1}, {(h, j): 1}, {(i, j): 1}]


def edge_difference(head, tail):
    difference = Counter(head)
    difference.subtract(tail)
    return {coord: v for coord, v in difference.items() if v}


def measured_graph(circuit, tiles, slot):
    """Return vertex potentials and one signed edge per gate in this slot."""
    blocks = set()
    for rows, inner, cols in tiles:
        grid = ((rows, inner), (inner, cols), (rows, cols))[slot]
        blocks.add(tuple(product(*grid)))
    covered = set()
    vertices = [{}]  # common ground
    available = {}

    def edge(head, tail):
        form = edge_difference(vertices[head], vertices[tail])
        for sign in (1, -1):
            key = tuple(sorted((ij, sign*x) for ij, x in form.items()))
            assert key not in available
            available[key] = (head, tail, sign)

    for block in sorted(blocks):
        assert covered.isdisjoint(block)
        covered.update(block)
        a, b, c, d = block
        if slot == 2:
            b, c = c, b  # the output stencil exchanges the two off-diagonals
        t, u, v, w = range(len(vertices), len(vertices) + 4)
        vertices.extend(({a: 1, d: 1}, {a: 1}, {a: 1, b: 1}, {a: 1, c: -1}))
        for head, tail in combinations((0, t, u, v, w), 2):
            if (head, tail) != (v, w):
                edge(head, tail)
    used = {ij for gate in circuit for ij in gate[slot]}
    for ij in sorted(used - covered):
        vertices.append({ij: 1})
        edge(len(vertices) - 1, 0)
    assert len(vertices) == len(used) + 1
    gate_edges = [available[tuple(sorted(gate[slot].items()))] for gate in circuit]
    return vertices, gate_edges


def check_coefficients(n, upper):
    wanted = {((i, h), (h, j), (i, j)): 1 for i, h, j in support(n, upper)}
    actual = Counter()
    circuit = list(gates(n, upper))
    tiles = list(cubes(n, upper))
    # Evaluate the graph representation at the coefficient level before
    # expanding gates. Every occurrence, including a repeated ray, is checked.
    for slot in range(3):
        vertices, edges = measured_graph(circuit, tiles, slot)
        for gate, (head, tail, sign) in zip(circuit, edges):
            difference = edge_difference(vertices[head], vertices[tail])
            assert gate[slot] == {ij: sign*x for ij, x in difference.items()}
    for a, b, destinations in circuit:
        for (left, x), (right, y), (out, z) in product(a.items(), b.items(),
                                                        destinations.items()):
            actual[left, right, out] += x * y * z
    # Equality of sparse tensors also checks every off-support coefficient.
    assert {key: v for key, v in actual.items() if v} == wanted
    return len(circuit)


def check_cubes(n, upper):
    target = support(n, upper)
    pairs = list(combinations(range(n), 2))
    candidate_count = 0
    for rows, inner, cols in product(pairs, repeat=3):
        found = all(t in target for t in product(rows, inner, cols))
        expected = (rows == inner and rows[1] == rows[0] + 1
                    and (not upper or inner[1] <= cols[0]))
        assert found == expected
        candidate_count += found
    assert candidate_count == (comb(n, 3) if upper else (n - 1)*comb(n, 2))
    # A three-cube in these masks would have three common left neighbors.
    for inner in combinations(range(n), 3):
        assert sum(all(abs(i - h) <= 1 for h in inner) for i in range(n)) < 3
    largest = 2 if candidate_count else 1

    packing = list(cubes(n, upper))
    optimum = comb((n + 1)//2, 2) if upper else (n//2)**2
    budget = sum((n - v)//2 if upper else n//2 for v in range(1, n, 2))
    assert len(packing) == optimum == budget
    ordinary = (n + 1)*(3*n - 2)//2 if upper else n*(3*n - 2)
    gate_count = check_coefficients(n, upper)
    assert len(target) == ordinary and gate_count == ordinary - optimum
    return largest, candidate_count, optimum, gate_count


def permutation_group_size(n, upper):
    target = support(n, upper)
    perms = list(permutations(range(n)))
    return sum(all((p[i], q[h], r[j]) in target for i, h, j in target)
               for p, q, r in product(perms, repeat=3))


if __name__ == "__main__":
    print("n right largest_side candidates packed scalar_products")
    for n in range(2, 10):
        # The fully dense control contains the whole n-by-n-by-n box.
        assert len(support(n, dense_left=True)) == n**3
        for upper in (False, True):
            print(n, "upper" if upper else "dense", *check_cubes(n, upper))
            if n <= 4:
                size = (2 if upper else 8) if n == 2 else (1 if upper else 2*factorial(n))
                assert permutation_group_size(n, upper) == size
    print("All three slot graphs and gate expansions agree in all 16 structured cases.")
