"""Check the degree-two criterion for exact real bilinear rank.

For independent input entries and every reachable output, rank equals the
path count exactly when there is no complete 2 x 2 x 2 box. All row and
column degrees of both masks must be at most two.

In an inner rectangle R_h x C_h, label each row by its other inner index
in A, if present, and each column by its other inner index in B. A collision
requires equal, present labels. Three collisions force a 2 x 2 rectangle
and connect all four labels, so the fourth cell collides through the same
partner g. Both rectangles are saturated and form an isolated box.

The substitution argument in theory.md charges singleton outputs first
and then each collision incidence in a rectangle with at most two.
Projection fixes the collision coordinates. Deleting other inner blocks
on the opposite input side leaves each surviving box unchanged. With
one box the residual tensor is ordinary 2 x 2 matrix multiplication,
of real rank seven by the classical rank theorem. With several boxes,
we only use the output flattening for a lower bound. The seven-product
upper bound already proves strict savings in that case.
"""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from runpy import run_path

if __package__:
    from .packing import validate
    from .rank_certificate import certificate
else:
    from packing import validate
    from rank_certificate import certificate

pack_gates = run_path(str(Path(__file__).resolve().parents[1] / "structured_cubes.py"))["pack_gates"]


def transpose(rows, width):
    """Convert rows to columns or columns to rows, preserving empty labels."""
    cols = [[] for _ in range(width)]
    for i, row in enumerate(rows):
        for j in row:
            assert 0 <= j < width
            cols[j].append(i)
    return tuple(map(tuple, cols))


def check_formula(paths, boxes):
    """Expand all coefficients of the packed formula, including cancellations."""
    expansion = Counter()
    gates = list(pack_gates(paths, boxes))
    assert len(gates) == len(paths) - len(boxes)
    for x, y, z in gates:
        for i, j, k in product(x, y, z):
            expansion[i, j, k] += x[i] * y[j] * z[k]
    expected = {((i, h), (h, j), (i, j)): 1 for i, h, j in paths}
    assert {term: v for term, v in expansion.items() if v} == expected


def analyze(a, b):
    """Return certified bounds for masks stored as lists of rows."""
    rows = transpose(a, len(b))
    for mask in (a, rows, b):
        assert all(len(row) == len(set(row)) <= 2 for row in mask)
    assert all(d <= 2 for d in Counter(j for row in b for j in row).values())
    left = {(i, h) for i, row in enumerate(a) for h in row}
    right = {(h, j) for h, row in enumerate(b) for j in row}
    paths = {(i, h, j) for i, h in left for j in b[h]}
    hits = Counter((i, j) for i, h, j in paths)
    assert set(hits.values()) <= {1, 2}

    # A full box exhausts both of its inner indices. Find all of them
    # independently of the matching used by packing.validate.
    boxes = []
    residual = {}
    for h, g in combinations(range(len(b)), 2):
        common_rows = set(rows[h]).intersection(rows[g])
        common_cols = set(b[h]).intersection(b[g])
        if len(common_rows) == len(common_cols) == 2:
            box = (tuple(sorted(common_rows)), (h, g), tuple(sorted(common_cols)))
            boxes.append(box)
            for t in (h, g):
                assert t not in residual
                residual[t] = set(product(common_rows, common_cols))

    cert = certificate(a, b)
    assert cert["paths"] == len(paths) and cert["outputs"] == len(hits)
    assert cert["singleton_outputs"] == sum(v == 1 for v in hits.values())
    assert cert["collisions"] == sum(v == 2 for v in hits.values())
    assert {h: set(cells) for h, cells in cert["residual_blocks"].items()} == residual
    assert cert["residual_outputs"] == 4 * len(boxes)
    # No former singleton lies in a surviving inner block, so projection
    # cannot introduce a new coefficient anywhere in the residual tensor.
    assert {(i, h, j) for i, h, j in paths if h in residual} == {
        p for box in boxes for p in product(*box)
    }
    assert validate(left, right) == len(boxes)
    if boxes:
        check_formula(paths, boxes)
    charged = cert["singleton_outputs"] + cert["local_charge"]
    assert charged == len(paths) - 8 * len(boxes)
    lower = charged + 7 if len(boxes) == 1 else cert["rank_lower"]
    upper = len(paths) - len(boxes)
    assert lower <= upper <= len(paths)
    assert (lower == len(paths)) == (upper == len(paths)) == (not boxes)
    return dict(paths=len(paths), outputs=len(hits), singletons=cert["singleton_outputs"],
                doubles=cert["collisions"], boxes=len(boxes),
                rank_lower=lower, rank_upper=upper)


def matched(q):
    """Return two q-by-q support pairs with the same output multiplicities."""
    if q < 6:
        raise ValueError("The second tour needs at least four distinct vertices")

    def tour(order):
        return tuple(zip(order, order[1:] + order[:1]))

    cycle = tour(tuple(range(q)))
    parallel = ((0, 1), (0, 1))
    left = parallel + tour(tuple(range(2, q)))
    right = parallel + tour((3, 2, *range(4, q)))
    # The tours specify rows of A but columns of B.
    return (cycle, transpose(cycle, q)), (left, transpose(right, q))


def masks(n):
    choices = [row for d in range(3) for row in combinations(range(n), d)]
    for mask in product(choices, repeat=n):
        if all(len(col) <= 2 for col in transpose(mask, n)):
            yield mask


def check():
    # Padding by empty rows and columns also covers rectangular supports
    # with all three dimensions at most three.
    for n, expected, boxed in ((1, 2, 0), (2, 16, 1), (3, 265, 108)):
        supports = list(masks(n))
        assert len(supports) == expected
        counts = Counter(analyze(a, b)["boxes"] for a, b in product(supports, repeat=2))
        assert sum(counts.values()) == len(supports)**2
        assert set(counts) <= {0, 1} and counts[1] == boxed
        print(f"n={n}   {len(supports)**2} support pairs   {counts[1]} with one box")

    for q in range(6, 33):
        for boxes, (a, b) in enumerate(matched(q)):
            assert all(len(row) == 2 for mask in (a, b, transpose(a, q), transpose(b, q))
                       for row in mask)
            result = analyze(a, b)
            assert result == dict(paths=4*q, outputs=3*q, singletons=2*q, doubles=q,
                                  boxes=boxes, rank_lower=4*q-boxes, rank_upper=4*q-boxes)
            if q == 16:
                print("q=16", "parallel pair" if boxes else "cycle", result)

    # Several boxes still give strict savings, without using rank additivity.
    disjoint = ((0, 1), (0, 1), (2, 3), (2, 3))
    result = analyze(disjoint, disjoint)
    assert result["boxes"] == 2 and result["rank_upper"] == 14 < result["paths"]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    check()
