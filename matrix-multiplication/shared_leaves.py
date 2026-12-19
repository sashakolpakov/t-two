"""Multiply block matrices with a bilinear tensor and share commutative leaf gates.

Uses the Lille outer tensor in trace convention and Rosowski's inner scalar
circuit. Each edge of a bipartite graph is one outer summand, joining the
projective classes of its two input forms. Choosing the left endpoint means
computing (Y^T X^T)^T, so the pure shared gates use X. Choosing the right
endpoint means using XY directly, so they use Y. A minimum vertex cover
minimizes the number of such pure-product families. Every selected class
requires one scalar product per unordered pair of inner indices.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm

import catalogue
import commutative
from reductions import flips, projective


# Elementary shears of the pinned size-5 scheme. Term indices refer to the
# ordered list immediately before each shear; reductions.flips appends the
# two changed terms. This witness lowers the cover from 87 to 85.
FIVE_FLIPS = ((2, 62, 86, -1), (1, 61, 84, -1), (0, 91, 33, -1), (0, 91, 92, 1))


def replay_flips(outer, moves):
    for move in moves:
        outer = next(new for label, new in flips(outer) if label == move)
    return outer


def minimum_cover(edges):
    """König's construction. Match B to A first to prefer direct singleton terms."""
    adjacent = defaultdict(list)
    for a, b in edges:
        adjacent[b].append(a)
    match = {}

    def augment(b, seen):
        for a in adjacent[b]:
            if a in seen:
                continue
            seen.add(a)
            if a not in match or augment(match[a], seen):
                match[a] = b
                return True
        return False

    for b in adjacent:
        augment(b, set())
    reachable_b = set(adjacent) - set(match.values())
    reachable_a = set()
    todo = list(reachable_b)
    while todo:
        b = todo.pop()
        for a in adjacent[b]:
            if a in reachable_a or match.get(a) == b:
                continue
            reachable_a.add(a)
            if a in match and match[a] not in reachable_b:
                reachable_b.add(match[a])
                todo.append(match[a])

    cover_b = set(adjacent) - reachable_b
    if len(reachable_a) + len(cover_b) != len(match):
        raise ValueError("matching and cover disagree")
    if any(a not in reachable_a and b not in cover_b for a, b in edges):
        raise ValueError("uncovered summand")
    return reachable_a, cover_b


def compact(x):
    return x.numerator if isinstance(x, Fraction) and x.denominator == 1 else x


def build(outer, d, k, transpose_terms=None):
    """Return an exact circuit, with global sparse forms and row-major outputs."""
    n = d*k
    normalized = []
    for left, right, weights in outer:
        a, u = projective(left)
        b, v = projective(right)
        normalized.append((tuple(map(compact, a)), tuple(map(compact, b)),
                           tuple(compact(u*v*w) for w in weights)))
    edges = [(a, b) for a, b, _ in normalized]
    if transpose_terms is None:
        _, cover_b = minimum_cover(edges)
        transposed = {t for t, (_, b) in enumerate(edges) if b not in cover_b}
    else:
        transposed = set(transpose_terms)
        if not transposed <= set(range(len(outer))):
            raise ValueError("invalid term index in transposition list")
    selected = {(0, a) if t in transposed else (1, b) for t, (a, b) in enumerate(edges)}
    inner, outputs = commutative.scheme(k)
    commutative.verify(k, inner, outputs)

    # Lift each inner linear form to a sparse form in entries of the two full
    # n-by-n inputs. An entry number >= n² belongs to the second input.
    gates = []
    indices = {}
    full_outputs = [Counter() for _ in range(n*n)]
    for term_index, (a, b, outer_weights) in enumerate(normalized):
        flip = term_index in transposed
        substitution = []
        for pos in range(2*k*k):
            side, inner_index = divmod(pos, k*k)
            i, j = divmod(inner_index, k)
            if flip:
                side, i, j = 1-side, j, i
            entries = []
            for outer_index, value in enumerate((a, b)[side]):
                if value:
                    row, col = divmod(outer_index, d)
                    index = side*n*n + (row*k+i)*n + col*k+j
                    entries.append((index, value))
            substitution.append(entries)

        def lift(form):
            # Supports of substituted variables in one orientation are disjoint.
            return tuple(sorted((index, c*x) for p, c in enumerate(form) if c
                                for index, x in substitution[p]))

        local = []
        for left, right in inner:
            key = tuple(sorted((lift(left), lift(right))))
            index = indices.get(key)
            if index is None:
                index = len(gates)
                indices[key] = index
                gates.append(key)
            local.append(index)
        for out, row in enumerate(outputs):
            i, j = divmod(out, k)
            if flip:
                i, j = j, i
            for pos, w in enumerate(outer_weights):
                if w:
                    # tr(ABC) puts the output block (r,c) in the slot C[c,r].
                    c, r = divmod(pos, d)
                    target = full_outputs[(r*k+i)*n+c*k+j]
                    for gate, value in row.items():
                        target[local[gate]] += w*value
    return gates, full_outputs, sorted(transposed), len(selected)


def expand_gate(gate, n):
    """A packed index stores an unordered pair of variables including A-A and B-B."""
    radix = 2*n*n
    left, right = gate
    poly = Counter()
    for i, x in left:
        for j, y in right:
            poly[min(i,j)*radix + max(i,j)] += x*y
    return {pair: v for pair, v in poly.items() if v}


def compress_pure(gates, outputs, n):
    """Share a basis of those products whose factors both use just one input."""
    from square_orientation import basis_relations

    def is_pure(gate):
        sides = {i // (n*n) for factor in gate for i, _ in factor}
        return len(sides) == 1

    relations = basis_relations((t, expand_gate(gate, n)) for t, gate in enumerate(gates)
                                if is_pure(gate))
    combined = []
    needed = set()
    for row in outputs:
        new = Counter()
        for t, weight in row.items():
            if t in relations:
                for basis_term, coeff in relations[t].items():
                    new[basis_term] += weight*coeff
            else:
                new[t] += weight
        new = {t: compact(w) for t, w in new.items() if w}
        combined.append(new)
        needed.update(new)
    indices = sorted(needed)
    renumber = {old: new for new, old in enumerate(indices)}
    return [gates[t] for t in indices], [{renumber[t]: w for t, w in row.items()}
                                         for row in combined]


def verify(n, gates, outputs):
    """Expand every final output over Q and compare with ordinary multiplication."""
    if len(outputs) != n*n:
        raise ValueError("incorrect number of circuit outputs")
    # Clear all denominators before the expansion. The accumulated integer
    # coefficients are a common multiple of the original output coefficients.
    scale = 1
    for gate in gates:
        for form in gate:
            for _, coeff in form:
                scale = lcm(scale, coeff.denominator)
    for row in outputs:
        for coeff in row.values():
            scale = lcm(scale, coeff.denominator)
    if scale != 1:
        gates = [tuple(tuple((i, int(scale*c)) for i, c in form) for form in gate)
                 for gate in gates]
        outputs = [{t: int(scale*c) for t, c in row.items()} for row in outputs]
    radix = 2*n*n
    expanded = [list(expand_gate(gate, n).items()) for gate in gates]
    for out, row in enumerate(outputs):
        poly = Counter()
        for index, w in row.items():
            if w:
                for pair, v in expanded[index]:
                    poly[pair] += w*v
        i, j = divmod(out, n)
        wanted = {(i*n+t)*radix + n*n+t*n+j: scale**3 for t in range(n)}
        if {p: c for p,c in poly.items() if c} != wanted:
            raise ValueError(f"incorrect polynomial in output {(i,j)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outer", nargs="?", default=5, type=int, choices=tuple(catalogue.CATALOGUE))
    parser.add_argument("inner", nargs="?", default=5, type=int)
    parser.add_argument("--flips", action="store_true", help="apply the recorded size-5 shears")
    args = parser.parse_args()
    if args.inner < 2:
        parser.error("inner size must be at least two")
    outer = catalogue.load_scheme(args.outer)
    if args.flips:
        if args.outer != 5:
            parser.error("--flips requires an outer size of 5")
        outer = replay_flips(outer, FIVE_FLIPS)
    catalogue.verify(args.outer, outer)
    n = args.outer*args.inner
    gates, outputs, flips, cover = build(outer, args.outer, args.inner)
    verify(n, gates, outputs)
    baseline = len(outer)*len(commutative.scheme(args.inner)[0])
    print(f"{n}x{n}: {len(gates)} distinct scalar products, {baseline-len(gates)} fewer than {baseline}")
    print(f"{cover} shared families, transposed outer terms (zero-based): {flips}")
    print(f"All {n*n} output polynomials verified exactly.")
