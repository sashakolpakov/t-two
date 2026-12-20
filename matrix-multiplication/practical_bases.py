"""One-level (bilinear products, linear sums, fixed scales) for square schemes.

These are counts for concrete linear maps, with the conventions of
batch_linear.py. Signs, copies and zero outputs are free. Each nonempty
row with k nonzeros costs k-1 sums and one scale per nonunit magnitude.
The third trace factor is applied transposed. Costs are neither minima
over all circuits nor timing estimates.

Run python3 practical_bases.py --verify to regenerate all counts from
the hash-pinned sources in catalogue.py and lita_factored.py. Add
--expand to also check the expensive exact composition of each factored
LITA row against its unfactored counterpart. Positional sizes restrict
the check, e.g. python3 practical_bases.py --verify --expand 4 10.
Importing the constants or printing the table needs no downloads.
"""

import argparse
from functools import lru_cache
from math import comb


# Lille 4 uses the compatible basis change of tile_basis.sparse_outer.
# Sizes 5 through 8 use only the termwise scaling of tile_basis.normalize.
LILLE = {
    4: (48, 504, 196),
    5: (93, 1031, 18),
    6: (153, 2261, 29),
    7: (249, 3423, 313),
    8: (336, 12128, 2224),
}


def lita_counts(n):
    """Closed forms for the finite range verified by the regeneration."""
    if n not in range(10, 65, 2):
        raise ValueError("expected an even LITA size from 10 to 64")
    d = n // 2
    return ((8*d**3 + 36*d**2 + 34*d + 12) // 3,
            (56*d**3 + 699*d**2 + 580*d + 102) // 3,
            144*d**2 + 180*d + 146)


LITA = {n: lita_counts(n) for n in range(10, 65, 2)}


def _stages(d):
    """Derive the polynomials by counting the six parts of the sparse maps.

    Each triple gives (rows, nonzeros, nonunits) for one shared map, or
    (products, nonzeros, nonunits) across all three terminal factors.
    Write Y for the adjusted entries and s=d for the closing index.

    L includes 4d²-d-1 interior signed entries, 8d borders of length 2d
    and three corners of length 4d². The 3d+4 correction rows g, rho and
    both column families contribute 8d²+14d+3 entries, 8d²+10d+4 nonunits.
    S stores g and four families of weighted sums, of lengths 2d+3, 2d+3,
    2d+2 and d+2 at each index. They contribute 10 nonunits per index.
    The remaining rows have lengths 3,3,2,2 by block. Omit the ordinary
    diagonals in blocks 0,2,3 and (s,s), (0,1) in block 1. In place of
    Y1[0,1] the short formulas use g-Y2[1,0].

    Each unordered triangle contributes 16 products with 9 entries each.
    Triangles through s cost 48 scales each before the substitution,
    which adds 6 entries per third vertex and 2 scales overall. Ordinary
    directed edges cost (12,114,12) except (0,1) and (1,0), which cost
    (6,54,12) and (12,102,18). Each of d boundary edges uses the same
    26-product pattern. The center occurs once. The code below checks
    every stage for every requested d, including rational unit tests
    for the boundary and center. At d=4 some weights change unit status.
    """
    u = d*(d-1)
    triangles = 16*comb(d+1, 3)
    return {
        "lift": (4*d*d + 10*d + 6, 40*d*d + 13*d + 2, 36*d*d + 10*d + 4),
        "adjust": (4*d*d + 9*d + 7, 17*d*d + 30*d + 15, 10*d + 10),
        "triangles": (triangles, 9*triangles + 6*(d-1), 24*u + 2),
        "ordinary_edges": (12*u - 6, 114*u - 72, 12*u + 6),
        "boundary_edges": (26*d, 276*d, 156*d),
        "center": (10, 108, 96),
    }


def _totals(n, stages):
    # The schedule is L,S,U and L,S,V followed by W^T,S^T,L^T.
    # Each shared stage occurs three times. There are two rank-length
    # outputs, three L-length outputs, three S-length outputs, and n².
    rank = entries = scales = outputs = 0
    for name, (count, nnz, nu) in stages.items():
        shared = name in ("lift", "adjust")
        copies = 3 if shared else 1
        entries += copies*nnz
        scales += copies*nu
        if shared:
            outputs += 3*count
        else:
            rank += count
    return rank, entries - outputs - 2*rank - n*n, scales


def _short_maps(gen, n):
    """The cuts of lita_factored._factor, without expanding the short rows."""
    form = gen._Form
    original, lift, proxy = (gen._Lift(n) for _ in range(3))
    first, second = [], []

    def save(rows, f):
        rows.append(f)
        return form({len(rows)-1: 1})

    @lru_cache(maxsize=None)
    def signed(block, i, j):
        return save(first, original.signed_entry(block, i, j))

    lift._adjusted.clear()
    lift.signed_entry = signed
    lift.rho = [save(first, f) for f in original.rho]
    lift.column0 = [save(first, f) for f in original.column0]
    lift.column1 = [save(first, f) for f in original.column1]
    lift.g = save(first, original.g)
    proxy.g = save(second, lift.g)
    indices = range(lift.D + 1)
    for block in (0, 3):
        for i in indices:
            row = form.sum(lift.weight(k)*lift.entry(block, i, k) for k in indices)
            col = form.sum(lift.weight(k)*lift.entry(block, k, i) for k in indices)
            proxy.rows[block][i] = save(second, row)
            proxy.columns[block][i] = save(second, col)

    @lru_cache(maxsize=None)
    def adjusted(block, i, j):
        if (block, i, j) == (1, 0, 1):
            return proxy.g - adjusted(2, 1, 0)
        return save(second, lift.entry(block, i, j))

    proxy.entry = adjusted
    return first, second, proxy


def _measure(groups, used):
    """Stream groups of one shared row or three product rows."""
    count = entries = nonunits = 0
    for group in groups:
        count += 1
        for f in group:
            if not f.numerators:
                raise ArithmeticError("empty row")
            entries += len(f.numerators)
            nonunits += sum(abs(x) != f.denominator for x in f.numerators.values())
        used.update(group[-1].numerators)
    return count, entries, nonunits


def regenerate_lita(gen, n, expand=False):
    """Check stage counts and the actual output support of each transpose."""
    expected = _stages(n//2)
    first, second, proxy = _short_maps(gen, n)
    used = set()
    stages = {}
    for name in ("triangles", "ordinary_edges", "boundary_edges", "center"):
        stages[name] = _measure(getattr(gen, "_" + name)(proxy), used)
    if used != set(range(len(second))):
        raise ArithmeticError(f"LITA {n} W transpose support")
    for name, rows, size in (("adjust", second, len(first)), ("lift", first, n*n)):
        used.clear()
        stages[name] = _measure(((row,) for row in rows), used)
        if used != set(range(size)):
            raise ArithmeticError(f"LITA {n} {name} transpose support")
    if stages != expected:
        raise ArithmeticError(f"LITA {n} stage counts {stages} != {expected}")
    result = _totals(n, stages)
    if result[0] != gen.lita_rank(n):
        raise ArithmeticError(f"LITA {n} product count")
    if expand:
        import lita_factored
        first, second, u, v, w = lita_factored._factor(gen, n)
        sums = scales = 0
        for j, rows in enumerate((first, second, u, first, second, v, w, second, first)):
            used.clear()
            count, entries, nu = _measure(((row,) for row in rows), used)
            sums += entries - (count if j < 6 else len(used))
            scales += nu
        if result != (len(u), sums, scales):
            raise ArithmeticError(f"LITA {n} expanded factor counts disagree")
    return result


def regenerate_lille(n):
    import catalogue
    import tile_basis
    terms = catalogue.load_scheme(n)
    terms = (tile_basis.sparse_outer(terms) if n == 4
             else [tile_basis.normalize(t) for t in terms])
    catalogue.verify(n, terms)
    entries = sum(tile_basis.support(tuple(zip(*terms))))
    return len(terms), entries - 2*len(terms) - n*n, sum(tile_basis.nonunits(terms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="*", help="defaults to every base")
    parser.add_argument("--verify", action="store_true", help="regenerate from pinned data")
    parser.add_argument("--expand", action="store_true", help="verify LITA composition too")
    parser.add_argument("--lita-source", help="local copy of the pinned scripts/lita.py")
    args = parser.parse_args()
    gen = None
    for n in args.sizes or [*LILLE, *LITA]:
        if n not in LILLE and n not in LITA:
            parser.error(f"unsupported base {n}")
        family, counts = ("Lille", LILLE[n]) if n in LILLE else ("LITA", LITA[n])
        if n in LITA and counts != _totals(n, _stages(n//2)):
            raise ArithmeticError(f"LITA {n} polynomial disagreement")
        if args.verify or args.expand:
            if n in LILLE:
                measured = regenerate_lille(n)
            else:
                if gen is None:
                    import lita_factored
                    gen = lita_factored._generator(args.lita_source)
                measured = regenerate_lita(gen, n, args.expand)
            if counts != measured:
                raise ArithmeticError(f"{family} {n} counts {measured} != {counts}")
        print(family, n, *counts, flush=True)


if __name__ == "__main__":
    main()
