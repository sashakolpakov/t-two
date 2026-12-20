"""Prune the four shared block transforms in each unshifted cycle slot.

Each block is read in both orientations. Take the union of all its reads
at retained points, then trace the four axes backwards. Three symbols
per axis suffice: a sum, an exceptional copy and z=t-1 ordinary copies.
The sum needs both types of digit and costs z additions. The other axes
contribute z choices per ordinary symbol. The required sum coefficients
per block are (2,20,17,4) instead of (15,28,18,4) in ascending powers of z.
This saves z*(13+8z+z²) additions on each of four blocks. The transpose
adjustment is unchanged, as are the live points and all star addresses.

The same support works for unshifted odd grids if scales are accounted
for separately. Zero filling a cut preserves this upper bound whenever
the original charge includes the full transforms. No translated sections
are used here. Run python3 -B -S cycle_prune.py for the exact checks.
"""
from functools import cache
from itertools import product

from cycle_eight import AXES, CODES, ORDER, SLOTS, block
from paired_six import along
from weighted_sections import kernels


PASSES = ((1, 2, 0, 3), (1, 2, 0, 3), (0, 3, 1, 2))


def addition_discount(t):
    """Addition savings per slot for either parity, before any scales."""
    if t < 2:
        raise ValueError("need at least one ordinary symbol")
    z = t-1
    return (4*z*(13+8*z+z*z),)*3


def discount(t):
    """Three scalar reductions for the full even cycle."""
    if t % 2:
        raise ValueError("expected an even digit length")
    return addition_discount(t)


def reads(t):
    """Actual projected addresses. At t=2, symbol 3 represents all ordinary digits."""
    result = {(s, block(c, s)): set() for s in SLOTS for c in CODES}
    for point in product(range(t+2), repeat=6):
        live = [[c for c in CODES if all(point[j] != s for j in AXES[c][s])]
                for s in SLOTS]
        if all(live):
            for s in SLOTS:
                for c in live[s]:
                    result[s, block(c, s)].add(tuple(point[j] for j in AXES[c][s]))
    return result


def coefficients(s, needed):
    """One required sum per fibre. Its physical sum symbol is the other active slot."""
    counts = [0]*4
    for axis in reversed(PASSES[s]):
        omitted = ORDER[s][axis//2]
        partner = 3-s-omitted
        previous = set()
        for key in needed:
            if key[axis] == partner:
                counts[key.count(3)] += 1
                for digit in (omitted, 3):
                    previous.add(key[:axis]+(digit,)+key[axis+1:])
            else:
                previous.add(key)
        needed = previous
    return tuple(counts)


def literal(t, s, needed):
    """Check every coefficient at once using unique balanced ternary digits.

    A row of the full even transform has entries in {-1,0,1}. A pruned
    output also has at most one path from each input, since each axis is
    processed once. Compare different pass orders, counting only live sums.
    """
    side = t+2
    _, _, bank = kernels(t, unit=True)
    partners = [3-s-ORDER[s][i//2] for i in range(4)]
    maps = [bank[min(s, h), max(s, h), s] for h in partners]
    raw = [3**i for i in range(t**4)]
    full = raw
    dims = [t]*4
    for i, matrix in enumerate(maps):
        full = along(full, i, matrix, dims)

    sums = 0

    @cache
    def evaluate(depth, key):
        nonlocal sums
        if not depth:
            i, j, k, l = key
            return raw[((i*t+j)*t+k)*t+l]
        axis = PASSES[s][depth-1]
        if key[axis] == partners[axis]:
            sums += 1
        row = maps[axis][key[axis]]
        return sum(v*evaluate(depth-1, key[:axis]+(i,)+key[axis+1:])
                   for i, v in enumerate(row) if v)

    for key in needed:
        i, j, k, l = key
        if evaluate(4, key) != full[((i*side+j)*side+k)*side+l]:
            raise ArithmeticError("different transformed row")
    evaluate.cache_clear()
    if 4*(t-1)*((t+1)**4-t**4-sums) != discount(t)[s]:
        raise ArithmeticError("wrong literal savings")


def verify():
    for (s, c), needed in reads(2).items():
        all_keys = set(product((h for h in range(4) if h != s), repeat=4))
        if (coefficients(s, all_keys) != (15, 28, 18, 4) or
                coefficients(s, needed) != (2, 20, 17, 4)):
            raise ArithmeticError(("wrong address polynomial", s, c))
    for t in (2, 4):
        for (s, _), needed in reads(t).items():
            literal(t, s, needed)
        print("verified all twelve transforms at", t, "discount", discount(t))


if __name__ == "__main__":
    verify()
