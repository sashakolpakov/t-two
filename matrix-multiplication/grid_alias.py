"""Reuse projected and centered grid wires, before any binary transport.

discount(p,t,a) returns three reductions from the scalar map charges in
marked_grid or live_fibres.compact. The product count stays unchanged.
With three aligned projected grids, also subtract shared_copies(p,q)
from the R additions that form the third left point array.
"""
from collections import Counter
from functools import cache
from itertools import permutations, product
from math import prod

from batch_linear import schedule
from centered import bits
from live_fibres import savings, terminal, undo
from marked_grid import hybrid_pairs, pairs
from projected_grid import GRIDS, verify_support


def shared_copies(p, q):
    """The third left array has p*q² plain copies at distinct live points.

    In row i assign all O_0 coordinates to the point excluding slot 0.
    This isolates i. On O_1 and O_2 take the actual copy points of any
    two admitted index words. Exceptional copies exclude only the omitted
    slot. Both partners therefore see exactly the same three admitted
    words, the word on O_0 being all exceptional. This uses the third
    input array that is already charged by the outer map.
    """
    if p not in GRIDS or q < 1:
        raise ValueError("expected a square projected grid")
    return p*q*q


def trace(need, order):
    """Count additions by the positions fixed outside the ordinary choices.

    Every live fibre has its exceptional digit as a free initial summand.
    Count one addition per admitted ordinary digit, including on the axis
    being summed now. Earlier sum points can take an exceptional digit to
    witness support. Replacing a digit by that digit cannot create a cut.
    """
    terms = Counter()
    for j in reversed(order):
        bit = 1 << j
        for sums, exceptional in need:
            if bit & sums:
                terms[(sums ^ bit) | exceptional] += 1
        need = undo(need, bit)
    return terms


@cache
def profile(p, hybrid):
    """Choose a separate axis order at t=8 for each fixed partner pattern."""
    rows = GRIDS[p][0]
    selected = hybrid_pairs() if hybrid else pairs(p)
    result = []
    for s in range(3):
        counts = Counter()
        for row, cut in zip(rows, selected, strict=True):
            axes, live = terminal(p, row, s)
            partners = 511 ^ row[s] ^ axes
            slices = {}
            for x, y in live:
                slices.setdefault(y & partners, set()).add((x, y))
            if len(slices) != 8:
                raise ArithmeticError("missing partner pattern")
            for need in slices.values():
                choices = (trace(need, order) for order in permutations(bits(axes)))
                terms = min(choices, key=lambda c: sum(
                    n*7**(6-mask.bit_count()) for mask, n in c.items()))
                for mask, count in terms.items():
                    # Each group contributes an independent index word.
                    key = tuple((h, 3-(mask & row[h]).bit_count(), not mask & cut[h])
                                for h in range(3) if h != s)
                    counts[key] += count
        result.append(counts)
    return result


def words(z, a, h, free, pair):
    """Admitted choices among z ordinary values, with other digits exceptional."""
    count = z**free
    if not pair:
        return count
    if a == "inner":
        a = 2 if h == 2 else 1
    if a == "hybrid":
        return count-(3*z if free == 3 else 1)
    if a < 0:
        return count-((-2*a-1)*z if free == 3 else 0)
    return count-a*a*z**(free-2)


def margins(p, t, a):
    """Return one polynomial difference per old option and slot."""
    z = t-1
    full = p*z*t**3*((t+1)**3-t**3)
    old = [full-cost for cost in savings(p, t)]
    new = [sum(n*prod(words(z, a, *group) for group in key)
               for key, n in counts.items()) for counts in profile(p, a == "hybrid")]
    gain = [x-y for x, y in zip(old, new, strict=True)]
    if isinstance(a, int) and a > 0:
        q = t**3-t*a*a
        restricted = p*q*(z*((t+1)**3-t**3)-(3*t+1)*a*a)
        gain.extend(restricted-y for y in new)
    return gain


@cache
def repeated_pairs():
    """Share a centered pair sum across correction trees of the same type."""
    values = []
    for slot in range(3):
        seen = set()
        count = 0

        def visit(node, degree):
            nonlocal count
            if node.leaf >= 0:
                return
            if node.omit.bit_count() == 2:
                leaves = frozenset(child.leaf for child in node.children)
                if -1 in leaves or len(leaves) != len(node.children):
                    raise ArithmeticError("expected distinct singleton children")
                key = node.omit, leaves, degree
                if key in seen:
                    count += len(leaves)-1
                seen.add(key)
            else:
                for child in node.children:
                    visit(child, degree)

        for deletion, forest in schedule()[0].items():
            # The output test pre-scales once per leaf and positive degree,
            # preserving compact()'s grouped scaling charge on transposition.
            visit(forest[slot], deletion.bit_count() if slot == 2 else 0)
        values.append(count)
    return tuple(values)


@cache
def discount(p, t, a=0):
    """Scalar reductions (left, right, transposed test) for cycle_prices."""
    if p == "centered" and a == 0 and t >= 2:
        m = t+1
        # P appends a negative sum in t-1 additions, with a free sign.
        fibres = [24*m**i*t**(5-i) for i in range(6)]
        gain = sum(fibres), sum(fibres[3:]), 0
        return tuple(x+y*m**7 for x, y in zip(gain, repeated_pairs(), strict=True))
    tags = ("inner", "hybrid") if p == 14 else ("inner",)
    if p not in GRIDS or t < 4 or not (a in tags or isinstance(a, int) and -2 <= a <= t-2):
        raise ValueError("unsupported projected grid")
    gain = margins(p, t, a)
    # The hybrid charge sorts the old forward maps before transposition.
    if a == "hybrid":
        return (max(0, min(gain)),)*3
    return tuple(max(0, min(gain[s::3])) for s in range(3))


def check_words(a):
    """Independently enumerate all triples at t=4. Zero denotes exceptional."""
    def allowed(h, digits):
        i, j, k = digits
        if not i or not j:
            return True
        if a == "inner":
            return max(i, j) > (2 if h == 2 else 1)
        if a == "hybrid":
            return (i, j) != (1, 1) and not (k and (i, j) in ((1, 2), (2, 1)))
        if a < 0:
            return not (k and min(i, j) == 1 and max(i, j) <= -a)
        return max(i, j) > a

    for h in range(3):
        counts = Counter()
        for x in product(range(4), repeat=3):
            if allowed(h, x):
                counts[tuple(bool(j) for j in x)] += 1
                for j in range(3):
                    if not allowed(h, x[:j]+(0,)+x[j+1:]):
                        raise ArithmeticError("exceptional digit lost support")
        for key in product((False, True), repeat=3):
            if counts[key] != words(3, a, h, sum(key), all(key[:2])):
                raise ArithmeticError("wrong ordinary multiplicity")


def verify():
    if repeated_pairs() != (14, 14, 4):
        raise ArithmeticError("centered correction sharing")
    for a in (0, 1, 2, -1, -2, "inner", "hybrid"):
        check_words(a)
    for p in GRIDS:
        verify_support(p)
        rows, _, centers = GRIDS[p]
        for i, row in enumerate(rows):
            if [j for j, v in enumerate(rows) if not row[0] & ~v[0]] != [i]:
                raise ArithmeticError("copy does not isolate its row")
            for slot, omit in enumerate(row):
                if omit & centers[slot]:
                    raise ArithmeticError("missing exceptional copy")
        # All orders were fixed at eight. Each margin has degree at most
        # six in t, including both separate old options for square cuts.
        # Positive value and nonnegative forward differences at six imply
        # strict improvement at every integer t >= 6 by Newton expansion.
        tags = (0, 1, 2, 3, -1, -2, "inner") + (("hybrid",) if p == 14 else ())
        for a in tags:
            for margin in zip(*(margins(p, t, a) for t in range(6, 13)), strict=True):
                if margin[0] <= 0:
                    raise ArithmeticError("no gain at six")
                while len(margin) > 1:
                    margin = [v-u for u, v in zip(margin, margin[1:])]
                    if margin[0] < 0:
                        raise ArithmeticError("negative Newton coefficient")
        for t in range(4, 43):
            z = t-1
            expected = ((2*z*z+14*z**3+10*z**4,)*3 if p == 12 else
                        tuple(c*(z**3+z**4) for c in (8, 10, 10)))
            if discount(p, t) != expected:
                raise ArithmeticError("unmarked polynomial")
            tags = (0, -1, -2, "inner", *range(1, min(t-2, 3)+1))
            for a in tags + (("hybrid",) if p == 14 else ()):
                if min(discount(p, t, a)) <= 0:
                    raise ArithmeticError((p, t, a, "missing strict improvement"))
        print(p, "t=8", discount(p, 8), "copies", shared_copies(p, 8**3))
    print("centered t=8", discount("centered", 8))


if __name__ == "__main__":
    verify()
