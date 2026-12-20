"""Verify the projected fibre counts with literal addresses on small grids."""
from functools import cache
from itertools import permutations, product
from math import comb

from centered import bits
from eisenstein_square import progression
from live_fibres import (FULL, GRIDS, ROWS, chain, compact, correction_count, plan,
                         polynomials, revised, savings, terminal, transitions, value)
from projected_grid import verify_support
from section_total import batch_counts
from weighted_sections import check_support, kernels


@cache
def supports(p, t):
    """Build nonzero coefficient positions from the original one-axis maps."""
    if p not in GRIDS:
        _, _, bank = kernels(t, unit=t % 2 == 0)
    else:
        centers = GRIDS[p][2]
    out = {}
    for r, row in enumerate(ROWS[p]):
        for j in range(9):
            active = [u for u in range(3) if not (row[u] >> j & 1)]
            for s in active:
                if p in GRIDS:
                    center = next(u for u in active if centers[u] >> j & 1)
                    partner = next(u for u in active if u != center)
                    root = [u for u in range(3) if u != center].index(partner)
                    axis = [(k,) for k in range(t)]
                    axis.insert(root, tuple(range(t)) if s == center else ())
                else:
                    axis = [tuple(k for k, x in enumerate(v) if x)
                            for v in bank[(*active, s)]]
                out[r, s, j] = tuple(axis)
    return out


def literal(p, t, r, s, hist, order):
    """Enumerate projected addresses, then reverse the exact wire dependencies."""
    ops = supports(p, t)
    row = ROWS[p][r]
    labels = bits(FULL ^ row[s])
    # All omitted labels can be filled with the last (ordinary) point.
    # At each active label compute which rows survive in each slot.
    universe = (1 << p)-1
    valid = {}
    positions = []
    for j in labels:
        alphabet = [i for i, support in enumerate(ops[r,s,j]) if support]
        positions.append(alphabet)
        for i in alphabet:
            valid[j, i] = tuple(sum(1 << h for h, candidate in enumerate(ROWS[p])
                                    if candidate[a] >> j & 1 or ops[h,a,j][i])
                                for a in range(3))
    need = set()
    for address in product(*positions):
        a = b = c = universe
        for j, i in zip(labels, address):
            left, right, test = valid[j, i]
            a &= left
            b &= right
            c &= test
        if a and b and c:
            need.add(address)
    mask, live = terminal(p, row, s)
    if len(need) != sum((t-1)**(6-(x | y).bit_count()) for x, y in live):
        raise ArithmeticError("different number of live addresses")
    for j in reversed(order):
        axis = labels.index(j)
        incoming = set()
        count = 0
        for address in need:
            inputs = ops[r,s,j][address[axis]]
            count += len(inputs) > 1
            for k in inputs:
                incoming.add(address[:axis]+(k,)+address[axis+1:])
        if count != value(hist[mask, j], t):
            raise ArithmeticError(f"incorrect fibre count at {(p,t,r,s,j)}")
        mask ^= 1 << j
        need = incoming
    if len(need) != t**6:
        raise ArithmeticError("missing input")


def optimal(axes, hist, order):
    """Check every other order by expanding differences in powers of t-5."""
    base = chain(hist, order)
    best4, order4 = plan(axes, hist, 4)
    if best4 != value(chain(hist, order4), 4):
        raise ArithmeticError("order at four")
    checked = 0
    for perm in permutations(bits(axes)):
        checked += 1
        poly = chain(hist, perm)
        if value(poly, 4) < best4:
            raise ArithmeticError("better order at four")
        delta = [b-a for a, b in zip(base, poly, strict=True)]
        if min(delta) >= 0:
            continue
        # t-1=(t-5)+4. All binomial coefficients here are integers.
        for k in range(6):
            if sum(comb(i, k)*4**(i-k)*delta[i] for i in range(k, 6)) < 0:
                raise ArithmeticError("order certificate")
    return checked, value(base, 4)-best4


def verify(p):
    if p in GRIDS:
        verify_support(p)
    else:
        check_support(p)
    checked = 0
    extra = [0]*3
    for s in range(3):
        for r, row in enumerate(ROWS[p]):
            axes, hist = transitions(p, row, s)
            _, order = plan(axes, hist, 8)
            count, gain = optimal(axes, hist, order)
            checked += count
            extra[s] += gain
            for t in (2, 3):
                literal(p, t, r, s, hist, order)
        if savings(p, 4)[s] <= 0 or (
                value(polynomials(p)[s], 4)-value(polynomials(p, 4)[s], 4) != extra[s]):
            raise ArithmeticError("wrong charge at four")
        progression(5, 1, lambda t: savings(p, t)[s]-1)
    for j in range(1, 4):
        if revised(p, 4)[j] < 0:
            raise ArithmeticError("negative map charge")
        for start in (5, 6):
            progression(start, 2, lambda t: revised(p, t)[j])
    print(p, checked, "orders, fewer sums at four", extra, flush=True)
    print(p, "all leaf and slot checks passed at lengths 2 and 3", polynomials(p), flush=True)


if __name__ == "__main__":
    for p in (12, 14, 23, 24):
        verify(p)
    if correction_count() != 26:
        raise ArithmeticError("grouping of centered corrections")
    for start in (4, 5):
        progression(start, 2, lambda t: compact("centered", t)[2])
        progression(start, 2, lambda t:
                    batch_counts("centered", t)[2]-compact("centered", t)[2]-1)
    print("Centered corrections save 26 scales per extended array entry")
