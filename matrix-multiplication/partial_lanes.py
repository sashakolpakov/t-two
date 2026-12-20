"""Sparse final contracted coordinate for a 14-row grid, and an even cycle cut.

For a proof and the accounting conventions see cycle-savings.md.
"""
from collections import Counter
from functools import cache
from itertools import product

from cycle_eight import AXES, CODES, SLOTS, cost
from projected_grid import GRIDS, verify_support
from sparse_grid import rank_bound

ROWS, _, CENTERS = GRIDS[14]
HITS = (0, 3, 4)
PICK = tuple(next(j for j in HITS if row[2] >> j & 1) for row in ROWS)


@cache
def polynomial():
    """Number of last-coordinate products in powers of (t-1), m and (t-1-m)."""
    all_rows = (1 << 14)-1
    events = []
    for j in range(9):
        selected = sum(1 << i for i,h in enumerate(PICK) if h == j)
        # A transition holds the three surviving masks and a multiplicity variable.
        choices = []
        for slot in SLOTS:
            if CENTERS[slot] >> j & 1:
                continue
            live = [all_rows]*3
            live[slot] = sum(1 << i for i,row in enumerate(ROWS) if row[slot] >> j & 1)
            if slot == 2:
                # The other exceptional digit is outside the selected ordinary subset.
                live[0] &= ~selected
                live[1] &= ~selected
            choices.append((*live, 0))
        if selected:
            choices.append((all_rows, all_rows, all_rows, 1))
            choices.append((all_rows ^ selected, all_rows ^ selected, all_rows, 2))
        else:
            choices.append((all_rows, all_rows, all_rows, 3))
        events.append(choices)

    coeff = Counter()
    def visit(j, x, y, z, a, b, c):
        if not x or not y or not z:
            return
        if j == 9:
            coeff[a,b,c] += 1
            return
        for u,v,w,k in events[j]:
            visit(j+1, x&u, y&v, z&w, a+(k == 3), b+(k == 1), c+(k == 2))
    visit(0, all_rows, all_rows, all_rows, 0, 0, 0)
    return coeff


@cache
def retained(t, m):
    if (t,m) == (8, "208"):
        # The compressed support count is certified independently by literal().
        return 275436236
    if not 0 < m < t:
        raise ValueError("need between one and t-1 ordinary digits")
    return sum(v*(t-1)**a*m**b*(t-1-m)**c for (a,b,c),v in polynomial().items())


def partial_point(t, m, j, i, h, mode):
    """Price all point products with the last inner coordinate only where live."""
    if h < 2:
        raise ValueError("need a full inner coordinate")
    def direct(k):
        real = (2*k-1)*i*i
        if not mode:
            return real
        return 3*real+2*i*k+(3 if mode == 1 else 2)*i*i
    live = retained(t,m)
    return 7**j*(live*direct(h)+(rank_bound(14,t)-live)*direct(h-1))


@cache
def cut(t, a, b):
    """Delete disjoint ordinary X by Y pairs on an even cycle.

    Returns the remaining side, point count, input charges and output charge.
    Charge all stems. Save only on all-ordinary stars and three dead point sets.
    """
    if t%2 or min(a,b) < 1 or a+b > t-1:
        raise ValueError("need disjoint nonempty ordinary subsets and even t")
    r, l, _, z = cost(t)
    d, u = a*b, t-1
    q = 2*(t*t-d)
    lost = 3*d*d*((t+2)**2-3)
    save = 6*(2*d*u**3-d*d*u)
    return q, r-lost, l-save, l-save, z-save-lost+4*t**4-q*q


def last(t, residual):
    """Count one extra strip of width two at t=8 when the capacity suffices."""
    if t == 8 and 192 < residual <= 208:
        return "208"
    return (residual-1)//(t*t)+1


def literal(t, m):
    """Rebuild the active slot masks from each row's actual digit columns."""
    split = m == "208"
    pieces = 2 if split else 1
    full = (1 << (pieces*len(ROWS)))-1
    transitions = []
    for j in range(9):
        center = next(s for s in SLOTS if CENTERS[s] >> j & 1)
        partners = [s for s in SLOTS if s != center]
        columns = [[0]*(t+1) for _ in SLOTS]
        for i, row in enumerate(ROWS):
            omitted = next(s for s in SLOTS if row[s] >> j & 1)
            partner = next(s for s in partners if s != omitted)
            root = partners.index(partner)
            for piece in range(pieces):
                flag = 1 << (pieces*i+piece)
                allowed = range(t+1)
                if j == PICK[i]:
                    if split:
                        allowed = (5,) if piece else range(2,5)
                    else:
                        allowed = range(2,m+2)
                elif piece and j == next(h for h in range(9) if h != PICK[i] and row[2] >> h & 1):
                    allowed = (2,3)
                for x in range(t+1):
                    columns[omitted][x] |= flag
                    if x == root or x not in allowed:
                        continue
                    columns[center][root] |= flag
                    columns[center][x] |= flag
                    columns[partner][x] |= flag
        transitions.append(Counter(zip(*columns, strict=True)))
    current = Counter({(full, full, full): 1})
    for step in transitions:
        nxt = Counter()
        for (a,b,c), count in current.items():
            for (i,j,k), mult in step.items():
                if a&i and b&j and c&k:
                    nxt[a&i, b&j, c&k] += count*mult
        current = nxt
    return sum(current.values())


def check_cut():
    # For each slot and every live leaf, one ordered active pair runs from
    # the next label group to the preceding group.
    for s in SLOTS:
        for c in CODES:
            if not any((x//2, y//2) == ((s+1)%3,(s+2)%3)
                       for x,y in (AXES[c][s][:2], AXES[c][s][2:])):
                raise ArithmeticError("missing directed pair")
    for t in (4, 6):
        a, b = 1, 2
        x, y = {3}, {4, 5}
        dead = 0
        for pt in product(range(t+2), repeat=6):
            events = [s for s in SLOTS if all(pt[2*((s+1)%3)+u] in x and
                     pt[2*((s+2)%3)+u] in y for u in (0,1))]
            if not events:
                continue
            if len(events) > 1:
                raise ArithmeticError("overlapping events")
            if all(any(all(pt[j] != s for j in AXES[c][s]) for c in CODES) for s in SLOTS):
                dead += 1
        if dead != cost(t)[0]-cut(t,a,b)[1]:
            raise ArithmeticError("lost product count")
    print("directed pairs and dead events verified")


def check():
    verify_support(14)
    check_cut()
    for t in (3, 5, 8):
        for m in range(1,t):
            if literal(t,m) != retained(t,m):
                raise ArithmeticError((t,m))
    if (retained(8,2), retained(8,3)) != (194433317,257951077):
        raise ArithmeticError("last-coordinate count")
    if literal(8,"208") != retained(8,"208"):
        raise ArithmeticError("two strips")
    print("literal support matches 13 single strips and the double strip",
          retained(8,2), retained(8,3), retained(8,"208"))


if __name__ == "__main__":
    check()
