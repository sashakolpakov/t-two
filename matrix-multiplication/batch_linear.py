"""Count linear work for centered batches, with a small exact execution.

Use --check-sources to regenerate the Lille and LITA map costs from the
existing pinned generators. The default uses cached integer counts only.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations, permutations
from math import prod

from centered import SUPPORTS, bits, certificate, rank_bound


ROWS = SUPPORTS[24]
# Main aggregate witnesses. Each mask is a bit set of omitted coordinates.
# First pick a pair contained in the omission set, then a common singleton.
COVERS = (
    (147, (384, 20, 129, 24, 33, 5, 258, 136)),
    (195, (5, 96, 72, 160, 192, 136, 17, 6, 18)),
    (71, (66, 257, 36, 18, 20, 10, 72, 320)),
)
# Alternative covers with compatible prefix slices across all three slots.
# In the main aggregate, fix coordinate 2, then coordinate 0. For a
# singleton correction only one prefix coordinate is needed.
SLICED_COVERS = (
    (282, (144, 18, 3, 24, 9, 257, 258, 136, 384)),
    (170, (9, 160, 72, 192, 10, 33, 129, 136, 48, 66)),
    (306, (66, 257, 288, 18, 80, 10, 40, 320, 96, 48, 17)),
)
PREFIX = {0: (2, 0), 1: (3,), 2: (2,), 4: (1,), 8: (0,), 16: (0,), 32: (1,)}
# Per level: bilinear products, complex linear sums, real fixed scales.
LILLE = {4: (48, 504, 196), 8: (336, 12128, 2224)}
LITA = {16: (2228, 26050, 10802), 22: (5130, 55199, 19550),
        32: (14180, 139234, 39890), 34: (16766, 162367, 44822)}


@dataclass(frozen=True)
class Node:
    omit: int
    children: tuple = ()
    leaf: int = -1

    def shape(self, m):
        return tuple(1 if (self.omit >> i) & 1 else m for i in range(9))

    def sums(self):
        """Count ordinary additions by number of free axes."""
        if self.leaf >= 0:
            return Counter()
        counts = Counter({9-self.omit.bit_count(): len(self.children)-1})
        for child in self.children:
            if self.omit & child.omit != self.omit:
                raise ArithmeticError("invalid broadcast")
            counts.update(child.sums())
        return counts


def pair_cover(d, terms, sliced):
    """Smallest cover by pairs containing the required singleton d."""
    options = [d | (1 << j) for j in bits(511 ^ d)
               if not sliced or j not in PREFIX[d]]
    for count in range(1, len(options)+1):
        for pairs in combinations(options, count):
            if all(any(p & v == p for p in pairs) for v in terms.values()):
                return pairs
    raise ArithmeticError("missing pair cover")


def make_tree(slot, d, sliced):
    terms = {i: row[slot] for i, row in enumerate(ROWS) if row[slot] & d == d}
    if not terms:
        raise ArithmeticError("empty aggregate")
    if d.bit_count() == 2:
        return Node(d, tuple(Node(v, leaf=i) for i, v in terms.items()))
    if d:
        labels, pairs = d, pair_cover(d, terms, sliced)
    else:
        labels, pairs = (SLICED_COVERS if sliced else COVERS)[slot]
    groups = defaultdict(list)
    for i, v in terms.items():
        pair = next(p for p in pairs if v & p == p)
        groups[pair].append(Node(v, leaf=i))
    singletons = defaultdict(list)
    for p, children in groups.items():
        if p.bit_count() != 2 or not p & labels:
            raise ArithmeticError("invalid pair")
        label = (p & labels) & -(p & labels)
        singletons[label].append(Node(p, tuple(children)))
    if d:
        return Node(d, tuple(singletons[d]))
    return Node(0, tuple(Node(label, tuple(group)) for label, group in singletons.items()))


def check_prefix(node, indices):
    """Every proper internal table has at most six free axes per slice."""
    for child in node.children:
        active = 3 - child.omit.bit_count()
        if active > len(indices) or any(child.omit >> i & 1 for i in indices[:active]):
            raise ArithmeticError("slicing would repeat or lose a subtotal")
        check_prefix(child, indices)


@cache
def schedule(sliced=False):
    trees = {d: tuple(make_tree(s, d, sliced) for s in range(3)) for d in certificate(24)}
    if sliced:
        for d, forest in trees.items():
            for root in forest:
                check_prefix(root, PREFIX.get(d, ()))
    counts = [sum((forest[s].sums() for forest in trees.values()), Counter()) for s in range(3)]
    profile = tuple(tuple(x[e] for e in (9, 8, 7)) for x in counts)
    expected = (((3, 17, 51), (3, 18, 56), (3, 19, 49)) if sliced else
                ((3, 16, 52), (3, 17, 57), (3, 16, 52)))
    if profile != expected:
        raise ArithmeticError(f"unexpected tree cost {profile}")
    return trees, counts


def batch_cost(t, sliced=False):
    m = t+1
    trees, counts = schedule(sliced)
    r = rank_bound(24, t)
    result = Counter(products=r)
    for name, x in zip(("left", "right", "output"), counts):
        result[name] = sum(value*m**e for e, value in x.items())
    # Transpose W from every root to its leaves and add corresponding
    # leaves across all trees before applying the output decoder.
    result["output"] += r - len(ROWS)*m**6
    result["weights"] = sum(m**6 for d in trees if d for _, _, w in ROWS if w & d == d)
    for i in range(6):
        fibers = len(ROWS)*m**i*t**(5-i)
        result["encode"] += (t + (2*t if i < 3 else t))*fibers
        result["decode"] += (2*t+1)*fibers
    return result


def real_cost(counts):
    return 6*counts["products"] + 2*(sum(counts.values())-counts["products"])


def encode(x, row, slot, t, meter):
    import numpy as np

    u, v, w = row
    labels = bits(v)+bits(w) if slot == 0 else bits(w)+bits(u)
    x = x.reshape((t,)*6)
    for i, label in enumerate(labels):
        total = x.sum(axis=i, keepdims=True)
        if slot == 1 and (w >> label) & 1:
            final = total*Fraction(-1, t+1)
            x = x + final
            meter["encode"] += 2*t*total.size
        else:
            final = -total
            meter["encode"] += t*total.size
        x = np.concatenate((x, final), axis=i)
    return x.transpose(np.argsort(labels)).reshape(
        tuple(t+1 if j in labels else 1 for j in range(9)))


def decode(x, row, t, meter):
    import numpy as np

    u, v, _ = row
    x = x.reshape((t+1,)*6)
    for i in reversed(range(6)):
        total = x.sum(axis=i, keepdims=True)
        x = np.take(x, range(t), axis=i) + total*Fraction(-1, t+1)
        meter["decode"] += (2*t+1)*total.size
    labels = bits(v)+bits(u)
    return x.transpose([sorted(labels).index(i) for i in labels]).reshape(t**3, t**3)


def forward(node, arrays, m, name, meter):
    import numpy as np

    if node.leaf >= 0:
        return arrays[node.leaf]
    pieces = [np.broadcast_to(forward(child, arrays, m, name, meter), node.shape(m))
              for child in node.children]
    acc = pieces[0]
    for piece in pieces[1:]:
        acc = acc + piece
        meter[name] += piece.size
    return acc


def transpose(node, z, weight, leaves, meter):
    if node.leaf >= 0:
        if weight != 1:
            z = z*weight
            meter["weights"] += z.size
        if node.leaf in leaves:
            z = leaves[node.leaf] + z
            meter["output"] += z.size
        leaves[node.leaf] = z
        return
    for child in node.children:
        marginal = z.sum(axis=tuple(bits(child.omit ^ node.omit)), keepdims=True)
        meter["output"] += z.size - marginal.size
        transpose(child, marginal, weight, leaves, meter)


def fixture(sliced=False):
    """Exercise every tree in exact rational arithmetic, including Q and Q^T."""
    import numpy as np

    t = 2
    m = t+1
    meter = Counter()
    rng = np.random.default_rng(6210)
    x, y = rng.integers(-2, 3, (2, len(ROWS), t**3, t**3)).astype(object)
    left = [encode(a, row, 0, t, meter) for a, row in zip(x, ROWS)]
    right = [encode(b, row, 1, t, meter) for b, row in zip(y, ROWS)]
    leaves = {}
    for d, (a, b, c) in schedule(sliced)[0].items():
        z = forward(a, left, m, "left", meter) * forward(b, right, m, "right", meter)
        meter["products"] += z.size
        transpose(c, z, (-m)**d.bit_count(), leaves, meter)
    for i, row in enumerate(ROWS):
        if not np.array_equal(decode(leaves[i], row, t, meter), x[i]@y[i]):
            raise ArithmeticError(f"wrong matrix {i}")
    if meter != batch_cost(t, sliced):
        raise ArithmeticError(f"work mismatch {meter} vs {batch_cost(t, sliced)}")
    print("24 dense 8x8 products match exactly, measured operation counts agree", dict(meter))

def regenerate():
    """Recompute the single-level linear schedules, including transposed maps."""
    import catalogue
    import lita_factored
    import tile_basis

    for n in LILLE:
        terms = catalogue.load_scheme(n)
        if n == 4:
            terms = tile_basis.sparse_outer(terms)
        else:
            terms = [tile_basis.normalize(term) for term in terms]
        catalogue.verify(n, terms)
        entries = sum(tile_basis.support(tuple(zip(*terms))))
        sums = entries - 2*len(terms) - n*n
        scales = sum(tile_basis.nonunits(terms))
        if LILLE[n] != (len(terms), sums, scales):
            raise ArithmeticError(f"changed Lille counts for {n}")
        print(f"Lille {n} verified", LILLE[n], flush=True)

    gen = lita_factored._generator(None)
    for n in LITA:
        lift, adjust, u, v, w = lita_factored._factor(gen, n)
        maps = (lift, adjust, u, lift, adjust, v, w, adjust, lift)
        sums = scales = 0
        for i, rows in enumerate(maps):
            entries = sum(len(row.numerators) for row in rows)
            if i < 6:
                outputs = sum(bool(row.numerators) for row in rows)
            else:
                outputs = len({col for row in rows for col in row.numerators})
            sums += entries - outputs
            scales += sum(abs(x) != row.denominator for row in rows
                          for x in row.numerators.values())
        if LITA[n] != (len(u), sums, scales):
            raise ArithmeticError(f"changed LITA counts for {n}")
        print(f"LITA {n} map costs verified", LITA[n], flush=True)


def lita_cost(order, free_scales=False):
    ranks = [LITA[n][0] for n in order]
    cost = 6*prod(ranks)
    for i, n in enumerate(order):
        _, sums, scales = LITA[n]
        copies = prod(ranks[:i])*prod(order[i+1:])**2
        cost += 2*copies*(sums + (0 if free_scales else scales))
    return cost


def compare(sliced=False):
    t = 16
    batch = batch_cost(t, sliced)
    print(f"t = {t}, per batch", dict(batch), "real operations", real_cost(batch))
    for b, orders in ((4, [(16, 32, 32), (22, 22, 34)]), (8, [(32, 32, 32)])):
        rank, sums, scales = LILLE[b]
        batches, remainder = divmod(rank, len(ROWS))
        if remainder:
            raise ArithmeticError("incomplete batch")
        outer = 2*t**6*(sums+scales)
        work = batches*real_cost(batch)+outer
        print(f"n = {b*t**3}, products {batches*batch['products']}, "
              f"outer real cost {outer}, total {work}")
        for levels in orders:
            best, order = min((lita_cost(o), o) for o in permutations(levels))
            floor = min(lita_cost(o, True) for o in permutations(levels))
            if work >= floor:
                raise ArithmeticError("failed arithmetic comparison")
            print(f"  best order {order}, real cost {best}, free scales {floor}, "
                  f"saved {1-work/best:.4%} and {1-work/floor:.4%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-sources", action="store_true",
                        help="also recompute outer and reference costs online")
    if parser.parse_args().check_sources:
        regenerate()
    for option in (False, True):
        print("prefix-compatible covers" if option else "smaller arithmetic count")
        fixture(option)
        compare(option)
