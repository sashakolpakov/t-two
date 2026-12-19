"""Search exact common-factor reductions before and after a single elementary flip."""

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import permutations

from catalogue import load_scheme, verify


@lru_cache(maxsize=None)
def projective(vector):
    """Return the representative with first nonzero entry 1, and its scale."""
    scale = next((v for v in vector if v), 0)
    if not scale:
        return vector, 0
    return tuple(Fraction(v, scale) for v in vector), scale


def put_slots(slot, common, left, right):
    ordered = (common, left, right)
    return ordered[-slot:] + ordered[:-slot]


def group_terms(terms, slot):
    groups = defaultdict(list)
    for i, term in enumerate(terms):
        common, _ = projective(term[slot])
        groups[common].append(i)
    return groups


def factors_at(term, slot):
    common, a = projective(term[slot])
    left, b = projective(term[(slot + 1) % 3])
    right = tuple(a * b * x for x in term[(slot + 2) % 3])
    return common, left, right


@lru_cache(maxsize=None)
def reduce_group(terms, slot):
    """Factor the sum of outer products in the two nonshared slots over Q."""
    common = projective(terms[0][slot])[0]
    d = len(common)
    matrix = [[0] * d for _ in range(d)]
    for term in terms:
        _, left, right = factors_at(term, slot)
        for i, v in enumerate(left):
            if v:
                for j, w in enumerate(right):
                    if w:
                        matrix[i][j] += v * w

    result = []
    for i, row in enumerate(matrix):
        j = next((k for k, value in enumerate(row) if value), None)
        if j is None:
            continue
        left = tuple(r[j] for r in matrix)
        right = tuple(Fraction(v, row[j]) for v in row)
        result.append(put_slots(slot, common, left, right))
        for k, value in enumerate(left):
            if value:
                matrix[k] = [v - value * w for v, w in zip(matrix[k], right)]
    return tuple(result)


def reduce_one_slot(terms, slot):
    """Every projective class in this slot can be compressed independently."""
    result = []
    for indices in group_terms(terms, slot).values():
        group = tuple(terms[i] for i in indices)
        if len(group) > 1:
            reduced = reduce_group(group, slot)
            if len(reduced) < len(group):
                group = reduced
        result.extend(group)
    return result


def flips(terms):
    """Try both ordered shears at t=+1,-1 on each equal-factor pair.

    The common and next factors first receive leading coefficient 1, with
    both original scales transferred to the last factor.
    """
    for slot in range(3):
        for indices in group_terms(terms, slot).values():
            for i, j in permutations(indices, 2):
                shared, b, c = factors_at(terms[i], slot)
                _, d, e = factors_at(terms[j], slot)
                for t in (-1, 1):
                    # b*c + d*e = b*(c-t*e) + (d+t*b)*e as outer products.
                    new_c = tuple(x - t*y for x, y in zip(c, e))
                    new_d = tuple(x + t*y for x, y in zip(d, b))
                    rest = [term for k, term in enumerate(terms) if k not in (i, j)]
                    if any(new_c):
                        rest.append(put_slots(slot, shared, b, new_c))
                    if any(new_d):
                        rest.append(put_slots(slot, shared, new_d, e))
                    yield (slot, i, j, t), rest


def search(terms, n):
    verify(n, terms)
    best = len(terms)
    groups = [group_terms(terms, s) for s in range(3)]
    repeated = [[len(g) for g in by_vector.values() if len(g) > 1] for by_vector in groups]
    baseline = [reduce_one_slot(terms, s) for s in range(3)]
    sizes = [len(scheme) for scheme in baseline]
    print(f"n={n}, {best} verified terms, repeated class sizes by slot: {repeated}")
    print(f"  After all common-factor reductions within each single slot: {sizes}")
    for candidate in baseline:
        if len(candidate) < best:
            verify(n, candidate)
            best = len(candidate)
    trials = [0, 0, 0]
    for move, scheme in flips(terms):
        trials[move[0]] += 1
        for slot in range(3):
            candidate = reduce_one_slot(scheme, slot)
            if len(candidate) < best:
                verify(n, candidate)
                best = len(candidate)
                print(f"  Verified {best} terms after flip {move} and reduction in slot {slot}.")
    print(f"  Oriented signed flips by slot: {trials}, total {sum(trials)}")
    print(f"  Best verified term count: {best}")


if __name__ == "__main__":
    for dimension in (4, 5):
        search(load_scheme(dimension), dimension)
