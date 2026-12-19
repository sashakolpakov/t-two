"""Look for cheaper formulas by deleting one coordinate in each matrix index."""
import argparse
from collections import Counter
from itertools import permutations, product

from catalogue import load_scheme, verify
from reductions import reduce_one_slot


def surviving_terms(scheme, n, slot):
    """Bit i is set if term i's factor survives deleting that row and column."""
    masks = {}
    for row, column in product(range(n), repeat=2):
        kept = [n*i+j for i in range(n) if i != row for j in range(n) if j != column]
        mask = 0
        for index, term in enumerate(scheme):
            if any(term[slot][p] for p in kept):
                mask |= 1 << index
        masks[row, column] = mask
    return masks


def restrictions(n):
    scheme = load_scheme(n)
    left, right, output = [surviving_terms(scheme, n, slot) for slot in range(3)]
    histogram = Counter()
    for i, j, k in product(range(n), repeat=3):
        # The three factors of tr(ABC) have index pairs (i,j), (j,k), (k,i).
        mask = left[i, j] & right[j, k] & output[k, i]
        histogram[mask.bit_count()] += 1
    return histogram


def compressed_restrictions(n):
    scheme = load_scheme(n)
    coords = {(a, b): [n*i+j for i in range(n) if i != a for j in range(n) if j != b]
              for a, b in product(range(n), repeat=2)}
    best = len(scheme) + 1
    winners = []
    best_scheme = None
    histogram = Counter()
    for i, j, k in product(range(n), repeat=3):
        keep = (coords[i, j], coords[j, k], coords[k, i])
        restricted = []
        for term in scheme:
            parts = tuple(tuple(f[t] for t in indices) for f, indices in zip(term, keep))
            if all(any(f) for f in parts):
                restricted.append(parts)
        for order in permutations(range(3)):
            candidate = restricted
            for slot in order:
                candidate = reduce_one_slot(candidate, slot)
            size = len(candidate)
            histogram[size] += 1
            if size < best:
                best = size
                best_scheme = candidate
                winners = []
            if size == best:
                winners.append(((i, j, k), order))
    verify(n-1, best_scheme)
    return histogram, winners


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_sizes", type=int, choices=(4, 5, 6, 7, 8), nargs="+")
    parser.add_argument("--compress", action="store_true",
                        help="compress common factors in all six slot orders and verify the best")
    args = parser.parse_args()
    for n in args.source_sizes:
        if args.compress:
            counts, winners = compressed_restrictions(n)
            choices = {deletion for deletion, _ in winners}
            print(f"{n} to {n-1}: {n**3} restrictions, {sum(counts.values())} ordered trials; "
                  f"verified best {min(counts)} attained by {len(winners)} trials "
                  f"({len(choices)} distinct deletion triples)")
            print(f"  First winning (deletion, slot order), zero-based: {winners[0]}")
        else:
            counts = restrictions(n)
            lowest = min(counts)
            print(f"{n} to {n-1}: {sum(counts.values())} restrictions, "
                  f"best {lowest} surviving products, achieved {counts[lowest]} times")
