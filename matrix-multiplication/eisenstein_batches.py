"""Compare the same batch searches before and after the three-point change."""
import sys

from eisenstein import internal, exterior
from section_total import LIMIT, Schedules
from weighted_cover import build, rim_minimum


class Encoded(Schedules):
    def __init__(self, real):
        self.name = "complex"
        self.real = real
        self.table = internal(real, LIMIT)
        self.w = 2
        self.f = self.table.value

    def pair_maps(self, n):
        return 4*n*n

    def point(self, i, j):
        # Three real (i,j,i) products and two input and two output differences.
        return 3*(2*j-1)*i*i+2*i*j+2*i*i


def best(model, n):
    ref, old, new = model.sample(n)
    chosen = min(old, new)
    if chosen[0] > ref:
        raise ArithmeticError("missing fallback")
    return chosen


def main(orders):
    real = build("moved", "real", LIMIT)
    original, changed = Schedules("complex", real), Encoded(real)
    mix = exterior(original.table, changed.table)
    for n in orders:
        base = best(original, n)
        grid = best(changed, n)
        # A conversion outside the whole grid also covers its rim. The
        # unbatched alternative allows ordinary tiles even on an encoded core.
        full = grid[0]+9*n*n
        ordinary = rim_minimum(mix, n)[0]
        answer = min(base[0], full, ordinary)
        print(n, base[0], full, ordinary, answer, f"{1-answer/base[0]:.4%}",
              "before", base[1:], "encoded", grid[1:])


if __name__ == "__main__":
    main(tuple(map(int, sys.argv[1:])) or
         (256, 512, 1024, 2048, 3072, 4096, 4608, 6144, 8192, 12288,
          16384, 27648, 32000, 32768, 40000, 65536))
