"""Shorten the right and test maps with the 328-gate representatives fixed.

Wire numbers refer to four_maps.circuit immediately after reweight. Inputs
are numbered 1 through 16. Each replacement adds its two signed wires.
The test map uses one additional scale, wire 104 = twice input 5, both
in wire 35 and in wire 55. Build only ancestors of the 48 original outputs.
"""
import argparse

import four_maps
from weighted_lita import Tape


RIGHT = {
    52: (36, 97),
    54: (22, 25),
    64: (2, 37),
    77: (12, 61),
    86: (48, -16),
    101: (-21, -47),
}
TEST = {
    35: (104, 6),
    42: (12, 71),
    48: (15, 61),
    51: (2, 90),
    53: (35, -32),
    55: (104, 70),
    63: (2, -57),
    66: (10, 37),
    75: (4, -43),
    94: (12, 70),
}
SAVING = 18


def shorten(original, slot):
    """Compile one of the two fixed rewrites from a reweighted forward tape."""
    if slot not in (1, 2) or original.n != 16 or len(original.outputs) != 48:
        raise ValueError("expected the order-four right or test tape")
    if len(original.gates) != (85 if slot == 1 else 87):
        raise ValueError("unexpected source tape length")
    tape = Tape(16)
    wires = {i: i for i in range(1, 17)}
    if slot == 2:
        wires[104] = tape.scale(5, 2)
    rules = RIGHT if slot == 1 else TEST

    def visit(i):
        if i < 0:
            return -visit(-i)
        if i not in wires:
            a, b, c = original.gates[i-17]
            if i in rules:
                a, b = rules[i]
            if b is None:
                wires[i] = tape.scale(visit(a), c)
            else:
                wires[i] = tape.add(visit(a), visit(b))
        return wires[i]

    tape.outputs = [visit(i) for i in original.outputs]
    return tape


def charges(tape):
    return len(tape.gates)-tape.scales, tape.scales


def verify(source):
    tensor = four_maps.sparse_outer(four_maps.catalogue.load_scheme(4, source))
    plans = [four_maps.share(slot) for slot in zip(*tensor, strict=True)]
    four_maps.reweight(plans)
    originals = [four_maps.circuit(*plan) for plan in plans]
    revised = [originals[0], shorten(originals[1], 1), shorten(originals[2], 2)]
    if list(map(charges, originals)) != [(93, 31), (70, 15), (70, 17)]:
        raise ArithmeticError("unexpected reweighted maps")
    if list(map(charges, revised)) != [(93, 31), (68, 10), (69, 7)]:
        raise ArithmeticError("unexpected revised charges")
    for s in (1, 2):
        for dim, method in ((16, "apply"), (48, "transpose")):
            for i in range(dim):
                unit = [int(j == i) for j in range(dim)]
                old = getattr(originals[s], method)(unit)
                new = getattr(revised[s], method)(unit)
                if new != old:
                    raise ArithmeticError((s, method, i, "different signed coefficients"))
    total = sum(len(t.gates) for t in revised) + 48 - 16
    if total != four_maps.REWEIGHTED - SAVING:
        raise ArithmeticError("wrong saving")
    print("Forward sums and scales", list(map(charges, revised)),
          "plus 32 transpose sums.", total, "gates. All map and transpose probes agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="pinned Lille 4x4x4_tensor.mpl.bz2")
    verify(parser.parse_args().source)
