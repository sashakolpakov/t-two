"""A coefficient certificate for 241 linear gates at order four, rank 48.

Keep every signed output of the 276-gate aligned maps. The replacements
are indexed in those original tapes with inputs 1 through 16. A pair
(x, y) denotes the signed sum. (x, None) denotes x/2. Indices past the
last gate of a map are additional helpers. Build only the output ancestors.
"""
import argparse
from fractions import Fraction

import catalogue
import four_left
import four_maps
import four_right
import triple_sharing
from weighted_lita import Tape


LEFT, RIGHT, TEST = 78, 67, 64
MAPS = LEFT + RIGHT + TEST + 48 - 16
SAVING = four_left.MAPS - MAPS
RULES = (
    {
        30: (70, 70), 37: (83, 83), 39: (22, -87), 52: (-70, -90),
        55: (-8, 84), 70: (-17, 24), 76: (23, 87), 83: (18, 69),
        87: (27, None), 90: (-31, 49),
    },
    {
        27: (13, -89), 29: (-103, 64), 33: (30, 34), 34: (-105, 73),
        42: (-101, 76), 49: (-101, 73), 55: (104, 88), 60: (103, -88),
        63: (-103, -34), 64: (104, -96), 66: (-102, -59), 67: (22, -68),
        68: (-105, -79), 72: (31, 67), 76: (-100, 64), 80: (-102, -76),
        83: (-100, -94), 88: (100, 52), 89: (-102, -83), 91: (-101, -83),
        93: (104, 68), 94: (-5, -39), 95: (-12, -77), 96: (1, 27),
        100: (-84, 78), 101: (71, 35), 102: (51, 16), 103: (-30, -10),
        104: (22, 2), 105: (81, -59),
    },
    {
        28: (-95, 65), 33: (-43, 88), 36: (-12, 47), 46: (-96, -88),
        47: (83, None), 50: (94, -62), 52: (98, -73), 53: (97, -50),
        60: (-94, 75), 63: (96, 65), 65: (94, -71), 69: (-93, -37),
        75: (-96, 91), 77: (93, 60), 82: (-93, -50), 85: (-97, -73),
        87: (-95, 52), 88: (98, 81), 90: (-95, -75), 92: (98, -37),
        93: (-36, -11), 94: (-57, 44), 95: (-80, -92), 96: (43, 4),
        97: (47, 10), 98: (-55, -79),
    },
)


def aligned(source):
    """Reconstruct the original fully aligned maps from the pinned archive."""
    raw = four_maps.sparse_outer(catalogue.load_scheme(4,source))
    plans = [four_maps.share(slot) for slot in zip(*raw,strict=True)]
    four_maps.reweight(plans)
    old = [four_maps.circuit(*p) for p in plans]
    left = four_left.vectors(old[0])
    right, test = (four_right.shorten(old[i],i) for i in (1,2))
    for i,j,_,a,b in triple_sharing.RELATIONS:
        for pos,u in ((i,a),(j,b)):
            left[pos] = tuple(u*v for v in left[pos])
            right.outputs[pos] = right.scale(right.outputs[pos],Fraction(1,u))
    return four_left.left_map(left),right,test


def shorten(original,slot):
    """Reconstruct a topological order even when a rule uses a later wire."""
    if original.n!=16 or len(original.outputs)!=48 or len(original.gates)!=(85,83,76)[slot]:
        raise ValueError("expected the fully aligned order-four tape")
    rules = RULES[slot]
    tape = Tape(16)
    wires = {i:i for i in range(1,17)}
    visiting = set()

    def visit(i):
        if i<0:
            return -visit(-i)
        if i in visiting:
            raise ArithmeticError(("cycle",slot,i))
        if i not in wires:
            visiting.add(i)
            if i in rules:
                a,b = rules[i]
                c = Fraction(1,2) if b is None else None
            else:
                a,b,c = original.gates[i-17]
            wires[i] = tape.scale(visit(a),c) if b is None else tape.add(visit(a),visit(b))
            visiting.remove(i)
        return wires[i]

    tape.outputs = [visit(i) for i in original.outputs]
    if (len(tape.gates),tape.scales)!=((LEFT,10),(RIGHT,7),(TEST,7))[slot]:
        raise ArithmeticError(("unexpected charge",slot,len(tape.gates),tape.scales))
    return tape


def verify(source):
    old = aligned(source)
    new = [shorten(t,i) for i,t in enumerate(old)]
    factors = list(map(four_left.vectors,new))
    if factors!=list(map(four_left.vectors,old)):
        raise ArithmeticError("changed signed output")
    for i,j,k,_,_ in triple_sharing.RELATIONS:
        if tuple(a+b for a,b in zip(factors[0][i],factors[0][j],strict=True))!=factors[0][k]:
            raise ArithmeticError(("left relation",i,j,k))
    catalogue.verify(4,list(zip(*factors,strict=True)))
    for i in range(48):
        if tuple(new[2].transpose([int(j==i) for j in range(48)]))!=factors[2][i]:
            raise ArithmeticError(("transpose",i))
    if sum(len(t.gates) for t in new)+32!=MAPS or SAVING!=35:
        raise ArithmeticError("incorrect aggregate charge")
    print("Checked every signed factor, all 16 left relations, the test transpose")
    print("and all 4096 multiplication coefficients.")
    print("Forward gates",LEFT,RIGHT,TEST,"plus 32 transpose additions =",MAPS)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",required=True,help="local pinned Lille archive")
    verify(parser.parse_args().source)
