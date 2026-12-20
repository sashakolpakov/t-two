"""Give both sides the same grid search. Only path sharing is optional.

Check all 64 multiples of 128 per field through 8192 and locate the
first subsequent tie after the onset of the path-only guarantee.
"""
import csv
import sys
from io import StringIO
from pathlib import Path

from path_bounds import FIELDS, SMALL, PATH, with_grids
from path_prices import build, endpoints
from weighted_cover import rim_minimum


def test(plain, joint):
    data = StringIO()
    write = csv.writer(data, delimiter="\t", lineterminator="\n").writerow
    write(("field", "order", "independent", "paths", "independent_with_grids",
           "paths_with_grids", "saved_at_equal_grid_access"))
    for name, a, b, f, z in zip(FIELDS, endpoints(plain), endpoints(joint),
                                with_grids(plain), with_grids(joint), strict=True):
        if not all(x >= y for x,y in zip(f.value, z.value, strict=True)):
            raise ArithmeticError("missing independent option")
        wins = 0
        ties = 0
        for n in range(128, SMALL+1, 128):
            x, y, u, v = (rim_minimum(t, n)[0] for t in (a, b, f, z))
            if not v <= min(u, y) <= max(u, y) <= x:
                raise ArithmeticError((name, n, "inconsistent costs"))
            wins += v < u
            ties += v == u
            if n in (1664, 1920, 2176, 2432, 2816, 2944, 3328) and v >= u:
                raise ArithmeticError(("previous tie", name, n))
            if n in (2048, 4096, 8192) and v != u:
                raise ArithmeticError(("power-of-two control", n, name))
            write((name, n, x, y, u, v, f"{(u-v)/u:.6%}"))
        start = PATH[a.width][0][0]
        for n in range(start, SMALL+1):
            before, after = (rim_minimum(t, n)[0] for t in (f, z))
            if before == after:
                expected = {"real": (18, 46, 1547, 2865538992),
                            "complex": (23, 41, 1545, 8477762281)}
                if (wins, ties, n, before) != expected[name]:
                    raise ArithmeticError(("control totals", name, wins, ties, n, before))
                print(name, wins, "wins and", ties, "ties. First tie from", start,
                      "is", n, "at cost", before, file=sys.stderr)
                break
        else:
            raise ArithmeticError("no tie in tested range")
    return data.getvalue()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    options = parser.parse_args()
    _, plain, joint = build(SMALL)
    data = test(plain, joint)
    if options.report:
        print(data, end="")
    elif data != Path(__file__).with_name("path-grid-control.tsv").read_text():
        raise ArithmeticError("different matched grid comparison")
