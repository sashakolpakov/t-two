"""Charge all maps when composing the recovered packing with the six-coordinate grid."""
import csv
from fractions import Fraction as F
import sys

import heavy
from cycle_bound import reference
from weighted_bound import UPPER
from hexagon_masks import MASKS, Q, groups


def comparison(mask,side,grid,bound,extra):
    if mask=="unmasked":
        paths = outputs = packed = 1
    else:
        full = [term for group in groups(mask,False) for term in group]
        paths = len(full)
        outputs = len({dest for term in full for dest in term[2]})
        packed = sum(len(g) for g in groups(mask,True))
    additions = paths-outputs
    substitutions = paths-packed
    control = paths*bound + additions*side**2
    price = packed*grid + (additions+14*substitutions)*side**2
    assert price<control
    return [mask,side if mask=="unmasked" else Q*side,side,paths,outputs,packed,
            *extra,grid,price,control,int(10000*(1-F(price,control)))]


def rows():
    for mask in ("unmasked",*MASKS):
        sizes = ((10240,32),(20480,32),(30720,32),(40960,32)) if mask=="unmasked" else (
                 (1024,16),(2048,16),(4096,16),(8192,32))
        for k,t in sizes:
            h,depth = reference(k)
            leaf,rem = divmod(k,2*t*t)
            assert not rem
            cost = heavy.circuit(t,leaf)["cost_m_above_one"]
            yield comparison(mask,k,cost,h,["weighted",depth,t,leaf])
        if mask=="unmasked":
            w = heavy.circuit(32,5)["cost_m_above_one"]
            h,depth = reference(40960)
            yield comparison(mask,40960,48*w+410*10240**2,h,["48xweighted",depth,32,5])
        # At larger k the weighted finite certificate gives U(k) <= .7527 H(k).
        # The ratio bound decreases as H(k)/k^2 increases; evaluate at the left endpoint.
        k = 8192
        h,_ = reference(k)
        yield comparison(mask,k,F(UPPER,10000)*h,h,["uniform_from","","",""])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["right","order","block","paths","destinations","packed","bound",
                     "strassen_depth","t","leaf","inner_cost_bound","total_bound",
                     "reference_lower_bound","guaranteed_saving_basis_points"])
    writer.writerows(rows())
