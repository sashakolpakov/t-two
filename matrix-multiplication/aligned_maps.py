"""Move common binary basis changes across an aligned order-four grouping."""
from batch_only import BASES
from hk_maps import INPUTS as hk_inputs
from cycle_weights import catalog, rectangular_catalog, shared_catalog
from four_left import MAPS as aligned_four
from path_prices import steps
from section_total import ceil


outer_steps = tuple((d,r,a,b,j)
                    for (d,r,a,*_),(_,_,_,b,j) in zip(
                        steps(closing=True), BASES, strict=True))


def transported(catalogue=shared_catalog):
    """Same 14-row grid on both branches, with one less binary level on six terms.

    The scalar linear bill is measured in units of point area. The stored
    shared-grid coefficients include all external changes. Remove exactly
    those, including the first binary split on each of the six leftovers,
    and insert the changes on the three original sets of 16 inputs.
    """
    rows = {(tag[:3],tag[3]):(q,r,a) for q,r,a,tag in catalogue(14)}
    for (name,j),(q,r,a) in rows.items():
        if j == 0:
            continue
        h,s,b = rows[name,j-1]
        if q != 2*h or r != 7*s or q%2**j:
            raise ArithmeticError("inconsistent common grid")
        before = aligned_four*q*q+a+b+90*h*h
        old = 3*(42*j*q*q//4 + 42*(j-1)*h*h//4 + 6*h*h)
        new = 3*16*j*q*q//4
        if (old-new)*8 != (219*j-27)*q*q or old <= new:
            raise ArithmeticError("incorrect precomposition charge")
        yield q,r+s,before-old+new,(*name,j)


def aligned_splits(n, f, w, prices, *, catalogue=shared_catalog):
    """Offer one padded step at every change of the point side."""
    for q,r,a,tag in transported(catalogue):
        for k in range(1,ceil(n,4*q)+1):
            x = min(n,4*q*k)
            prices[x] = min(prices[x],r*f[k]+w*a*k*k)


def common_maps():
    """Keep all standalone and outer improvements, with the original grids."""
    from functools import partial
    from types import SimpleNamespace
    import cycle_prices
    return SimpleNamespace(
        outer_steps=outer_steps, aligned_four=aligned_four, hk_inputs=hk_inputs,
        catalog=cycle_prices.catalog, rectangular_catalog=cycle_prices.rectangular_catalog,
        shared_catalog=cycle_prices.shared_catalog,
        aligned_splits=partial(aligned_splits, catalogue=cycle_prices.shared_catalog))


def gauged():
    """Preserve all revised grid options and update the outer LITA price."""
    from types import SimpleNamespace
    revised = tuple((d,r,a,b,j) for (d,r,a,*_),(_,_,_,b,j) in
                    zip(steps(closing=True,gauge=True), BASES, strict=True))
    return SimpleNamespace(outer_steps=revised, aligned_four=aligned_four, hk_inputs=hk_inputs,
                           catalog=catalog, rectangular_catalog=rectangular_catalog,
                           shared_catalog=shared_catalog, aligned_splits=aligned_splits)


def check(catalogue):
    """Recover the linear prices directly from a single untransported triple."""
    base = {tag[:3]:(q,r,a) for q,r,a,tag in catalogue(14)
            if tag[-1] == 0}
    count = 0
    for q,r,a,tag in transported(catalogue):
        j = tag[-1]
        u,rank,maps = base[tag[:3]]
        def inside(k):
            return maps*4**k+4*rank*(7**k-4**k)
        # First internal split of six terms costs 6*12 per half-area.
        linear = (aligned_four+12*j)*q*q + inside(j)+inside(j-1)+72*(q//2)**2
        if (q,r,a) != (u*2**j,rank*(7**j+7**(j-1)),linear):
            raise ArithmeticError(("transported price",tag))
        count += 1
    if count != 4*len(base) or count != 1088 or len(outer_steps) != 179:
        raise ArithmeticError("missing grid")
    print("Verified transported grids", count, "and", len(outer_steps), "outer steps")


def check_points(limit=4096):
    """Recover products and linear work on each winning non-grid branch."""
    from path_prices import expand, tables
    plans = {}
    count = 0
    for name in ("real", "cartesian", "encoded"):
        plans[name] = tables(limit, plans.get("real"), name == "encoded", closing=True)
        for k, tab in enumerate(plans[name]):
            for n in range(1, len(tab.value)):
                expand(plans, name, n, k, closing=True)
                count += 1
    print("Verified", count, "point prices through", limit)


if __name__ == "__main__":
    check(common_maps().shared_catalog)
    check(shared_catalog)
    check_points()
