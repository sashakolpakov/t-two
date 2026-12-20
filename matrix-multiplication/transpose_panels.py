"""Whole-tile test of two orbit relations after summing the pure corrections.

Uses Gaussian integer fixtures and a dyadic outer tensor. The fixtures
evaluate noncommuting tiles. These are correctness checks, not timings.
"""
from collections import Counter
from fractions import Fraction

import numpy as np

import catalogue
from curve_corrections import check_curve
from orbit_match import orbit_relations
from reductions import projective
from tile_basis import nonunits, scaled_tensor, sparse_outer, support


def rules(terms):
    check_curve()
    out = {}
    seen = set()
    for relation in orbit_relations(terms):
        weights = {i: w/projective(terms[i][1])[1]**2 for i, w in relation.items()}
        if seen.intersection(weights) or len(weights) != 8:
            raise ArithmeticError("expected disjoint 8-point supports")
        seen.update(weights)
        pivot = next(i for i, c in weights.items() if abs(c) == 1)
        groups = {}
        for i, c in weights.items():
            if i != pivot:
                coeff = -c/weights[pivot]
                groups.setdefault(abs(coeff), []).append((i, 1 if coeff > 0 else -1))
        if set(groups) not in ({1, 4}, {1, Fraction(1, 4)}):
            raise ArithmeticError("expected two signed groups with one nonunit magnitude")
        # This proves the ordered identity for arbitrary noncommuting tiles.
        for j in range(16):
            for k in range(16):
                if sum(w*terms[i][1][j]*terms[i][1][k] for i, w in weights.items()):
                    raise ArithmeticError("invalid ordered coefficient")
        out[pivot] = groups
    if len(out) != 2:
        raise ArithmeticError("two identities required")
    return out


def block_product(x, y, counter, kind, triangular=False):
    """Only form the upper triangle when the right factor is x.T."""
    p = len(x)
    if triangular:
        if not np.array_equal(y, x.T):
            raise ArithmeticError("invalid symmetric product")
        u, v = np.triu_indices(p)
        z = np.empty_like(x)
        z[u, v] = np.sum(x[u]*x[v], axis=-1)
        z[v, u] = z[u, v]
        counter[kind] += len(u)
        return z
    counter[kind] += p*p
    return x@y


def private(a, b, count):
    d, _, p, _ = a.shape
    mate = [i^1 if (i^1)<d else i for i in range(d)]
    shifted = a[:,None,:,:,:] + b[None,:,:,:,:].swapaxes(-2,-1)
    totals = a.sum(axis=1)[:,None] + b.sum(axis=1).swapaxes(-2,-1)[None]
    result = np.zeros_like(a)
    for i, t in enumerate(mate):
        for j in range(d):
            for k in range(d):
                if (t,k,j) < (i,j,k):
                    continue
                fixed = (i,j,k) == (t,k,j)
                z = block_product(shifted[i,j,k], shifted[t,k,j].T, count, "mixed", fixed)
                result[i,j] += z
                if not fixed:
                    result[t,k] += z.T
            result[i,j] -= block_product(totals[i,j], a[t,j].T, count, "row")
    return result


def pure(b, count):
    d = len(b)
    out = np.zeros_like(b[0])
    for j in range(d):
        for k in range(j,d):
            z = block_product(b[j,k].T, b[k,j], count, "pure", j == k)
            out[j] += z
            if j != k:
                out[k] += z.T
    return out


def counts(n, d=13):
    p = (n+4*d-1)//(4*d)
    fixed = d%2
    mixed = 48*(d**3*p*p + fixed*d*p)//2
    row = 48*d*d*p*p
    unit = (d*d*p*p + d*p)//2
    private_adds = 48*(2*d**3 + 4*d*d - 2*d)
    # Cost in ordinary real operations for complex dot products,
    # two real additions per complex sum, two multiplies per real scaling.
    common = 700*d*d
    off = (mixed+row+48*unit)*(8*p-2) + 2*p*p*(common+private_adds+48*d*(d-1))
    on = (mixed+row+46*unit)*(8*p-2) + 2*p*p*(common+private_adds+46*d*(d-1)+14*d)
    return dict(p=p, dots=dict(mixed=mixed,row=row,pure=46*unit),
                independent_products=p*(mixed+row+48*unit),
                orbit_products=p*(mixed+row+46*unit), real_off=off, real_on=on)


def fixture(n, d, terms, recover):
    report = counts(n,d)
    p = report["p"]
    rng = np.random.default_rng(20261219+n)
    a,b = [rng.integers(-2,3,(n,n)) + 1j*rng.integers(-2,3,(n,n)) for _ in range(2)]
    u,v,w = np.asarray(terms,dtype=float).transpose(1,0,2)

    def inputs(x, matrix):
        y = np.pad(x, ((0,4*d*p-n),)*2)
        blocks = y.reshape(4,d*p,4,d*p).transpose(0,2,1,3).reshape(16,-1)
        return (matrix@blocks).reshape(48,d,p,d,p).transpose(0,1,3,2,4)

    xs, ys = inputs(a,u), inputs(b,v)
    tally = Counter()
    qs = {i:pure(y,tally) for i,y in enumerate(ys) if i not in recover}
    for pivot, groups in recover.items():
        parts = []
        for scale, group in groups.items():
            subtotal = sum(sign*qs[i] for i,sign in group)
            parts.append(float(scale)*subtotal)
        qs[pivot] = parts[0]+parts[1]
        # Extra control outside the counted circuit.
        if not np.array_equal(qs[pivot],pure(ys[pivot],Counter())):
            raise ArithmeticError("reconstructed correction mismatch")
    products = []
    for i, (x,y) in enumerate(zip(xs,ys)):
        z = private(x,y,tally) - qs[i][None]
        products.append(z.transpose(0,2,1,3).reshape(-1))
    # The third coefficient is paired in trace order.
    blocks = (w.T@np.stack(products)).reshape(4,4,d*p,d*p)
    actual = blocks.transpose(1,2,0,3).reshape(4*d*p,4*d*p)
    if not np.array_equal(actual,np.pad(a@b,((0,4*d*p-n),)*2)):
        raise ArithmeticError("product mismatch")
    if dict(tally) != report["dots"]:
        raise ArithmeticError("wrong dot counts")
    print(f"n={n}, d={d}, p={p}, all outputs agree, {sum(tally.values())*p} products")


def main():
    terms = sparse_outer(catalogue.load_scheme(4))
    catalogue.verify(4,terms)
    if (sum(support(scaled_tensor(terms)[0])) - 112, sum(nonunits(terms))) != (504,196):
        raise ArithmeticError("outer linear costs changed")
    recover = rules(terms)
    for n,d in [(52,13), (101,13), (156,13), (251,13), (127,8)]:
        fixture(n,d,terms,recover)
    for n in [512,1000,1024,1536,2048,2236,2237,3072,4096,8192]:
        c = counts(n)
        p = c["p"]
        ref = 48*1379*p**3
        floor = 48*1379*p*p*(8*p-2) + 2*700*169*p*p
        if (c["real_on"] < floor) != (p >= 44):
            raise ArithmeticError("incorrect crossover")
        print(n,p,ref,c["independent_products"],c["orbit_products"],
              c["real_off"]-c["real_on"],floor-c["real_on"])


if __name__ == "__main__":
    main()
