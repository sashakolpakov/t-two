"""Exact recovery tests with the index names removed and all slots scrambled."""
from collections import Counter
from itertools import combinations_with_replacement, permutations, product
from random import Random

from measurement_inverse import recover_graph
from structure_inverse import (compress, factor_graph, recover, select_tiles,
                               trace_pairing, transfer_basis)
from structured_cubes import gates, pack_gates, support


def hide(paths, seed, shears=1, inactive=(0, 0, 0)):
    """Relabel edge coordinates, then apply independent unimodular shears."""
    rng = Random(seed)
    slots = []
    for k in range(3):
        pairs = sorted({(p[k], p[(k+1) % 3]) for p in paths})
        rng.shuffle(pairs)
        slots.append({pair: i for i, pair in enumerate(pairs)})
    tensor = {tuple(slots[k][p[k], p[(k+1) % 3]] for k in range(3)): 1
              for p in paths}
    shape = tuple(len(coords) + extra for coords, extra in zip(slots, inactive))
    for slot, dimension in enumerate(shape):
        if dimension < 2:
            continue
        for _ in range(shears):
            positions = list(range(dimension))
            rng.shuffle(positions)
            updates = Counter()
            for src, dst in zip(positions[::2], positions[1::2]):
                sign = rng.choice((-1, 1))
                for key, value in tensor.items():
                    if key[slot] == src:
                        out = key[:slot] + (dst,) + key[slot+1:]
                        updates[out] += sign * value
            updates.update(tensor)
            tensor = {key: v for key, v in updates.items() if v}
    return shape, tensor


def mapped_paths(structure, expected_sizes, expected_paths):
    """Require an isomorphism preserving all three roles and class sizes."""
    options = []
    for sizes, wanted in zip(structure.sizes, expected_sizes, strict=True):
        assert sorted(sizes) == sorted(wanted)
        options.append([p for p in permutations(range(len(sizes)))
                        if all(sizes[i] == wanted[p[i]] for i in range(len(p)))])
    triangles = structure.triangles
    for rows, inner, columns in product(*options):
        if {(rows[i], inner[h], columns[j]) for i, h, j in triangles} == expected_paths:
            return True
    return False


def check_pattern(paths, sizes, collapsed, seed, shears=1, transfer_ranks=None,
                  inactive=(0, 0, 0)):
    shape, tensor = hide(paths, seed, shears, inactive)
    result = recover(shape, tensor)
    assert result.inactive == inactive
    assert mapped_paths(result, sizes, collapsed)
    assert result.paths == len(paths)
    if transfer_ranks is not None:
        shape, tensor = compress(shape, tensor)
        for k, expected in enumerate(transfer_ranks):
            matrices = [x for x, _ in transfer_basis(shape, tensor, k)]
            assert trace_pairing(matrices, matrices).rank() == expected
    print('slots', shape, 'indices', result.dimensions, 'classes', result.sizes,
          'uniform sides', result.uniform_sides, 'paths', result.paths, flush=True)
    return result


def blow_up(paths, side):
    return {tuple(i*side+s for i, s in zip(p, offset))
            for p in paths for offset in product(range(side), repeat=3)}


def check_selection(structure, target_price, sides):
    costs = {2: 7, 3: 23}
    price, tiles = select_tiles(structure, costs)
    assert price == target_price
    assert sorted(len(tile[0]) for tile in tiles) == sides
    remaining = set(structure.scalar_paths())
    for tile in tiles:
        covered = set(product(*tile))
        assert covered <= remaining
        remaining -= covered
    assert len(remaining) + sum(costs[side] for side in sides) == price
    if set(sides) == {2}:
        circuit = list(pack_gates(structure.scalar_paths(), tiles))
        assert len(circuit) == price
        for slot in range(3):
            axes = sorted({entry for gate in circuit for entry in gate[slot]})
            rows = [[gate[slot].get(entry, 0) for entry in axes] for gate in circuit]
            graph = recover_graph(rows)
            assert graph is not None and len(graph.potentials) == len(axes)+1
    print('Selected sides', sides, 'single paths', len(remaining), 'total cost', price)


def check_symmetric_left(n):
    # Entries at (i,h) and (h,i) refer to the very same scalar variable.
    left = {pair: k for k, pair in enumerate(combinations_with_replacement(range(n), 2))}
    entries = {(left[min(i, h), max(i, h)], n*h+j, n*j+i): 1
               for i, h, j in product(range(n), repeat=3)}
    graph = factor_graph((len(left), n*n, n*n), entries)
    assert graph.sizes == ((1,), (1,), (n,))
    assert graph.multiplicities == tuple({(0, 0): d} for d in (len(left), n, n))


def check_circuit_moment(upper):
    # The decoder sees only the summed moment after all cancellations.
    n = 3
    moment = Counter()
    for left, right, output in gates(n, upper):
        for (a, x), (b, y), (c, z) in product(left.items(), right.items(), output.items()):
            moment[n*a[0]+a[1], n*b[0]+b[1], n*c[1]+c[0]] += x*y*z
    graph = recover((n*n,)*3, moment)
    assert graph.inactive == ((2, 3, 1) if upper else (2, 0, 0))
    assert graph.paths == (14 if upper else 21)
    check_selection(graph, 13 if upper else 20, [2])


def main():
    for dims in ((1, 1, 1), (2, 3, 4), (3, 3, 3), (4, 4, 4)):
        dense = set(product(*map(range, dims)))
        result = check_pattern(dense, tuple((d,) for d in dims), {(0, 0, 0)}, 71)
        assert result.maximal_factor == dims
        assert result.largest_square == min(dims)
        if dims == (3, 3, 3):
            check_selection(result, 23, [3])
        if dims == (4, 4, 4):
            assert result.uniform_sides == (1, 2, 4)

    for n in (3, 4):
        singletons = (1,) * n
        full = support(n)
        result = check_pattern(full, (singletons, singletons, (n,)),
                               {(i, h, 0) for i, h, j in full}, 97, shears=2,
                               transfer_ranks=(n, n, n*n))
        assert result.largest_square == 2
        assert result.maximal_factor == (1, 1, n)
        check_selection(result, 20 if n == 3 else 36, [2] * (n//2)**2)
        upper = support(n, upper=True)
        unused_outputs = (n-1)*(n-2)//2
        result = check_pattern(upper, (singletons,)*3, upper, 113, shears=2,
                               transfer_ranks=(n,)*3, inactive=(0, 0, unused_outputs))
        assert result.largest_square == 2
        assert result.maximal_factor == (1, 1, 1)
        check_selection(result, 13 if n == 3 else 24, [2])
        for p, count in ((0.17, 1), (0.19, 0)):
            _, choices = select_tiles(result, {2: 8**(p/2) + 6*2**p})
            assert len(choices) == count

        # The two tridiagonal factors give a band of width two on each
        # side of the output diagonal. Keep the unused test coordinates.
        band = {(i,h,j) for i,h,j in full if abs(h-j)<=1}
        assert len(band) == 9*n-10
        result = check_pattern(band, (singletons,)*3, band, 137, shears=2,
                               transfer_ranks=(n,)*3, inactive=(0,0,(n-2)*(n-3)))
        assert result.largest_square == 2
        assert result.maximal_factor == (1,1,1)
        check_selection(result, 9*n-10-n//2, [2]*(n//2))

    # The same scalar product describes one row with two disconnected pieces
    # and two separate rows. After link splitting both are disjoint triangles.
    split = {(0, 0, 0), (1, 1, 1)}
    for paths in (split, {(0, 0, 0), (0, 1, 1)}):
        check_pattern(paths, ((1, 1),)*3, split, 193)

    upper = support(3, upper=True)
    result = check_pattern(blow_up(upper, 2), ((2, 2, 2),)*3, upper, 227)
    assert result.maximal_factor == (2, 2, 2)
    assert result.uniform_sides == (1, 2)
    assert result.largest_square == 4
    for n in range(2, 6):
        check_symmetric_left(n)
    for upper in (False, True):
        check_circuit_moment(upper)

    # A sign change in one triangle leaves the incidence support intact but
    # breaks the full transfer actions. The proposed classes would be twins.
    altered = {(2*i+h, 2*h+j, 2*j+i): 1 for i, h, j in product(range(2), repeat=3)}
    altered[0, 0, 0] = -1
    try:
        recover((4, 4, 4), altered)
    except ValueError as exc:
        assert 'distinct nonempty links' in str(exc)
    else:
        raise AssertionError('A sign-twisted tensor passed the quotient check')
    print('All weighted graphs and multiplicities agree up to relabeling.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks require assertions')
    main()
