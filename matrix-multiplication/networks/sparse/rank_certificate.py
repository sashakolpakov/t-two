"""Count the surviving collision cells in the two-sided substitution proof."""
from collections import Counter, defaultdict
import json
from pathlib import Path


def certificate(a, b):
    """Return a rank interval for independent entries and all reachable outputs.

    A and B are lists of rows, each listing distinct column labels.
    A block in this calculation may also stand for a single indivisible tile.
    """
    hits = Counter()
    cells = defaultdict(list)
    paths = outputs = collisions = 0
    for row in b:
        assert len(row) == len(set(row))
    for i, row in enumerate(a):
        assert len(row) == len(set(row))
        by_col = defaultdict(list)
        for h in row:
            assert 0 <= h < len(b)
            for j in b[h]:
                by_col[int(j)].append(int(h))
        outputs += len(by_col)
        for j, hs in by_col.items():
            paths += len(hs)
            if len(hs) > 1:
                collisions += 1
                hits.update(hs)
                for h in hs:
                    cells[h].append((i, j))
    assert paths == sum(len(b[h]) for row in a for h in row)
    singles = outputs - collisions
    assert paths == singles + sum(hits.values())
    histogram = Counter(hits.values())
    local = histogram[1] + 2 * histogram[2]
    survivors = {h: cells[h] for h in hits if hits[h] >= 3}
    remaining = {e for entries in survivors.values() for e in entries}
    lower = singles + local + len(remaining)
    assert outputs <= lower <= paths
    return dict(paths=paths, outputs=outputs, collisions=collisions, singleton_outputs=singles,
                hits_by_multiplicity=dict(sorted(histogram.items())), local_charge=local,
                residual_blocks=survivors, residual_outputs=len(remaining), rank_lower=lower,
                products_removable_at_most=paths-lower, ops_removable_at_most=2*(paths-lower))


def check():
    import csr_control
    data = json.loads(Path(__file__).with_name("csr-control.json").read_bytes())
    for seed, row in zip(csr_control.SEEDS, data["cases"], strict=True):
        left, right = csr_control.inputs(seed)
        stats, _, _ = csr_control.reference(seed, left, right)
        assert all(row[k] == v for k, v in stats.items())
        c = certificate(left[0], right[0])
        assert (c["paths"], c["outputs"]) == (row["paths"], row["output_nnz"])
        assert c["paths"] == c["rank_lower"] == 294912
        print(seed, c)
    for q in (3, 4, 16, 24, 32, 128):
        cycle = [(i, (i+1) % q) for i in range(q)]
        c = certificate(cycle, cycle)
        assert c["paths"] == c["rank_lower"] == 4*q and c["outputs"] == 3*q
    # A full 2-by-2 product has a seven-product formula. The criterion must
    # not report eight just because all four destinations have two paths.
    dense = [(0, 1)]*2
    c = certificate(dense, dense)
    assert c["rank_lower"] == 4 < 7 < c["paths"] == 8
    print("Cycle certificates and dense counterexample check passed.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    check()
