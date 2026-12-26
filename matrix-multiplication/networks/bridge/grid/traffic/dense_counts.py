"""Logical data references for the selected dense FP32 schedules.

Run python3 -B dense_counts.py for all seven orders or pass a subset. The
small snapshots come from dense_counts_snapshot.py. No GPU or NumPy needed
to evaluate them. The conventions match traffic/block_counts.py. Every occurrence
of a global FP32 data read or write counts, including repeated expressions.
Index tables, scales, shared memory and local variables are excluded.

Ops are useful scalar arithmetic, counting nonunit scales and both parts of
an FMA. Padded or inactive lanes do not contribute to the circuit count.
These totals do not predict physical traffic or executed instructions.
"""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
_search = sys.path.copy()
sys.path[:0] = [str(HERE), str(HERE.parent)]
import dense_counts_snapshot as snapshot
import higher_audit
import signed
import signed_fused
sys.path[:] = _search

ORDERS = higher_audit.ORDERS
METHODS = ("bands", "signed", "signed_fused")
STAGES = ("inputs", "last", "project", "outer")


@lru_cache(maxsize=None)
def _selection(n):
    if n not in ORDERS:
        raise ValueError(f"expected a selected order in {ORDERS}")
    return higher_audit.selection(n)


@lru_cache(maxsize=None)
def _bank(t):
    p = json.loads((HERE/f"dense_counts_{t}.json").read_bytes())
    assert p["source_sha256"] == snapshot.pins() and p["t"] == t
    assert len(bytes.fromhex(p["bank_sha256"])) == 32
    assert len(p["segments"]) == t+2 and p["segments"][0]["resumes"] == 0
    assert all(s["edges"] >= s["starts"]+s["resumes"] > 0 for s in p["segments"])
    return p


def check_bank(n, bank_sha256):
    """Check the exact array digest dictionary from a higher.py record."""
    choice, _, _ = _selection(n)
    assert snapshot.bank_digest(bank_sha256) == _bank(choice["t"])["bank_sha256"]


def _bands(choice, c, prices):
    p = _bank(choice["t"])
    q, u, r = p["q"], choice["leaf"], p["rank"]
    assert (q*u, p["m"], r) == (choice["n"], choice["m"], c["weighted"]["gates_per_path"])
    area = u*u
    x,y,z = p["incidences"]
    stars = p["stars"][2]
    maps = p["maps"]
    assert [a["ops"]+extra for a,extra in zip(maps,(x-r,y-r,z-stars),strict=True)] == prices
    # X0 persists. X1 and both Y banks occupy disjoint bands, so the
    # final input maps still visit each row and each input edge once.
    for label,slot in zip(("a","b"),maps[:2],strict=True):
        yield "inputs", "layout_"+label, 0, area*2*q*q
        yield "inputs", "map_"+label, area*slot["ops"], area*(slot["edges"]+slot["rows"])
    # Every valid lane position joins each input once, then receives its
    # other dot operands by warp shuffle. The recovered projection rows
    # read the gates through their signed edge lists and store one star each.
    yield "last", "points", area*(x+y-2*r+r*(2*u-1)), area*(x+y+r)
    yield "project", "recover", area*(z-stars), area*(z+stars)
    # A row is assigned in its first segment. Each continuation reads the
    # old partial and stores a new partial. A continuation is not a new sum
    # root, so the number of additions stays edges minus original rows.
    edges, starts, resumes = (sum(s[k] for s in p["segments"])
                              for k in ("edges","starts","resumes"))
    assert starts <= edges <= maps[2]["edges"] and starts <= maps[2]["rows"]
    yield "outer", "resume", area*(edges-starts), area*(edges+starts+2*resumes)
    rest = maps[2]
    yield "outer", "map_c", area*(rest["ops"]-edges+starts), area*(
        rest["edges"]+rest["rows"]-edges-starts)
    yield "outer", "layout_c", 0, area*2*q*q


@lru_cache(maxsize=None)
def _map_refs(step):
    # Count references in the generated expressions. A streamed switch
    # visits every gate once. Packed levels read their local temporaries
    # for free. A += or -= also reads the old output.
    code = signed.maps(step,8,7**step,(1,1,1))
    pack, recover = code.split("void recover")
    before = sum(pack.count(s) for s in ("a[","b0[","x[","y["))
    after = sum(recover.count(s) for s in ("z[","c[","+=","-="))
    assert before == 2*(19,11,65)[step] and after == (32,16,100)[step]
    return before, after


def _tree(c, fused):
    n, depth, u = c["n"], c["depth"], c["signed"]["leaf"]
    if fused:
        layers, _ = signed_fused.schedule(n,depth)
    else:
        layers, _ = signed.schedule(n,depth,(1,1,1))
    parents = calls = 1
    posts = []
    for level,(step,side,gates) in enumerate(layers):
        pre, post = _map_refs(step)
        cells = parents*side**2
        # A packed double level evaluates its outer map at four positions
        # and the inner maps at seven. No extra global arrays connect them.
        splits = 11 if step == 2 else 1
        yield "inputs", f"pack_{level}", 10*splits*cells, pre*cells
        posts.append(("outer", f"recover_{level}", 8*splits*cells, post*cells))
        parents *= 7**(step or 1)
        calls *= 1 if step else 7
        assert parents == calls*gates
    if fused:
        assert parents == 7**(depth-1) and layers[-1][1] == 2*u
        # The last split, all seven products and the four output quadrant
        # expressions read just the two parent tiles and write one result.
        yield "last", "final_split", parents*u*u*(18+7*(2*u-1)), parents*12*u*u
    else:
        assert parents == 7**depth and layers[-1][1] == u
        # Each source-level dot reads both operands u times, even when
        # two rows use the same right scalar. There is one result store.
        yield "last", "dots", parents*u*u*(2*u-1), parents*u*u*(2*u+1)
    yield from reversed(posts)


def _items(n, method):
    if method not in METHODS:
        raise ValueError(f"expected a method in {METHODS}")
    choice, c, prices = _selection(n)
    if method == "bands":
        data = list(_bands(choice,c,prices))
        expected = c["weighted"]["ops"]
    else:
        data = list(_tree(c,method=="signed_fused"))
        expected = c["signed"]["ops"]
    assert sum(ops for _,_,ops,_ in data) == expected
    assert all(ops >= 0 and refs > 0 for _,_,ops,refs in data)
    return data


def detail(n, method):
    """Logical ops and bytes per map stack or kernel, summed over all calls."""
    return {name: dict(ops=ops, bytes=4*refs) for _,name,ops,refs in _items(n,method)}


def stages(n, method):
    """Use the phase boundaries of traffic/block_counts.py, with resume in outer."""
    result = {name:dict(ops=0,bytes=0) for name in STAGES}
    for phase,_,ops,refs in _items(n,method):
        result[phase]["ops"] += ops
        result[phase]["bytes"] += 4*refs
    return result


def counts(n, method):
    """Return dict(ops=..., bytes=...) per resident multiplication."""
    data = stages(n,method)
    return {k:sum(s[k] for s in data.values()) for k in ("ops","bytes")}


def verify(orders=ORDERS):
    for n in orders:
        for method in METHODS:
            parts = detail(n,method)
            assert counts(n,method) == {
                k:sum(s[k] for s in parts.values()) for k in ("ops","bytes")}
        if n == 2048:
            # Other project directories also contain counts.py and traffic.py.
            original = runpy.run_path(str(HERE/"block_counts.py"))["stages"]
            for method in ("signed","signed_fused"):
                assert stages(n,method) == original(1,method)
            expected = original(1,"weighted_fused")
            expected["outer"]["bytes"] += 8*4**2*sum(s["resumes"] for s in _bank(16)["segments"])
            assert expected == stages(n,"bands")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders",type=int,nargs="*")
    parser.add_argument("--record",type=Path,action="append",default=[],
                        help="check a higher.py receipt's plan digest (repeatable)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    orders = args.orders or ORDERS
    verify(orders)
    for f in args.record:
        data = json.loads(f.read_bytes())
        check_bank(data["counts"]["n"],data["bank_sha256"])
    writer = csv.DictWriter(sys.stdout,fieldnames=("n","method","ops","bytes"),lineterminator="\n")
    writer.writeheader()
    for n in orders:
        for method in METHODS:
            writer.writerow(dict(n=n, method=method, **counts(n,method)))
