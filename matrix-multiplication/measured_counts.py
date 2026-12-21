"""Read the original matched measurements and count exactly the circuits timed."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
SIZES = (3072,4096,4608,5120,6144,6656,7168,8192)


def costs(n):
    assert n % 8 == 0
    m = n//8
    s3 = 18*(16+28+49)
    g = 18*16+7*410
    return {name:dict(leaf=m, batch=batch, groups=7, products=7*batch*m**3,
                      linear=maps*m*m, total=(7*batch*(2*m-1)+maps)*m*m)
            for name,batch,maps in (("fixed3",49,s3), ("g3",48,g))}


def compare(n, seeds):
    bills = costs(n)
    rows = []
    for seed in seeds:
        f = HERE/"six-way"/f"{seed}-{n}.json"
        d = json.loads(f.read_bytes())
        assert d["device"] == "Apple M5" and d["n"] == n and d["seed"] == seed+n
        assert not d["mps_allow_reduced_precision"] and not d["metal_fast_math"]
        assert all(sha256((HERE/k).read_bytes()).hexdigest()==v
                   for k,v in d["sources"].items())
        assert len(d["order"]) == 12
        for label, bill in bills.items():
            assert d["stats"][label] == bill
            assert all(order.count(label) == 1 for order in d["order"])
            assert d["errors"][label]["passed"] and d["errors"][label]["entries"] == n*n
        rows.append(d)
    assert rows[0]["inputs"] != rows[1]["inputs"]
    s, g = (bills[v]["total"] for v in ("fixed3","g3"))
    m = n//8
    leaf = (2*m-1)*m*m
    assert s-g == (14*m-1491)*m*m
    limit = 76*s//(100*leaf)
    if n == 8192:
        assert limit == 261 and 100*g > 76*s
    entry = [n,m,s,g,f"{100*(s-g)/s:.6f}",f"{100*(s-336*leaf)/s:.6f}", limit]
    for clock in ("samples_ms","submit_ms"):
        left,right = [[x for d in rows for x in d[clock][k]] for k in ("fixed3","g3")]
        assert len(left) == len(right) == 24 and min(left+right) > 0
        pairs = [100*(1-y/x) for x,y in zip(left,right,strict=True)]
        entry.extend([f"{median(left):.6f}", f"{median(right):.6f}",
                      f"{median(pairs):.6f}", sum(v>0 for v in pairs)])
    return entry


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("n leaf S3_ops G_ops ops_saved_pct zero_map_ceiling_pct max_leaves_for_24pct "
                 "S3_gpu_ms G_gpu_ms gpu_paired_pct gpu_wins_of_24 "
                 "S3_wall_ms G_wall_ms wall_paired_pct wall_wins_of_24".split())
    for n in SIZES:
        out.writerow(compare(n, (381719,573047)))
