"""Verify sparse schedules, map counts and timing tables using the standard library."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile

import bsr_cuda as bsr
import packing
from supports import draw
HERE = Path(__file__).resolve().parent
NET = HERE.parent
sys.path.insert(0, str(NET/"repro"))
import counts
sys.path.insert(0, str(NET))
from structured_cubes import STRASSEN

RUNS = [("bsr-a6000", 0, 16, [256,1024,2048]),
        ("fixed-n-q32", 1, 32, [1024]),
        ("fixed-n-q128", 1, 128, [256]),
        ("sparser-q24", 0, 24, [2048])]


def coefficients():
    expected = dict(d2=(20,3990,11309,10856,11946),hs2=(8,343,465,465,744))
    with ZipFile(NET/"t-two-repro.pyz") as archive:
        for n, pins in counts.DIGESTS.items():
            raw = [archive.read(f"plans/{n}/{name}") for name in counts.FILES]
            assert [sha256(data).hexdigest() for data in raw] == list(pins)
            plan = json.loads(raw[0])
            for label, code in zip(("d2","hs2"),raw[1:],strict=True):
                side, rank, *charges = expected[label]
                k = n//side
                steps = plan["methods"][label]
                costs = counts.kernels(code.decode(),n,k)
                tally = [0,0,0]
                output_dots = 0
                for step in steps:
                    name = step["name"]
                    if "gemm" in step:
                        batch, height, width = step["gemm"]
                        assert width == k
                        output_dots += batch*height*width
                        continue
                    if name.startswith(("front0","map0","pack_x")):
                        i = 0
                    elif name.startswith(("front1","map1","pack_y")):
                        i = 1
                    else:
                        assert name.startswith(("adj","finish","scatter"))
                        i = 2
                    tally[i] += step["threads"]*sum(costs[name])
                assert tally == [v*k*k for v in charges] and output_dots == rank*k*k
    return expected


def symbolic():
    def scaled(spec):
        # Coefficients of 6400 C / L^2 in the basis (T L, a, b, D).
        s,r,x,y,z = spec
        return [12800*r//s**3, 6400*x//s**2, 6400*y//s**2, 6400*(z-r)//s**2]
    specs = coefficients()
    diff = [x-y for x,y in zip(scaled(specs["hs2"]),scaled(specs["d2"]))]
    assert diff == [2191,-134444,-127196,-87196]
    assert sum(diff[1:]) == -348836
    assert 2*diff[1]+2*diff[2]+3*diff[3] == -784868
    print("Verified D2 and HS2 map charges and the four coefficients of their difference.")


def verify_forms(q,seed):
    # Expand every coefficient including those that cancel across gates.
    a,b,c,groups = bsr.geometry(q,seed)
    paths = {(l,r,o) for g in groups for l,r,o in g}
    positions = {ij:k for k,ij in enumerate(c)}
    assert paths == {(l,r,positions[i,j]) for l,(i,h) in enumerate(a)
                     for r,(t,j) in enumerate(b) if h==t}
    expansion = Counter()
    for l,r,o in paths:
        for x,y,z in STRASSEN:
            for i,h,j in product(range(4),repeat=3):
                if x[i] and y[h] and z[j]:
                    expansion[l,i,r,h,o,j] += x[i]*y[h]*z[j]
    wanted = {(l,2*i+h,r,2*h+j,o,2*i+j):1
              for l,r,o in paths for i,h,j in product(range(2),repeat=3)}
    assert {key:v for key,v in expansion.items() if v} == wanted


def summarize():
    for name,card,q,widths in RUNS:
        data = json.loads((HERE/(name+".json")).read_bytes())
        assert data["sha256"] == sha256((HERE/"bsr_cuda.py").read_bytes()).hexdigest()
        assert data["device"]=="NVIDIA RTX A6000" and data["card"]==str(card) and not data["tf32"]
        cases = data["cases"]
        assert [(r["q"],r["k"],r["seed"]) for r in cases] == list(product([q],widths,bsr.SEEDS))
        for seed in bsr.SEEDS:
            verify_forms(q,seed)
        for k in widths:
            rows = [r for r in cases if r["k"] == k]
            bill = bsr.counts(q,k)
            assert bill["direct_ops"]-bill["signed_ops"] == q*k*k*(8*k-35)
            assert len({tuple(r["inputs"]) for r in rows}) == len(rows)
            for r in rows:
                assert r["order"]==bsr.orders(r["seed"]) and r["warmups"]==2
                assert r["counts"]==bill and r["checked_entries"]==12*q*k*k
                assert r["errors"]==r["replay"] and set(r["errors"])==set(bsr.METHODS)
                for rel, peak in r["errors"].values():
                    assert 0 <= rel < 2e-4 and 0 <= peak < math.inf
            row = dict(card=card,q=q,**bill,rounds=16)
            for clock in ("gpu","wall"):
                values = {}
                for m in bsr.METHODS:
                    values[m] = [t for r in rows for t in r[clock+"_ms"][m]]
                    assert len(values[m])==16 and all(0<t<math.inf for t in values[m])
                    row[f"{clock}_{m}_ms"] = round(median(values[m]),6)
                saves = [100*(1-s/d) for d,s in zip(values["direct"],values["signed"],strict=True)]
                row[clock+"_saved_pct"] = round(median(saves),6)
                row[clock+"_wins"] = sum(t>0 for t in saves)
            for m in bsr.METHODS:
                row[m+"_max_relative"] = max(r["errors"][m][0] for r in rows)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    packing.check()
    assert (HERE/"supports.svg").read_text() == draw()
    symbolic()
    csr = json.loads((HERE/"csr-control.json").read_bytes())
    assert csr['settings']['script_sha256'] == sha256((HERE/"csr_control.py").read_bytes()).hexdigest()
    for record in csr["cases"]:
        n,r = csr["settings"]["order"],csr["settings"]["degree"]
        N,d = record["paths"],record["output_nnz"]
        assert N==n*r*r and d <= N and record["candidate_cubes"] == 0
        print(f"CSR seed {record['seed']}, output count alone allows at most {N-d}/{N} = {100*(N-d)/N:.5f}% products removable.")
    rows = list(summarize())
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = HERE/"summary.csv"
    if args.write:
        path.write_bytes(buf.getvalue().encode())
    assert path.read_bytes() == buf.getvalue().encode()
    print(buf.getvalue())


if __name__ == "__main__":
    main()
