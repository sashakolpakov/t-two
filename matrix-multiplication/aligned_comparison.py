"""Matched arithmetic comparison, including crossings between adjacent orders.

Use --report to regenerate aligned-costs.tsv. The default checks the file.
Standard library only. The reference has exactly the original grid menu.
"""
import csv
from collections import deque
from io import StringIO
from pathlib import Path
import sys

import aligned_maps
from grid_reuse import BILLION, CEILINGS, FIELDS, N, build
from weighted_cover import rim_minimum

SAMPLES = (126,129,146,147,148,149,227,228,229,1690,1694,1800,2256,2304,
           4095,4097,8191,8193,16383,16385,32767,32769,65535)+tuple(range(1024,N+1,1024))


def floors(field,x,y):
    """Retain any optimal old border. Exactly minimize both through 1024."""
    start = 228 if field == "real" else 148
    f,z = x.value,y.value
    if len(f) != N+1 or len(z) != N+1:
        raise ArithmeticError("short table")
    queue = deque()
    low = (BILLION,0)
    for n in range(1,N+1):
        if not (f[n-1] <= f[n] and z[n-1] <= z[n] <= f[n]):
            raise ArithmeticError(("bad core table",field,n))
        diff = f[n]-z[n]
        while queue and queue[-1][0] >= diff:
            queue.pop()
        queue.append((diff,n))
        while 8*queue[0][1] < 7*n:
            queue.popleft()
        if n < start-1:
            continue
        if n <= 1024:
            a,b = rim_minimum(x,n)[0],rim_minimum(y,n)[0]
            if n == start-1:
                if a != b:
                    raise ArithmeticError(("preceding tie",field,n))
                continue
            ppb = BILLION*(a-b)//a
        else:
            ppb = BILLION*queue[0][0]//f[n]
        if ppb <= 0:
            raise ArithmeticError(("missing improvement",field,n))
        low = min(low,(ppb,n))
        if n in CEILINGS:
            print(field, "through", n, "ppb floor and order", low, file=sys.stderr)


def report(reference,revised):
    with Path(__file__).with_name("grid-reuse.tsv").open() as fp:
        old = {(r["field"],int(r["order"])):r for r in csv.DictReader(fp,delimiter="\t")}
    out = StringIO()
    put = csv.writer(out,delimiter="\t",lineterminator="\n").writerow
    put(("field","order","reference","first_reuse","aligned","saved","saving",
         "reference_core","reference_tile","aligned_core","aligned_tile"))
    verified = 0
    for field,x,y in zip(FIELDS,reference,revised,strict=True):
        floors(field,x,y)
        wins = 0
        for n in sorted(set(SAMPLES)|{k for s,k in old if s==field}):
            a,s,b = rim_minimum(x,n)
            c,u,d = rim_minimum(y,n)
            previous = ""
            if (field,n) in old:
                row = old[field,n]
                previous = int(row["revised_grids"])
                if not c <= previous <= a or a != int(row["matched_grids"]):
                    raise ArithmeticError(("previous price",field,n,a,previous,c))
                verified += 1
            if n <= 8192 and n%128==0:
                wins += c<a
            put((field,n,a,previous,c,a-c,f"{(a-c)/a:.8%}",s,b,u,d))
        if wins != 63:
            raise ArithmeticError(("unexpected wins",field,wins))
    if verified != len(old) or verified != 164:
        raise ArithmeticError("incomplete archive comparison")
    return out.getvalue()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",action="store_true")
    args = parser.parse_args()
    data = report(build(N,False),build(N,True,closing=True,menu=aligned_maps))
    if args.report:
        print(data,end="")
    elif data != Path(__file__).with_name("aligned-costs.tsv").read_text():
        raise ArithmeticError("sample prices changed")
