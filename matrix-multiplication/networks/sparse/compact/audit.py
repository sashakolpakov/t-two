"""Check original inputs, generated source, all paired samples and numerical results."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from statistics import median
import compare,controls,cyclic,transpose,tuned,vertex,variants,bsr_cuda as bsr

HERE=Path(__file__).resolve().parent
BASE={1024:"variants-grid.json",2048:"variants-2048.json"}


def records(name):
    return json.loads((HERE/name).read_bytes())


def verify_row(row,fixture):
    w,seed,method=row["width"],row["seed"],row["method"]
    ctl=row.get("control","batch")
    assert row["inputs"]==fixture["inputs"]
    assert row["entries"]==fixture["entries"]==48*w*w
    assert row["order"]==bsr.orders(seed) and row["errors"]==row["replay"]
    assert set(row["errors"])==set(bsr.METHODS)
    for rel,peak in row["errors"].values():
        assert 0<=rel<2e-4 and 0<=peak<math.inf
    assert row["errors"]["direct"]==fixture["results"][0]["errors"]["direct"]
    for clock in ("gpu_ms","wall_ms"):
        assert set(row[clock])==set(bsr.METHODS)
        for values in row[clock].values():
            assert len(values)==8 and all(0<v<math.inf for v in values)
    if method.startswith("v"):
        vertex.indices(seed)
        code=vertex.source(w//2)
        size=16*12*w*w*4
    else:
        depth=int(method[-1])
        original="two" if depth==2 else "original"
        matched,=[x for x in fixture["results"] if x["method"]==original]
        assert row["errors"]["signed"]==matched["errors"]["signed"]
        size=112*(7**depth)*(w//(1<<depth))**2*4
        if method.startswith("c"):
            cyclic.layout(seed)
            code=cyclic.code(w,depth,int(method[1:])>=10)
        elif method.startswith("t"):
            code=transpose.source(w,depth)
        else:
            code=variants.source(w//2, "two" if depth==2 else "original")
    assert row["workspace"]==size and row["code"]==sha256(code.encode()).hexdigest()
    if ctl.startswith(("paid","free")):
        source=controls.source(w,ctl.endswith("1"))
        assert row["direct_code"]==sha256(source.encode()).hexdigest()
        assert row["direct_extra_bytes"]==(64 if ctl.startswith("free") else 112)*w*w*4


def report():
    allrows=[]
    fixtures={(w,c["seed"]):c for w,file in BASE.items() for c in records("../"+file)["cases"]
              if c["q"]==16 and 2*c["k"]==w}
    suites=[("vertex",compare,["v16","v4","v2"],["batch"],[1024,2048]),
            ("transpose",transpose,["t1","t2"],["batch"],[1024,2048]),
            ("tuned",tuned,["l1","l2"],["batch","lt"],[1024,2048]),
            ("cyclic",cyclic,["c1","c2","c11","c12"],["batch"],[1024,2048]),
            ("controls",controls,["c11"],["paid0","paid1","free0","free1"],[2048]),
            ("controls-small",controls,["c11"],["paid0","paid1"],[1024])]
    for file,module,methods,ctls,widths in suites:
        data=records(file+".json")
        assert data["sources"]==module.pins() and data["card"]=="0" and data["tf32"] is False
        assert data["gpu"]=="NVIDIA RTX A6000"
        assert data["start"]<data["end"]
        if file in ("tuned","cyclic","controls","controls-small"):
            assert data["config"]==list(tuned.CONFIG)
        if file=="vertex":
            compare.check(data)
        groups=defaultdict(list)
        for row in data["cases"]:
            w,seed,method=row["width"],row["seed"],row["method"]
            ctl=row.get("control","batch")
            assert w in widths and method in methods and ctl in ctls
            verify_row(row,fixtures[w,seed])
            groups[w,method,ctl].append(row)
        assert len(groups)==len(methods)*len(ctls)*len(widths)
        for (w,method,ctl),rows in sorted(groups.items()):
            assert [r["seed"] for r in rows]==list(bsr.SEEDS)
            line=dict(file=file+".json",block=w,method=method,control=ctl,rounds=16,
                      signed_workspace=rows[0]["workspace"],direct_workspace=rows[0].get("direct_extra_bytes",0))
            for label in ("gpu","wall"):
                values=compare.summary(rows,label+"_ms")
                for col,v in zip(("direct_ms","signed_ms","saved_pct","wins"),values,strict=True):
                    line[label+"_"+col]=v
                for row in rows:
                    line[f"{label}_{row['seed']}_pct"]=compare.summary([row],label+"_ms")[2]
            for label in bsr.METHODS:
                line[label+"_max_relative"]=max(r["errors"][label][0] for r in rows)
                line[label+"_max_abs"]=max(r["errors"][label][1] for r in rows)
            allrows.append(line)
            print(w,method,ctl,line["gpu_saved_pct"],line["gpu_wins"],line["wall_saved_pct"])
    return allrows


if __name__=="__main__":
    import io
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled")
    rows=report()
    text=io.StringIO()
    writer=csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    file=HERE/"summary.csv"
    if sys.argv[1:]==["--write"]:
        with file.open("x") as stream:
            stream.write(text.getvalue())
    else:
        assert file.read_bytes()==text.getvalue().encode()
    print("Verified",len(rows),"sessions,",16*len(rows),"paired rounds.")
