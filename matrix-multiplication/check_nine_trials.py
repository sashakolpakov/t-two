"""Rebuild the plans and aggregate saved observations without a GPU."""
from collections import Counter
from hashlib import sha256
import json
import math
from statistics import median

from datetime import datetime
import nine_profile as pr
import nine_trials as tr


def hardware(d, sizes, n):
    assert d["buffer_bytes"] == sizes
    total = sum(sizes.values())
    assert total <= min(d["recommended_max_working_set_bytes"], 2**31)
    assert 25 <= d["free_pct_before"] <= 100
    assert d["device"] == "Apple M5" and d["os"] and d["numpy"]
    assert d["threads_per_threadgroup"] == 256 and d["max_threadgroup_memory_bytes"] == 32768
    assert d["metal_fast_math"] is False and d["mps_allow_reduced_precision"] is False
    assert d["pair_positions"] == [(i&17) | ((i&6)<<1) | ((i&8)>>2) for i in range(32)]
    assert d["build"] == tr.ct.rd.vg.BUILD[:-1] + ["native.mm"]
    assert d["driver_sha256"] == tr.ct.rd.tb.digest(tr.dv.driver_source(False))
    assert d["timing"] == "Last GPU end minus first GPU start including gaps, milliseconds"
    assert d["submit_timing"] == (
        "Monotonic wall milliseconds from command buffer creation through completion")
    t0, t3 = (datetime.fromisoformat(d[x]).timestamp() for x in ("start", "end"))
    t1, t2 = d["measured_start_unix"], d["measured_end_unix"]
    vm = d["vm_samples"]
    assert vm[0][0] <= t0 < t1 < t2 < t3 <= vm[-1][0]
    assert vm[0][1] == 1 and all(math.isfinite(t) and v in (1, 2, 4) for t, v in vm)
    assert all(a[0] < b[0] for a, b in zip(vm, vm[1:]))
    elapsed = sum(map(sum, d["submit_ms"].values()))/1000
    assert -0.001 < t2-t1-elapsed < 1.0


def check(d,n,seed,profile=False):
    module = pr if profile else tr
    plan,text,stats,blocks = module.specification(n,"profile" if profile else "ninegrid",seed)
    assert d["sources"]==module.pins()
    assert d["stats"]==stats and d["order"]==plan["order"]
    assert d["warmups"]==1 and d["integer"]==(n==192)
    digest = tr.ct.rd.tb.digest
    assert d["plan_sha256"]==digest(json.dumps(plan,sort_keys=True))
    assert d["shaders"]=={k:digest(v) for k,v in text.items()}
    inputs = {k:sha256() for k in "ab"}
    for key,panel in tr.panels(n,seed,n==192):
        inputs[key].update(panel)
    assert d["inputs"]=={k:v.hexdigest() for k,v in inputs.items()}
    sizes = dict(plan["buffers"],a=4*n*n,b=4*n*n)
    assert d["buffer_bytes"]==sizes
    assert d["limit"]==tr.ct.rd.sg.LIMIT
    for label in plan["methods"]:
        err = d["errors"][label]
        assert err["entries"]==n*n and err["passed"]
        assert 0<=err["relative_frobenius"]<d["limit"]
        for clock in ("samples_ms","submit_ms"):
            times = d[clock][label]
            assert len(times)==len(plan["order"]) and all(0<x<math.inf for x in times)
    if profile:
        assert d["driver_sha256"]==digest(tr.ct.cn.driver_source(True))
        stamps = d["profile"]["nine"]["times_ms"]
        assert tr.ct.profile_times(blocks,"".join(f"nine {x}\n" for x in stamps))==d["profile"]
    else:
        tr.validate(d,n,seed)
        hardware(d,sizes,n)
        for column in zip(*d["order"],strict=True):
            assert Counter(column)==dict.fromkeys(tr.LABELS,2)


def main():
    print("n,method,rounds,gpu_ms,wall_ms,max_relative_error,nine_over_method,nine_wins")
    for n,seeds in tr.ORDERS.items():
        rows = []
        for seed in seeds:
            d = json.loads((tr.ROOT/f"nine-{n}-{seed}.json").read_text())
            check(d,n,seed)
            rows.append(d)
        for label in tr.LABELS:
            gpu,wall = [[x for d in rows for x in d[key][label]]
                        for key in ("samples_ms","submit_ms")]
            ratios = [a/b for d in rows for a,b in zip(d["samples_ms"]["nine"],
                      d["samples_ms"][label],strict=True)]
            err = max(d["errors"][label]["relative_frobenius"] for d in rows)
            print(f"{n},{label},{len(gpu)},{median(gpu):.6f},{median(wall):.6f},"
                  f"{err:.8g},{median(ratios):.4f},{sum(x<1 for x in ratios)}")
    for n in (1536,3072):
        seed = tr.SEEDS[0]
        d = json.loads((pr.ROOT/f"profile-{n}-{seed}.json").read_text())
        check(d,n,seed,True)
        ref = json.loads((tr.ROOT/f"nine-{n}-{seed}.json").read_text())
        assert d["errors"]["nine"]["sha256"]==ref["warmup_hashes"]["nine"]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main()
