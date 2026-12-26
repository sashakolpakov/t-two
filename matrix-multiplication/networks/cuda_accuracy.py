"""Build the offline timing and error comparison from the five centered large trials."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
OUT = HERE / "cuda-accuracy.html"
METHODS = ("cublas", "hs2", "d2", "split", "fused")
ORDERS = {10240: [95101], 20480: [94701, 94702, 94703], 30720: [95102]}


def trials():
    groups = {}
    for n, seeds in ORDERS.items():
        group = []
        for seed in seeds:
            gpu = 0 if n == 20480 else 1
            file = HERE / "results" / f"large-{n}-{seed}-gpu{gpu}.json"
            rec = json.loads(file.read_text())
            if (rec["n"], rec["seed"], rec["kind"], rec["device"], rec["tf32"]) != (
                n, seed, "normal", "NVIDIA RTX A6000", False
            ):
                raise ValueError(f"{file.name} has incorrect run settings")
            if len(rec["order"]) != 5 or any(
                sorted(col) != sorted(METHODS)
                for col in (*rec["order"], *zip(*rec["order"], strict=True))
            ):
                raise ValueError(f"{file.name} has incomplete or unbalanced rounds")
            errors = {k: rec["errors"][k]["relative"] for k in METHODS}
            if not all(0 < x < 1 for x in errors.values()) or errors["fused"] != errors["split"]:
                raise ValueError(f"{file.name} has inconsistent error measurements")
            for clock in ("gpu_ms", "wall_ms"):
                for k in METHODS:
                    values = rec[clock][k]
                    if len(values) != 5 or not all(isfinite(x) and x > 0 for x in values):
                        raise ValueError(f"{file.name} has invalid timings")
            group.append(dict(seed=seed, gpu=rec["gpu_ms"], wall=rec["wall_ms"], errors=errors))
        groups[n] = group
    return groups


def report(groups):
    # This is a retrospective illustration. Eligibility requires every input to pass.
    for n, rows in groups.items():
        eligible = [k for k in METHODS if all(r["errors"][k] <= 3e-5 for r in rows)]
        for clock in ("gpu", "wall"):
            times = {k: [x for r in rows for x in r[clock][k]] for k in eligible}
            fastest = min(times, key=lambda k: median(times[k]))
            wins = sum(all(a < times[k][i] for k in eligible if k != fastest)
                       for i, a in enumerate(times[fastest]))
            print(f"{n} at 3e-5, {clock}: {fastest} ({wins}/{len(times[fastest])} wins)")
            for k in eligible:
                if k == fastest:
                    continue
                pairs = list(zip(times[k], times[fastest]))
                print(f"  vs {k}, median {median(100*(1-b/a) for a,b in pairs):+.2f}%, "
                      f"minimum {min(a-b for a,b in pairs):+.3f} ms")
        for k in ("fused", "d2"):
            errors = [r["errors"][k] * 1e6 for r in rows]
            print(f"  {k} error × 1e6: {min(errors):.6f} to {max(errors):.6f}")


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>How much error can the product tolerate? · T-two</title>
<style>
:root{--ink:#172f35;--teal:#087768;--line:#d7deda;--muted:#526169;--paper:#fffefa}
*{box-sizing:border-box}body{margin:0;background:#f6f5f0;color:var(--ink);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:940px;margin:auto;padding:32px clamp(14px,4vw,46px)}
h1{font:normal clamp(34px,6vw,54px)/1.08 Georgia,serif;letter-spacing:-.04em;margin:0}
h2{font:normal 25px Georgia,serif;margin:25px 0 10px}
p{max-width:78ch}small,.note,footer{font-size:14px;color:var(--muted)}
.controls{display:flex;gap:16px;align-items:center;flex-wrap:wrap;padding:15px 0}select,input{accent-color:var(--teal);font:inherit}
select{padding:5px;border:1px solid var(--line);border-radius:5px;background:var(--paper)}
#limit{width:100%;margin:8px 0}output{font-weight:700;color:var(--teal)}
section{padding:18px clamp(10px,3vw,25px);background:var(--paper);border:1px solid var(--line);border-radius:12px}
#answer{background:#e3f1eb;color:#104f43;padding:14px;border-radius:6px;margin:14px 0;max-width:none}
.scroll{overflow-x:auto}table{font-size:14px;border-collapse:collapse;width:100%;text-align:right}
td,th{padding:9px 7px;border-bottom:1px solid var(--line);white-space:nowrap}th:first-child,td:first-child{text-align:left}
th{font-weight:600}.winner{font-weight:650;color:var(--teal)}.miss{color:var(--muted)}
.time{width:45%;min-width:135px}.bar{display:flex;align-items:center;gap:9px}.track{flex:1;background:#ebefed}
.fill{display:block;height:11px;background:#507d83}.winner .fill{background:var(--teal)}.miss .fill{background:#b9bfbd}
.value{width:4.8em}.note{margin:12px 0 0}footer{margin:24px 0}
</style></head><body><main>
<h1>How much error can the product tolerate?</h1>
<p>Choose a relative error limit for resident FP32 matrix multiplication on an RTX A6000. A method qualifies if it met that limit on every recorded input pair at this order.</p>
<section>
<div class="controls"><label>Order <select id="order"><option value="10240">10,240</option><option value="20480" selected>20,480</option><option value="30720">30,720</option></select></label>
<label>Clock <select id="clock"><option value="gpu">CUDA events</option><option value="wall">Wall time</option></select></label></div>
<label for="limit">Maximum relative Frobenius error <output id="budget" for="limit"></output></label>
<input type="range" id="limit" min="0" max="50" step="0.1" value="30">
<p id="answer" aria-live="polite"></p>
<div class="scroll"><table><thead><tr><th>Method</th><th class="time">Median time (ms)</th><th>Max error × 10⁶</th><th>Meets limit</th></tr></thead><tbody id="results"></tbody></table></div>
<p id="detail" class="note"></p>
</section>
<h2>How to read this comparison</h2>
<p>At 20,480, try limits of 5, 10, 30 and 40 millionths. The fastest qualifying method changes as the limit moves. The two versions of the change of means reduce D2’s error by about one third on these centered Gaussian inputs. They require two extra FP32 matrices.</p>
<p>These are retrospective choices on measured examples. A new matrix, especially one with a nonzero mean or uneven scales, may give much larger errors. The plotted values are observations. They give no worst-case guarantee.</p>
<footer>Each seed produced one input pair and five balanced timing rounds. Both clocks include input maps, batched multiplication and recovery. Wall time includes submission and synchronization. FP64 validation, input generation and transfers fall outside timing. TF32 was disabled. These five records come from the separate accuracy study.</footer>
</main><script type="application/json" id="data">ACCURACY_DATA</script><script>
"use strict";
const by=id=>document.getElementById(id);
const data=JSON.parse(by("data").textContent);
const labels={cublas:"Direct cuBLAS",hs2:"Two-strip Strassen",d2:"D2",split:"D2 + split change",fused:"D2 + fused change"};
function median(a){const x=[...a].sort((a,b)=>a-b);return x[Math.floor(x.length/2)];}
function draw(){
  const runs=data[by("order").value],clock=by("clock").value,limit=Number(by("limit").value);
  by("budget").textContent=limit.toFixed(1)+" × 10⁻⁶";
  const rows=Object.keys(labels).map(k=>{
    const times=runs.flatMap(r=>r[clock][k]),error=Math.max(...runs.map(r=>r.errors[k]))*1e6;
    return {name:labels[k],times,ms:median(times),error,ok:error<=limit};
  }).sort((a,b)=>a.ms-b.ms);
  const qualifies=rows.filter(row=>row.ok),winner=qualifies[0],max=rows[rows.length-1].ms;
  let result="No tested method met this limit on every input.";
  if(winner){
    const wins=winner.times.filter((t,i)=>qualifies.slice(1).every(row=>t<row.times[i])).length;
    result=winner.name+" had the lowest qualifying median at "+winner.ms.toFixed(2)+" ms. ";
    result+=qualifies.length===1?"It alone met the limit.":"It beat every other qualifying method in "+wins+" of "+winner.times.length+" rounds.";
  }
  by("answer").textContent=result;
  by("results").innerHTML=rows.map(r=>'<tr class="'+(r===winner?"winner":r.ok?"":"miss")+'"><td>'+r.name+'</td><td><div class="bar"><div class="track"><span class="fill" style="width:'+100*r.ms/max+'%"></span></div><span class="value">'+r.ms.toFixed(2)+'</span></div></td><td>'+r.error.toFixed(3)+'</td><td>'+(r.ok?'Yes':'No')+'</td></tr>').join("");
  by("detail").textContent="Seeds "+runs.map(r=>r.seed).join(", ")+" · "+runs.length*5+" rounds. Bars start at zero. The test uses unrounded errors.";
}
for(const id of ["order","clock","limit"])by(id).oninput=draw;
draw();
</script></body></html>
'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare the stored page with the data")
    args = parser.parse_args()
    groups = trials()
    report(groups)
    page = PAGE.replace("ACCURACY_DATA", json.dumps(groups, separators=(",", ":"), allow_nan=False))
    if args.check:
        if OUT.read_text() != page:
            raise SystemExit("The accuracy page differs from its generator or five trials")
        print("Verified the accuracy page against all five centered records.")
    else:
        OUT.write_text(page)
