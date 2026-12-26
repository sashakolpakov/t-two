"""Show the original CUDA crossover and its separate fresh-input replay offline."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from math import isfinite
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "cuda-crossover.html"
METHODS = ("d2", "hs2", "cublas")


def records():
    # Scaling receipts identify the device model. The card index for each
    # larger run is recorded separately in cuda-trials.md and labels.tex.
    files = [(card, 10240, seed, f"cuda-trials/a6000-{card}-{seed}.json")
             for card in (0, 1) for seed in (20261222, 20261223, 20261224)]
    for n, card, seed in ((20480,0,20261222), (20480,1,20261223),
                          (30720,0,20261222), (30720,1,20261226), (40960,0,20261225)):
        files.append((card, n, seed, f"cuda-scaling/n{n}-{seed}.json"))
    for n in (10240, 20480, 40960):
        files.append((0, n, 20261227, f"networks/cuda-replay/n{n}-20261227.json"))
    data = []
    for card, n, seed, path in files:
        raw = (HERE.parent/path).read_bytes()
        replay = path.startswith("networks/cuda-replay/")
        receipt = json.loads(raw)["raw"] if replay else json.loads(raw)
        assert (receipt["device"], receipt["tf32"], receipt["n"], receipt["seed"]) == (
            "NVIDIA RTX A6000", False, n, seed)
        assert sorted(map(tuple,receipt["order"])) == sorted(permutations(METHODS))
        for clock in ("samples_ms","wall_ms"):
            assert set(receipt[clock]) == set(METHODS)
            assert all(len(times) == 6 and all(isfinite(t) and t > 0 for t in times)
                       for times in receipt[clock].values())
        assert set(receipt["relative_frobenius"]) == set(METHODS)
        assert all(0 <= e < 2e-4 for e in receipt["relative_frobenius"].values())
        data.append({"card":card, "sample":"Replay" if replay else "Original",
                     "source":path, "sha256":sha256(raw).hexdigest(), **receipt})
    assert len(data) == 14
    return data


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>D2 on two RTX A6000s · T-two</title>
<style>
:root{color-scheme:light;--bg:#f6f5f0;--panel:#fffefa;--ink:#202d34;--muted:#536168;--line:#d9ddda;--teal:#087768;--orange:#b65b23;--dark:#173b3c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1080px;margin:auto;padding:36px clamp(12px,4vw,54px) 64px}
h1,h2,p{margin:0}h1{font:normal clamp(36px,6vw,62px)/1.08 Georgia,serif;letter-spacing:-.045em;margin:8px 0 12px}h2{font:normal 27px/1.15 Georgia,serif;letter-spacing:-.025em}
.intro{max-width:72ch;color:var(--muted)}.toolbar,.detailhead{display:flex;align-items:center;justify-content:space-between;gap:15px;flex-wrap:wrap}
.toolbar{margin:27px 0 8px}.clock{display:flex;gap:2px;padding:3px;border:1px solid var(--line);border-radius:8px;background:var(--panel)}
button,select,summary{font:inherit;color:inherit}button,select{cursor:pointer}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #1c69ca;outline-offset:2px}
.clock button{border:0;border-radius:5px;font-size:14px;padding:6px 14px;background:transparent}.clock button[aria-pressed=true]{background:var(--dark);color:white}
.chart{background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden;margin:8px 0}
.chartLine{display:grid;grid-template-columns:6.5rem 3.3rem minmax(0,1fr) minmax(0,1fr);align-items:center;gap:14px;padding:7px 16px;width:100%}
.chartLine.head{font-weight:600;color:var(--muted);font-size:12px;background:#efefea;padding-top:11px;padding-bottom:11px}
button.chartLine{border:0;border-top:1px solid var(--line);background:transparent;text-align:left;font-size:15px}
button.chartLine:hover{background:#f1f6f3}button.chartLine[aria-pressed=true]{background:#e5f2ed;box-shadow:inset 4px 0 var(--teal)}button.chartLine:focus-visible{outline-offset:-3px}
.barcell{display:grid;grid-template-columns:minmax(15px,1fr) 4.4em;gap:7px;align-items:center}.percent{text-align:right;font-size:13px;font-weight:600}
.track{height:12px;position:relative;background:#e7ebe8;border-radius:2px}.track:after{content:"";position:absolute;left:20%;top:-2px;bottom:-2px;width:1px;background:#5f6b6a}.bar{position:absolute;top:2px;bottom:2px;border-radius:1px}
.note{color:var(--muted);font-size:13px;margin:7px 0}.detail{margin:26px 0 18px;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:clamp(14px,3vw,26px)}
.detailhead label{font-size:13px;color:var(--muted)}select{margin-left:5px;padding:4px;border:1px solid var(--line);border-radius:4px;background:white}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:18px 0 12px}
.card{padding:12px 14px;background:#f2f4f1;border-radius:8px;border-top:3px solid var(--ink)}.card:first-child{background:#eaf1ef}.card:nth-child(2){border-top-color:var(--teal)}.card:nth-child(3){border-top-color:var(--orange)}
.name{font-size:14px;font-weight:600}.time{font:normal clamp(22px,3.5vw,34px)/1.25 Georgia,serif;margin:4px 0}.unit,.small{font-size:12px;color:var(--muted)}
#summary{line-height:1.55}.overflow{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin:10px 0}
th,td{padding:7px 9px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--line)}th{font-weight:600;color:var(--muted)}th:first-child,td:first-child{text-align:left}
details{margin:14px 0}summary{cursor:pointer;font-size:14px;color:var(--dark);font-weight:600}pre{overflow:auto;max-height:360px;border-radius:6px;background:#eff1ed;padding:12px;font-size:12px}
footer{border-top:1px solid var(--line);margin-top:22px;padding-top:13px;color:var(--muted);font-size:13px}
@media(max-width:610px){main{padding-top:18px}.chartLine{grid-template-columns:3.9rem 1.7rem minmax(0,1fr) minmax(0,1fr);gap:7px;padding:8px}.chartLine.head{font-size:10px}.barcell{display:flex;flex-direction:column-reverse;align-items:stretch;gap:3px}.percent{text-align:left;font-size:12px}.track{height:8px}.bar{inset-block:1px}.cards{gap:5px}.card{padding:6px}.name{font-size:12px}.time{font-size:21px}.unit,.small{font-size:10px}.detail{padding:12px}}
</style></head><body><main>
<header><h1>D2 on two RTX A6000s</h1><p class="intro">The CUDA trials compared unmodified cyclic LITA (D2), two-strip Strassen (HS2) and one direct cuBLAS call on resident FP32 matrices. All three methods ran in each timed round. The replay repeats the same schedules with a fresh input pair per order.</p></header>
<div class="toolbar"><h2>D2 time savings</h2><div class="clock" aria-label="Timing clock"><button id="gpu" type="button" aria-pressed="true">GPU time</button><button id="wall" type="button" aria-pressed="false">Wall time</button></div></div>
<h3>Original measurements</h3>
<div class="chart" id="original" aria-label="Original measurements by order and card"></div>
<h3>Replay with seed 20261227</h3>
<div class="chart" id="replay" aria-label="Replay by order and card"></div>
<p class="note">Select a row to inspect the inputs and rounds. Bars use a common scale from −10% to +40%. A positive saving means D2 finished sooner.</p>
<section class="detail"><div class="detailhead"><h2 id="selected"></h2><label>Input seed <select id="seed"></select></label></div>
<div class="cards" id="cards" aria-label="Median elapsed times and maximum errors"></div>
<p id="summary" aria-live="polite"></p></section>
<h2>Paired rounds</h2><p class="note" id="roundNote"></p>
<div class="overflow"><table><thead><tr><th>Seed</th><th>Round</th><th>Run order</th><th>D2 (ms)</th><th>HS2 (ms)</th><th>cuBLAS (ms)</th></tr></thead><tbody id="rounds"></tbody></table></div>
<details id="sourceDetails"><summary>Raw measurements for this selection</summary><pre id="source"></pre></details>
<footer>TF32 was disabled. CUDA events bracket the entire product, including the linear maps. Wall time includes submission and synchronization. Every seed ran all six method orders once after warmup. Each output was checked against a full FP64 product. The cards shared a host. Both 40,960 measurements used card 0 with one input pair each. The combined plan buffers take 31.14 GiB at that order, excluding validation and library workspace.</footer>
</main><script type="application/json" id="data">RECEIPT_DATA</script>
<script>
"use strict";
const records=JSON.parse(document.getElementById("data").textContent);
const by=id=>document.getElementById(id);
const methods=["d2","hs2","cublas"], label={d2:"D2",hs2:"HS2",cublas:"cuBLAS"};
const groupOf=d=>d.sample+"/"+d.n+"/"+d.card;
const groups=[...new Set(records.map(groupOf))];
let group="Replay/40960/0", clock="samples_ms", seed="all";
const num=n=>n.toLocaleString("en-US"), sign=n=>(n<0?"−":"+")+Math.abs(n).toFixed(2)+"%";
function groupRows(g){return records.filter(d=>groupOf(d)===g);}
function median(a){const x=[...a].sort((u,v)=>u-v),i=Math.floor(x.length/2);return x.length%2?x[i]:(x[i-1]+x[i])/2;}
function savings(rows,control){return rows.flatMap(d=>d[clock].d2.map((t,i)=>100*(1-t/d[clock][control][i])));}
function bar(rows,control){
  const v=median(savings(rows,control)),left=(10+Math.min(v,0))*2,width=Math.abs(v)*2;
  const color=control==="hs2"?"var(--teal)":"var(--orange)";
  return '<span class="barcell"><span class="track" aria-hidden="true"><span class="bar" style="background:'+color+';left:'+left+'%;width:'+width+'%"></span></span><span class="percent">'+sign(v)+'</span></span>';
}
function drawChart(sample){
  const el=by(sample.toLowerCase());
  el.innerHTML='<div class="chartLine head"><span>Matrix order</span><span>Card</span><span>vs two-strip Strassen</span><span>vs direct cuBLAS</span></div>';
  for(const g of groups.filter(g=>g.startsWith(sample+"/"))){
    const rows=groupRows(g),d=rows[0],btn=document.createElement("button");
    btn.className="chartLine";btn.type="button";btn.setAttribute("aria-pressed",String(g===group));
    btn.innerHTML='<strong>'+num(d.n)+'</strong><span>'+d.card+'</span>'+bar(rows,"hs2")+bar(rows,"cublas");
    btn.onclick=()=>{group=g;seed="all";draw();el.querySelector('[aria-pressed=true]').focus({preventScroll:true});};
    el.append(btn);
  }
}
function drawDetail(){
  const all=groupRows(group),rows=seed==="all"?all:all.filter(d=>String(d.seed)===seed),d=rows[0];
  by("selected").textContent=d.sample+" · "+num(d.n)+" × "+num(d.n)+" · Card "+d.card;
  const select=by("seed"); select.replaceChildren();
  if(all.length>1)select.add(new Option("All "+all.length+" inputs","all"));
  for(const r of all)select.add(new Option(String(r.seed),String(r.seed)));
  select.value=all.length===1?String(d.seed):seed;
  const roundCount=rows.reduce((a,r)=>a+r.order.length,0);
  by("cards").innerHTML=methods.map(m=>{
    const times=rows.flatMap(r=>r[clock][m]),error=Math.max(...rows.map(r=>r.relative_frobenius[m]));
    return '<div class="card"><div class="name">'+label[m]+'</div><div class="time">'+num(Number(median(times).toFixed(2)))+' <span class="unit">ms</span></div><div class="small">Max relative error '+error.toExponential(2)+'</div></div>';
  }).join("");
  const results=["hs2","cublas"].map(m=>{const z=savings(rows,m);return label[m]+" ("+z.filter(q=>q>0).length+"/"+z.length+" wins, "+sign(median(z))+" median saving)";});
  by("summary").textContent="D2 against "+results.join(" and ")+".";
  by("roundNote").textContent=rows.length+" input "+(rows.length===1?"pair":"pairs")+" · "+roundCount+" rounds · "+(clock==="samples_ms"?"CUDA event times":"Wall times")+". Cards show median times and maximum relative Frobenius errors over the selected inputs. Savings are the median of 100 × (1 − D2 / control) within rounds.";
  by("rounds").innerHTML=rows.flatMap(r=>r.order.map((o,i)=>'<tr><td>'+r.seed+'</td><td>'+(i+1)+'</td><td>'+o.map(m=>label[m]).join(" → ")+'</td>'+methods.map(m=>'<td>'+r[clock][m][i].toFixed(3)+'</td>').join("")+'</tr>')).join("");
  by("source").textContent=JSON.stringify(rows,null,2);
}
function draw(){
  by("gpu").setAttribute("aria-pressed",String(clock==="samples_ms"));
  by("wall").setAttribute("aria-pressed",String(clock==="wall_ms"));
  drawChart("Original");drawChart("Replay");drawDetail();
}
by("gpu").onclick=()=>{clock="samples_ms";draw();};by("wall").onclick=()=>{clock="wall_ms";draw();};
by("seed").onchange=e=>{seed=e.target.value;drawDetail();};
draw();
</script></body></html>
'''


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable receipt checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="verify the checked-in HTML matches the receipts")
    args = parser.parse_args()
    payload = json.dumps(records(),separators=(",",":"),ensure_ascii=True).replace("<","\\u003c")
    rendered = PAGE.replace("RECEIPT_DATA",payload)
    if args.check:
        if rendered != OUTPUT.read_text():
            raise SystemExit("HTML differs from the receipts or rendering source")
        print("Verified 11 original and 3 replay receipts, 84 paired rounds and the offline page.")
    else:
        OUTPUT.write_text(rendered)
