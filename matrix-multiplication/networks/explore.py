"""Run python3 -B -S explore.py to rebuild the standalone local HTML file."""
import json
from math import sqrt
from pathlib import Path
from statistics import median

import heavy

HERE = Path(__file__).resolve().parent
SIZES = (4, 5, 6, 7, 8, 13, 16, 23, 24, 32, 64)


def records(t, order, points):
    rows = []
    for path in sorted((HERE/"results").glob(f"six-{t}-*-normal-*.json")):
        d = json.loads(path.read_text())
        assert d["points"] == points and d["n"] == order*d["k"]
        assert d["device"] == "NVIDIA RTX A6000" and d["kind"] == "normal"
        for mode in ("root", "heavy", "cublas"):
            m = None
            if mode != "cublas":
                w = d["weights"][mode]
                m = abs(w[0])
                assert tuple(w) == heavy.medium(t, m)
            rows.append([d["seed"], d["n"], mode, m, d["errors"][mode]["relative"],
                         median(d["wall_ms"][mode])])
    return rows


def curves():
    data = {}
    for t in SIZES:
        q, r, *_ = heavy.cost(t)
        assert q == 2*t*t
        assert r == sum(a*(t-1)**i for i,a in enumerate((16,168,372,312,114,18,1)))
        points = []
        for m in range(1+t%2, t, 2):
            w = heavy.medium(t, m)
            assert sum(w) == 0 and len(w) == t+2
            energy = heavy.term_energy(w, heavy.gpu_sign, exact=True)
            points.append(dict(m=m, rho=sqrt(energy/q**3), E=heavy.envelope(w),
                               plus=w[3:].count(1), minus=w[3:].count(-1)))
        data[t] = dict(order=q, count=r, points=points, runs=records(t,q,r))
    assert sum(len(d["points"]) for d in data.values()) == 99
    return data


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Weights in the six-label cycle · t-two</title>
<style>
:root{--ink:#162f38;--soft:#4e646a;--line:#d3dcd9;--teal:#006f68;--rust:#a3421a;--paper:#f7f7f2}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1110px;margin:auto;padding:38px 26px}
h1,h2,p{margin:0}h1{font:normal clamp(32px,5vw,52px)/1.15 Georgia,serif;margin:8px 0 12px}
h2{font-size:18px;font-weight:650}p{color:var(--soft);max-width:82ch}
.tag{font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:700;color:var(--teal)}
.controls{display:grid;grid-template-columns:auto 1fr auto;align-items:center;gap:24px;padding:17px 20px;background:var(--ink);border-radius:14px;color:white;margin:24px 0 16px}
select,button{font:inherit;color:inherit;cursor:pointer;border-radius:7px;padding:5px 11px;background:white;border:1px solid var(--line)}
select{margin-left:7px;color:var(--ink)}button:hover{background:var(--paper)}
:focus-visible{outline:3px solid #d89e39;outline-offset:3px}
.slider{display:grid;align-items:center;grid-template-columns:75px 1fr}
input{width:100%;accent-color:#83dace;cursor:pointer;margin:0}
#product{font-size:14px;color:#daf1ec}#product b{color:white}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:16px}
article,section{padding:20px;background:#fff;border:1px solid var(--line);border-radius:14px;min-width:0}
article{color:var(--teal)}article+article{color:var(--rust)}
.big{font:38px/1.15 Georgia,serif}.metric,.foot,.weight{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
.metric span,.foot{font-size:14px}.foot span{color:var(--soft)}.foot button{font-weight:600}
svg{width:100%;display:block;margin:4px 0;cursor:crosshair;touch-action:pan-y}
svg text{font:14px system-ui,sans-serif;fill:var(--soft)}
section{margin-top:16px}.weight{justify-content:flex-start;margin:8px 0}
code{font-size:15px;color:var(--ink);background:#e9f5f2;padding:6px 8px;border-radius:6px}
.note{margin-top:8px;font-size:15px}.math{font-family:Georgia,serif;font-size:1.08em}
details{margin-top:14px}summary{cursor:pointer;font-weight:600}details p{margin-top:8px}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;text-align:right}th,td{padding:7px 10px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
th{color:var(--soft)}tr.hit{background:#e9f5f2}
.scroll{overflow:auto;margin-top:10px}
footer{color:var(--soft);font-size:13px;margin-top:20px}
@media(max-width:800px){main{padding:22px 13px}.charts{grid-template-columns:1fr}.controls{grid-template-columns:auto 1fr;gap:12px}#product{grid-column:1/-1}article,section{padding:15px}.slider{grid-template-columns:65px 1fr}}
</style>
</head>
<body>
<main>
<header><div class="tag">t-two &nbsp; / &nbsp; Six-label cycle</div>
<h1>One product, different weights</h1>
<p>Changing <i>m</i> leaves the exact matrix product and the number of block multiplications unchanged. See how the same choice affects two different measures of sensitivity.</p></header>
<noscript>Enable JavaScript to explore the embedded data. No network connection is needed.</noscript>
<div class="controls">
<label>Size <i>t</i> <select id="size"></select></label>
<label class="slider"><span><i>m</i> = <b id="chosen"></b></span><input type="range" min="0" step="1" id="pick" aria-label="Weight magnitude m"></label>
<div id="product"></div>
</div>
<div class="charts">
<article><h2>RMS amplification &nbsp;ρ</h2>
<div class="metric"><strong class="big" id="rho"></strong><span id="rhoScale"></span></div>
<svg id="rhoPlot" viewBox="0 0 450 220" role="img" aria-label="RMS amplification by weight"></svg>
<div class="foot"><button id="rhoMin"></button><span id="rhoDelta"></span></div>
</article>
<article><h2>Absolute path bound &nbsp;E</h2>
<div class="metric"><strong class="big" id="E"></strong><span id="EScale"></span></div>
<svg id="EPlot" viewBox="0 0 450 220" role="img" aria-label="Absolute path bound by weight"></svg>
<div class="foot"><button id="EMin"></button><span id="EDelta"></span></div>
</article>
</div>
<section>
<h2>Weights on each label</h2>
<div class="weight" aria-live="polite"><code id="special"></code><span id="ordinary"></span></div>
<p class="note">The weights must sum to zero. Choose a positive <i>m</i> no larger than <i>t</i> − 1 with the same parity as <i>t</i> − 1. Each dot is one such choice. Select a dot or use the slider. Lines only guide the eye.</p>
<details open><summary>Why the minima can differ</summary>
<p><b>ρ</b> gives the relative root mean square error per unit of independent relative noise on the point products. It assumes independent centered input entries of unit variance and exact linear maps. At large <i>t</i>, the competing terms scale as <span class="math">t/m² + m²/t</span>. Magnitudes near the square root of <i>t</i> keep both small.</p>
<p><b>E</b> adds absolute contributions before cancellation and takes the largest total over output entries. For inputs bounded by one and relative changes in path coefficients bounded by <i>ε</i>, the absolute error per entry is at most <i>εE</i>. Its order is <span class="math">t⁵/m³</span>. The exact finite curve need not decrease at every step.</p>
<p>Both curves use the full six-label cycle and the signs of the GPU implementation. We evaluate finite sums at each dot. Neither curve predicts elapsed time or bounds all floating-point errors.</p>
</details>
<details><summary>All choices for this size</summary>
<div class="scroll"><table><thead><tr><th>m</th><th>ρ</th><th>E</th><th>+1 count</th><th>−1 count</th></tr></thead><tbody id="rows"></tbody></table></div>
</details>
</section>
<section>
<h2>Separate hardware measurements</h2>
<p id="hardware" class="note"></p>
<div class="scroll" id="measured"><table>
<thead><tr><th>Seed</th><th>Matrix order</th><th>Method</th><th>m</th><th>Relative error</th><th>Wall time (ms)</th></tr></thead>
<tbody id="trials"></tbody></table></div>
</section>
<footer>Alexander Kolpakov · t-two &nbsp; / &nbsp; Computed with heavy.py · 99 weight choices · All data embedded</footer>
</main>
<script>
const data = DATA_TOKEN
const $ = id => document.getElementById(id)
const size = $('size'), pick = $('pick')
const fmt = (n,precision=5) => n.toLocaleString('en-US',{maximumSignificantDigits:precision})
const small = n => n>=1e6 ? n.toExponential(2) : fmt(n,4)
const best = (a,k) => a.reduce((b,e,i) => e[k] < a[b][k] ? i : b,0)
function chart(a,k,i){
  const values=a.map(p=>p[k]), b=best(a,k), low=values[b], high=Math.max(...values)
  const log=high/low>6
  const f=x=>log?Math.log10(x):x
  const span=f(high)-f(low), lo=f(low)-span*.08, hi=f(high)+span*.08
  const X=j=>85+345*j/(a.length-1), Y=v=>16+156*(hi-f(v))/(hi-lo)
  const label=(x,y,s,pos='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+pos+'">'+s+'</text>'
  let svg=''
  for(let j=0;j<=4;j++){
    const u=f(low)+span*j/4, v=log?10**u:u, y=Y(v)
    svg+='<path d="M85 '+y+'h345" stroke="#dee6e2"/>'+label(76,y+5,small(v),'end')
  }
  const step=Math.max(1,Math.ceil((a.length-1)/8))
  for(let j=0;j<a.length;j++)if(j===a.length-1 || (j%step===0 && a.length-1-j>=step*.75))
    svg+=label(X(j),193,a[j].m)
  svg+=label(257,216,'m')
  svg+='<path d="M'+X(i)+' 10V174" stroke="currentColor" stroke-dasharray="3 4" opacity=".65"/>'
  svg+='<polyline points="'+values.map((v,j)=>X(j)+','+Y(v)).join(' ')+'" stroke="currentColor" stroke-width="2" fill="none"/>'
  for(let j=0;j<a.length;j++){
    svg+='<circle cx="'+X(j)+'" cy="'+Y(values[j])+'" r="'+(i===j?6:3.7)+'" fill="currentColor" stroke="white"><title>m = '+a[j].m+' · '+fmt(values[j],8)+'</title></circle>'
  }
  $(k+'Plot').innerHTML=svg
  $(k+'Scale').textContent=log?'Log scale':'Linear scale'
  $(k).textContent=fmt(values[i])
  $(k+'Min').textContent='Minimum at m = '+a[b].m
  $(k+'Min').onclick=()=>select(b)
  $(k+'Delta').textContent=i===b?'Minimum selected':fmt(values[i]/low,4)+'× minimum'
}
const row=(cells,hit)=>'<tr class="'+(hit?'hit':'')+'">'+cells.map(v=>'<td>'+v+'</td>').join('')+'</tr>'
function select(i){
  const d=data[size.value], a=d.points, p=a[i], m=p.m
  pick.value=i
  pick.setAttribute('aria-valuetext','m = '+m)
  $('chosen').textContent=m
  $('product').innerHTML='<b>'+fmt(d.order,12)+'</b> blocks per side · <b>'+fmt(d.count,12)+'</b> products'
  chart(a,'rho',i)
  chart(a,'E',i)
  $('special').textContent='w = (−'+m+', −'+m+', +'+m+', …)'
  const copies=n=>n+(n===1?' copy of ':' copies of ')
  $('ordinary').textContent='then '+copies(p.plus)+'+1 and '+copies(p.minus)+'−1'
  $('rows').innerHTML=a.map((v,j)=>row([v.m,fmt(v.rho,9),fmt(v.E,9),v.plus,v.minus],i===j)).join('')
  $('hardware').textContent=d.runs.length?'RTX A6000, resident FP32 Gaussian matrices. Each row gives the relative Frobenius error against FP64 and the median wall time for one input pair. Highlighting marks measured choices of m. Direct cuBLAS provides a speed comparison.':'No GPU trial at this size. Select t from 4 through 8 to inspect the measured input pairs.'
  $('measured').hidden=!d.runs.length
  $('trials').innerHTML=d.runs.map(([seed,n,mode,w,e,ms])=>
    row([seed,fmt(n),mode==='cublas'?'cuBLAS':mode,w??'—',e.toExponential(3),ms.toFixed(3)],w===m)).join('')
}
function reset(){
  const a=data[size.value].points
  pick.max=a.length-1
  select(best(a,'rho'))
}
for(const t of Object.keys(data))size.add(new Option(t,t))
size.value='8'
size.onchange=reset
pick.oninput=()=>select(Number(pick.value))
for(const k of ['rho','E']){
  const plot=$(k+'Plot')
  plot.onclick=event=>{
    const x=event.target.ownerSVGElement||plot
    const pt=new DOMPoint(event.clientX,event.clientY).matrixTransform(x.getScreenCTM().inverse())
    select(Math.round(Math.max(0,Math.min(1,(pt.x-85)/345))*Number(pick.max)))
  }
}
reset()
</script>
</body>
</html>
"""


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    html = PAGE.replace("DATA_TOKEN", json.dumps(curves(), separators=(",", ":"), allow_nan=False))
    (HERE/"explore.html").write_text(html, encoding="utf-8")
