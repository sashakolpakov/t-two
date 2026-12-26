"""Render the checked block-sparse trials as a standalone, script-free comparison."""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Block width and CUDA time · T-two</title>
<style>
:root{font:16px/1.5 system-ui;color:#202d34;background:#f6f5f0;--edge:#d7dcd6;--win:#007567;--loss:#a94024}
body{margin:2rem auto;max-width:900px;padding:0 1rem;font-variant-numeric:tabular-nums}
h1{font:normal clamp(30px,5vw,47px)/1.1 Georgia,serif;letter-spacing:-.035em;margin:.45em 0}
p{max-width:80ch}header{font-size:.8rem;font-weight:bold;letter-spacing:.12em;color:var(--win)}
h2{font-size:1.06rem;margin:1.4rem 0 .45rem}
label{padding:.3em .6em;cursor:pointer}input{accent-color:var(--win)}
input:checked+label{background:#dbece6;color:#224c41;border-radius:.3em}
details{background:#fffefa;border:1px solid var(--edge);border-top:none}
summary{cursor:pointer;padding:.55em .75em}
summary:hover,details[open] summary{background:#eef1ec}
summary::marker{color:#506669}
small{color:#536168}summary small{margin-left:.4em}
.line{display:grid;grid-template-columns:5.8em 1fr 5.8em 4em;align-items:center;font-size:.88rem;gap:.5em}
.axis,.line{padding:.08em .1em}.axis{display:flex;justify-content:space-between;color:#536168;font-size:.82em;border-bottom:1px solid var(--edge)}
.rail{background:#efeee9;height:.73em;position:relative}
.rail:before{content:'';position:absolute;left:50%;height:145%;top:-22%;width:1px;background:#65767c}
.bar{height:100%;background:currentColor;position:absolute}
.win{color:var(--win)}.loss{color:var(--loss)}
.line b,.line small{text-align:right}
#gpu:checked~main .wall,#wall:checked~main .gpu{display:none}
.info{font-size:.88rem;padding:0 1rem .8rem;overflow-wrap:anywhere}
.info p{margin:.45em 0}
footer{padding:1em 0;font-size:.85rem;color:#536168}
@media(max-width:500px){body{padding:0 .6rem}.line{font-size:.75rem;gap:.28em;grid-template-columns:4.9em 1fr 5em 3.5em}summary{padding:.5em}summary small{font-size:.76rem}}
</style>
<header>T-TWO &nbsp; / &nbsp; RTX A6000 &nbsp; / &nbsp; FP32</header>
<h1>When do fewer products save time?</h1>
<p>Both sides have 87.5% zeros. Direct multiplication skips every missing block.
Each signed circuit competes with a fresh timing of that control. Positive values
show time saved. Open a width for operation counts, timings, memory and error.</p>
<input type="radio" name="clock" id="gpu" checked><label for="gpu">GPU time</label>
<input type="radio" name="clock" id="wall"><label for="wall">Wall time</label>
<main>
"""
END = """</main>
<footer>Each method has 16 paired rounds on two Gaussian input pairs. The bars show the median
of the time saved within pairs. Timings include both maps and the products, with inputs and
buffers already on the GPU. Errors are maximum relative Frobenius errors against FP64.
The 4,096 one-level result comes from the earlier trial with matching input hashes.
The two depths were timed separately. Results apply to this 16-group support and these sampled widths.</footer>
</html>
"""


def lines(row, name, limit):
    parts = []
    for clock in ("gpu", "wall"):
        pct = float(row[clock+"_saved_pct"])
        length = abs(pct)*50/limit
        assert length <= 50
        left = 50-length if pct < 0 else 50
        color = "win" if pct > 0 else "loss"
        parts.append(f'<span class="line {clock}"><span>{name}</span>'
                     f'<span class="rail"><span class="bar {color}" style="left:{left:.4f}%;width:{length:.4f}%"></span></span>'
                     f'<b class="{color}">{pct:+.2f}%</b><small>{row[clock+"_wins"]}/16</small></span>')
    return "".join(parts)


def details(row, name):
    def time(clock):
        direct = float(row[clock+"_direct_ms"])
        candidate = float(row[clock+"_candidate_ms"])
        return (f'<span class="{clock}">{candidate:.3f} ms against {direct:.3f} ms for direct. '
                f'Savings on the two inputs were {float(row[clock+"_20261222_pct"]):+.2f}% '
                f'and {float(row[clock+"_20261223_pct"]):+.2f}%.</span>')
    return (f'<p><b>{name}</b> · {float(row["ops_saved_pct"]):.2f}% fewer operations · '
            f'{int(row["workspace_bytes"])/2**30:.2f} GiB extra<br>{time("gpu")}{time("wall")} '
            f'Relative error {float(row["signed_max_relative"]):.3g} against '
            f'{float(row["direct_max_relative"]):.3g} for direct.</p>')


def render():
    rows = {}
    with (HERE/"variants.csv").open() as f:
        for r in csv.DictReader(f):
            rows.setdefault(int(r["block"]), {})[r["method"]] = r
    result = [PAGE]
    names = {"original":"1 level","two":"2 levels","views":"Views"}
    for section, limit, large in (("Around the crossover", 35, True), ("Smaller blocks", 130, False)):
        result.append(f'<h2>{section}</h2><div class="axis"><span>−{limit}% · slower</span>'
                      f'<span>0</span><span>+{limit}% · faster &nbsp; / &nbsp; wins</span></div>')
        for block, trial in rows.items():
            if (block >= 2048) != large:
                continue
            assert {"original","two"} <= trial.keys()
            result.append(f'<details><summary><b>Block {block:,}</b><small>Order {16*block:,}</small>')
            result.extend(lines(trial[k], v, limit) for k,v in names.items() if k in trial)
            result.append('</summary><div class="info">')
            result.extend(details(trial[k], v) for k,v in names.items() if k in trial)
            result.append('</div></details>')
    return "\n".join(result+[END])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    out = HERE/"comparison.html"
    page = render()
    if args.write:
        out.write_text(page)
    if out.read_text() != page:
        raise SystemExit("The comparison does not match variants.csv")
