"""Make an inline SVG of paired timings from the six-way records."""
import json
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parent/"six-way"
TEAL = "#006d67"
ORANGE = "#b74c14"
INK = "#18304a"


def label(x, y, text, *, size=16, color=INK, anchor="start", weight=400):
    print(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
          f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')


def x(v):
    return 268 + 51*v


def paired(rows, clock):
    values = [100*(1-g/s) for d in rows for g,s in zip(
        d[clock]["g3"], d[clock]["fixed3"], strict=True)]
    assert len(values) == 24
    return values


def main():
    by_size = {}
    for f in sorted(ROOT.glob("*.json")):
        d = json.loads(f.read_bytes())
        by_size.setdefault(d["n"], []).append(d)
    assert len(by_size) == 8
    print('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 970 562" '
          'font-family="system-ui, sans-serif" role="img">')
    print('<title>Paired time saved by G over three levels of Strassen on Apple M5</title>')
    print('<rect width="970" height="562" fill="white"/>')
    label(26, 36, "Time saved by the 336-product kernel over three-level Strassen", size=23, weight=650)
    label(26, 65, "Apple M5  /  resident FP32  /  24 paired rounds per order  /  positive values favor G", size=16)
    for i in range(8):
        if i % 2 == 0:
            print(f'<rect x="16" y="{118+i*47}" width="938" height="47" fill="#f2f6fa"/>')
    for t in (-2,0,2,4,6,8):
        a = x(t)
        label(a, 107, f"{t}%", anchor="middle", size=14)
        color = "#526b7e" if t == 0 else "#d1dce6"
        print(f'<path d="M{a} 114V495" stroke="{color}" stroke-width="1.5"/>')
    for end,title in [(100,"Order"),(748,"GPU"),(833,"Wall"),(932,"GPU wins")]:
        label(end,107,title,anchor="end",size=15,weight=600)
    for i,(n,rows) in enumerate(sorted(by_size.items())):
        g = paired(rows,"samples_ms")
        l,m,r = quantiles(g, n=4, method="inclusive")
        wall = median(paired(rows,"submit_ms"))
        wins = sum(t > 0 for t in g)
        assert -2 <= min(l,wall) <= max(r,wall) <= 8
        y = 141+i*47
        print(f'<g><title>{n} GPU quartiles {l:.3f}%, {m:.3f}%, {r:.3f}%</title>')
        label(100,y+5,f"{n:,}",anchor="end",weight=600)
        print(f'<path d="M{x(l):.1f} {y-4}H{x(r):.1f}" stroke="#83c9c0" stroke-width="6"/>')
        print(f'<circle cx="{x(m):.1f}" cy="{y-4}" r="6" fill="{TEAL}"/>')
        print(f'<path d="M{x(wall):.1f} {y+2}l6 6 -6 6 -6 -6Z" fill="{ORANGE}"/>')
        label(748,y+5,f"{m:.2f}%",anchor="end",color=TEAL,weight=600)
        label(833,y+5,f"{wall:.2f}%",anchor="end",color=ORANGE,weight=600)
        label(932,y+5,f"{wins}/24",anchor="end")
        print('</g>')
    label(26,520,"Circle and bar show the GPU median and middle 50% of paired savings. Diamond shows the wall median.",size=15)
    label(26,544,"Each pair uses the same inputs and round. The bars describe spread across rounds.",size=15)
    print('</svg>')


if __name__ == "__main__":
    main()
