"""Render a matched-degree example of the support test with no external libraries."""
from pathlib import Path
from random import Random
from packing import validate


def draw():
    n = 64
    rng = Random(20261222)
    rows, inner, cols = [rng.sample(range(n//2), n//2) for _ in range(3)]
    def cycle(x,y):
        return {(2*x[i//2]+i%2,2*y[j//2]+j%2) for i in range(n) for j in range(n)
                if (j//2-i//2)%(n//2) in (0,1)}
    scalar_rng = Random(20261222)
    def irregular():
        return {(i,j) for i in range(n) for j in scalar_rng.sample(range(n), 4)}
    def addtext(x,y,size,weight,label,color="#153b56"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{label}</text>')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="580" viewBox="0 0 1000 580" font-family="Arial, sans-serif">',
           '<title>Two sparse products with four entries per input row</title>',
           '<rect width="1000" height="580" fill="white"/>']
    addtext(24,36,24,700,"Same input density, different overlap")
    for x,label in zip([280,530,780],["Left support","Right support","Reachable output"]):
        addtext(x,74,17,600,label)
    for i, (label, a, b) in enumerate([("Paired neighbors",cycle(rows,inner),cycle(inner,cols)),
                                         ("Independent rows",irregular(),irregular())]):
        y = 90+245*i
        c = {(r,j) for r,h in a for t,j in b if h==t}
        count = validate(a,b)
        assert len(a)==len(b)==256 and count==(128 if not i else 0)
        color = "#007171" if not i else "#a34222"
        addtext(24,y+36,20,700,label)
        addtext(24,y+68,16,400,"4 entries per input row")
        addtext(24,y+93,16,400,"1,024 paths")
        addtext(24,y+137,21,700,f"{count} disjoint cubes",color)
        addtext(24,y+164,16,400,f"{1024-count:,} products after packing")
        for x,mask in zip([280,530,780],[a,b,c]):
            svg.append(f'<rect x="{x}" y="{y}" width="192" height="192" fill="#f0f3f5"/>')
            shape = "".join(f"M{x+3*j} {y+3*r}h3v3h-3z" for r,j in sorted(mask))
            svg.append(f'<path fill="{color}" d="{shape}"/>')
            addtext(x,y+214,15,400,f"{len(mask)} positions")
    svg.append('</svg>')
    return "\n".join(svg)+"\n"


if __name__=="__main__":
    Path(__file__).with_name("supports.svg").write_text(draw())
