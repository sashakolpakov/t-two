"""Read the printed supports and count projected joins by explicit point scans."""
from collections import Counter
from itertools import product
from pathlib import Path
import re

import numpy as np

import beyond_six as b
import grid_crossover as g


def arrays(text):
    return re.findall(r"\\begin\{array\}\{[^}]+\}(.*?)\\end\{array\}",text,re.S)


def printed(filename):
    paper = (Path(__file__).resolve().parents[1]/"manuscript"/filename).read_text()
    seven,nine = paper.split(r"\label{seventh}")[1].split(r"\label{nine-grid}")
    masks = lambda data: tuple(sum(1<<int(j) for j in word) for word in data)
    cols = [masks(re.findall(r"(?<=&)\d+",line)) for line in arrays(seven)[0].splitlines() if "&" in line]
    for key,part in (("7-center",cols[:3]),("8-cover",cols[3:])):
        assert tuple(zip(*part,strict=True))==b.GRIDS[key][1]
    flat = masks(re.findall(r"\d{3}",arrays(nine)[0]))
    rows = tuple(zip(flat[::3],flat[1::3],flat[2::3],strict=True))
    assert rows==b.GRIDS["9-wide"][1]
    table = nine.split(r"\begin{tabular}")[1].split(r"\end{tabular}")[0]
    coeff = [tuple(map(int,re.findall(r"\d+",line.split("&",1)[1])))
             for line in table.splitlines() if line.startswith("$")]
    for e in (18,19,24):
        line = re.search(rf"^{e}&(\d+)&(\d+)&(\d+)&(\d+)",nine,re.M)
        t,m,c,v = map(int,line.groups())
        assert m==((1<<e)-1)//(3*t**3)+1 and c==g.point(m,m,m)
        assert v==g.price(1<<e,"9-wide",t)
    return rows,coeff


def verify():
    rows,coeff = printed("balanced-products.tex")
    # The short article prints the order-four circuit instead of the nine-grid tables.
    root = Path(__file__).resolve().parents[1]/"manuscript"
    def programs(name):
        return re.findall(r"\\begin{verbatim}\n([ABC]\n.*?)\\end{verbatim}",
                          (root/name).read_text(),re.S)
    blocks = programs("balanced-products.tex")
    assert len(blocks)==3 and programs("labels.tex")==blocks
    # Enumerate all 262144 words. Ordinary symbols are encoded as 3.
    words = np.indices((4,)*9,dtype=np.int16).reshape(9,-1)
    masks = [np.sum((words==s)*(1<<np.arange(9))[:,None],axis=0) for s in range(3)]
    alive = [[(masks[s]&~row[s])==0 for row in rows] for s in range(3)]
    keep = np.logical_and.reduce([np.logical_or.reduce(x) for x in alive])
    degree = (words==3).sum(axis=0)
    assert tuple(np.bincount(degree[keep],minlength=10))==coeff[0]
    for s,cover in enumerate(("0347","3567","1256")):
        counts = np.zeros(10,dtype=np.int64)
        col = [set(b.bits(row[s])) for row in rows]
        def join(a,bgroup):
            left,left_live = a
            right,right_live = bgroup
            common = left & right
            use = keep & left_live & right_live
            for j in common:
                use &= words[j]==3
            counts[:] += np.bincount(degree[use]-len(common),minlength=10)
            return common,left_live|right_live
        def build(ids):
            if len(ids)==1:
                i, = ids
                return col[i],alive[s][i]
            freq = Counter(j for i in ids for j in col[i])
            pivot = min((j for j in freq if freq[j]<len(ids)),key=lambda j:(-freq[j],j))
            part = {i for i in ids if pivot in col[i]}
            return join(build(part),build(ids-part))
        todo = set(range(27))
        result = None
        for j in map(int,cover):
            group = {i for i in todo if j in col[i]}
            assert group
            todo -= group
            node = build(group)
            result = node if result is None else join(result,node)
        assert not todo and tuple(counts)==coeff[s+1]
    print("Printed supports, 40 coefficients and three cost witnesses agree.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
