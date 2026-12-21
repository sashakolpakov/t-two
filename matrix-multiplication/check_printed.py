"""Check the printed circuits directly with Python integers. No project imports."""
from collections import Counter
from itertools import product
from pathlib import Path
import re

SOURCE = Path(__file__).resolve().parents[1]/"manuscript"/"balanced-products.tex"


def expand(program):
    """Expand all forms as twice their coefficients, including internal wires."""
    name, *tokens = program.split()
    gates, out = tokens[:tokens.index("=")], tokens[tokens.index("=")+1:]
    wires = [None] + [tuple(2*int(i == j) for j in range(16)) for i in range(16)]
    uses = Counter()

    def read(ref):
        i = int(ref)
        assert 1 <= abs(i) < len(wires)
        uses[abs(i)] += 1
        v = wires[abs(i)]
        return tuple(-x for x in v) if i < 0 else v

    scales = 0
    for token in gates:
        if token[0] in "ht":
            scales += 1
            a = read(token[1:])
            if token[0] == "h":
                assert all(x % 2 == 0 for x in a)
                y = tuple(x//2 for x in a)
            else:
                y = tuple(3*x for x in a)
        else:
            m = re.fullmatch(r"(-?\d+)([+-]\d+)", token)
            assert m
            u, v = map(read, m.groups())
            y = tuple(a+b for a,b in zip(u,v))
        wires.append(y)
    outputs = list(map(read, out))
    assert len(outputs) == 48 and all(any(x) for x in outputs)
    assert set(uses) == set(range(1, len(wires)))
    adds = len(gates) - scales
    assert sum(k-1 for k in uses.values()) == adds + 32
    print(name, "sums", adds, "scales", scales)
    return outputs, (adds, scales)


def circuits():
    text = SOURCE.read_text()
    blocks = re.findall(r"\\begin{verbatim}\n([ABC]\n.*?)\\end{verbatim}", text, re.S)
    assert [s[0] for s in blocks] == list("ABC")
    matrices, counts = zip(*map(expand, blocks))
    assert counts == ((80,36), (88,30), (120,24))
    assert sum(map(sum, counts)) + 32 == 410
    return matrices


def image(x):
    """Return the column line of a rank-one matrix, or None at higher rank."""
    v = next(x[j::4] for j in range(4) if any(x[j::4]))
    h = next(i for i in range(4) if v[i])
    if any(v[h]*x[4*i+j] != v[i]*x[4*h+j] for i,j in product(range(4), repeat=2)):
        return None
    assert all(t % v[h] == 0 for t in v)
    return tuple(t//v[h] for t in v)


def verify(slots):
    # Matrix indices per trace slot are row-major. The third slot consumes C.
    triples = list(zip(*slots, strict=True))
    for a,b,c in product(range(16), repeat=3):
        actual = sum(x[a]*y[b]*z[c] for x,y,z in triples)
        expected = a%4 == b//4 and b%4 == c//4 and c%4 == a//4
        assert actual == 8*int(expected), (a,b,c)
    norms = [[sum(x*x for x in row) for row in slot] for slot in slots]
    weights = [a*b*c for a,b,c in zip(*norms)]
    assert Counter(weights) == {8*64:32, 16*64:16}
    assert sum(weights) == 512*64
    for s, slot in enumerate(slots):
        for right in (False, True):
            for i,j in product(range(4), repeat=2):
                g = 0
                for x, w, n in zip(slot, weights, norms[s]):
                    u = x[i::4] if right else x[4*i:4*i+4]
                    v = x[j::4] if right else x[4*j:4*j+4]
                    assert w % n == 0
                    g += w//n * sum(a*b for a,b in zip(u,v))
                assert g == 64*128*int(i == j)
        rays = set(map(image, slot)) - {None}
        if s == 0:
            required = {(1,1,0,0), (1,-1,0,0), (0,1,1,0), (0,0,1,1)}
        else:
            required = {(1,1,1,1)} | {tuple(int(i == j) for j in range(4)) for i in range(4)}
        assert required <= rays
        indices = ((3,14,5,10), (3,10,7,6,5), (27,1,3,5,2))[s]
        assert [image(slot[i-1]) for i in indices] == sorted(required)
        print("slot", s, "rank-one witnesses", indices)
    print("4096 trace coefficients, 6 Grams, 3 spanning sets, J=512, 410 gates")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify(circuits())
