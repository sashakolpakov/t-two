"""A linear cut before the LITA triangles, ordinary edges and closing terms.

Use the shifted margins without the 2d row restorations. Bring the d sums
u_i into the prefix. In slot zero bring forward the remaining 4d border
scales from the triangle generator. The scaled border replaces the raw one
on the cut. All raw off-diagonal entries with two ordinary indices remain.

Run python3 -B -S lift_prefix.py to trace every suffix at all 28 bases.
Only the margin gates, the scale block and the closing gates need storage.
"""
import corner_gauge
import path_shear
import preweighted_boundary
import transported_maps
import weighted_lita as base


def slot_stats(n, slot, gauge=False):
    """Forward operations, live wires at one base position in one slot."""
    if n not in base.LITA or slot not in (0,1,2):
        raise ValueError("expected a LITA base and slot 0, 1 or 2")
    d = n//2
    saved = corner_gauge.saving(n) if gauge and slot == 0 else 0
    return 14*d*d+(45 if slot == 0 else 37)*d+17-saved, 4*d*d+9*d+9


def prefix(n, gauge=False):
    """Sum of the three forward operation counts and sum of live widths."""
    return tuple(map(sum, zip(*(slot_stats(n,s,gauge) for s in range(3)), strict=True)))


class _Trace:
    """Stream original numbered gates. The cut is a topological reordering.

    Every reference from suffix to prefix must be among the declared outputs.
    The wire numbers and all attached signs stay unchanged. Prefix gates
    moved up from a later stage may read only the initial margin tape.
    """
    def __init__(self, tape, removed, scales, diagonals):
        self.start = self.count = len(tape.gates)
        self.n = tape.n
        self.last = self.n+self.count
        self.removed = removed
        self.scales = scales
        self.diagonals = diagonals
        self.moved = set()
        self.live = set()
        self.weights = []
        self.closing = []
        self.close_start = None
        self.adds = self.mults = 0
        for k,(x,y,c) in enumerate(tape.gates, self.n+1):
            if k in removed:
                continue
            if abs(x) in removed or (y and abs(y) in removed):
                raise ArithmeticError("restored row needed by prefix")
            self.adds += y is not None
            self.mults += y is None

    def __len__(self):
        return self.count

    def __getitem__(self, key):
        if isinstance(key, slice) and key.start == self.start and key.stop == self.start+len(self.weights):
            return self.weights
        if self.start <= key < self.start+len(self.weights):
            return self.weights[key-self.start]
        # cached_edges checks the scales that were already in the margin tape.
        return self.initial[key]

    def index(self, gate, start):
        if start != self.close_start:
            raise ArithmeticError("unexpected center search")
        return start + self.closing.index(gate)

    def read(self, signed):
        k = abs(signed)
        if k in self.removed or not 1 <= k <= self.n+self.count:
            raise ArithmeticError(("invalid dependency", signed))
        if k <= self.last or k in self.moved:
            self.live.add(k)

    def append(self, gate):
        x,y,c = gate
        if self.count < self.weight_end:
            self.weights.append(gate)
        if self.close_start is not None:
            self.closing.append(gate)
        if gate in self.scales or gate in self.diagonals:
            if any(abs(i) > self.last or abs(i) in self.removed for i in (x,y) if i):
                raise ArithmeticError(("moved gate reads suffix", gate))
            self.moved.add(self.n+self.count+1)
            self.adds += y is not None
            self.mults += y is None
        else:
            self.read(x)
            if y is not None:
                self.read(y)
        self.count += 1


def trace(n, slot, gauge=False):
    d = n//2
    tape = base.Tape(n*n)
    if gauge:
        (g,y,rows,cols,cache,shifted),twice,_,_ = corner_gauge.margins(tape,n,slot)
        removed = set()
    else:
        g,y,rows,cols,cache,shifted = transported_maps.margins(tape,n,slot)
        twice = tape.gates[rows[0,0]-tape.n-1][1]
        removed = {rows[k] for k in shifted}
        if len(removed) != 2*d or any(tape.gates[rows[k]-tape.n-1] != (v,twice,None)
                                     for k,v in shifted.items()):
            raise ArithmeticError("unexpected restored rows")
    raw = tape.gates
    if raw[twice-tape.n-1] != (g,None,2):
        raise ArithmeticError("missing doubled origin")
    scales = {(v,None,2-d) for (b,i,j),v in y.items()
              if slot == 0 and (b,i,j) not in cache and i != j and d in (i,j)}
    diagonals = {(y[1,i,i],g,None) for i in range(d)}
    sink = _Trace(tape,removed,scales,diagonals)
    sink.initial = raw
    sink.weight_end = sink.start + (4*d*d if slot == 0 else 0)
    tape.gates = sink
    outputs = 0

    def consume(it):
        nonlocal outputs
        for wire in it:
            sink.read(wire)
            outputs += 1

    consume(base.triangles(d,slot,True,tape,y,cache))
    border = (preweighted_boundary.cached_edges(tape,d,y,cache,sink.start)
              if slot == 0 else {})
    tape.close("triangles")
    start = len(sink)
    consume(path_shear.ordinary(d,slot,tape,g,y,shifted,cols))
    u = range(tape.n+start+1,tape.n+start+1+d)
    tape.close("ordinary")
    sink.close_start = len(sink)
    consume(preweighted_boundary.closing(d,slot,tape,g,y,rows,cols,shifted,twice,u,border))

    # Every off-diagonal, the three corners, d diagonal sums, two origins,
    # 2d shifted rows, two closing rows and all 2(d+1) columns.
    cut = {border.get(key,v) for key,v in y.items()
           if key[1] != key[2] or (key[1] == key[2] == d and key[0] != 1)}
    cut.update((g,twice,*u,*shifted.values(),rows[0,d],rows[3,d],*cols.values()))
    expected_moves = set(u) | {v for v in border.values() if v > sink.last}
    if (sink.moved != expected_moves or len(expected_moves) != d*(5-int(gauge) if slot==0 else 1)
            or sink.live != cut or outputs != base.LITA[n][0]):
        raise ArithmeticError(("wrong interface", n, slot, len(sink.live), len(cut)))
    change = int(gauge and slot == 0)
    stats = (14*d*d+26*d+9+2*change, (19 if slot==0 else 11)*d+8-change*(4*d+1))
    if ((sink.adds,sink.mults) != stats
            or (sink.adds+sink.mults,len(cut)) != slot_stats(n,slot,gauge)):
        raise ArithmeticError(("prefix charge", n, slot))
    return len(sink)-len(removed)


def check(gauge=False):
    from path_prices import steps
    from batch_only import BASES
    prices = {b: a for (_,_,a,*_),(_,_,_,b,j) in zip(steps(closing=True,gauge=gauge),BASES,strict=True)
              if b in base.LITA and not j}
    for n in base.LITA:
        full = sum(trace(n,s,gauge) for s in range(3))
        if full+base.LITA[n][0]-n*n != prices[n]:
            raise ArithmeticError(("suffix charge",n))
        print(n, "prefix cost and width", *prefix(n,gauge), "complete maps", prices[n])


if __name__ == "__main__":
    check()
    check(True)
