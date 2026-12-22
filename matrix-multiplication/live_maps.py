"""Shorten live ranges in the generated pointwise suffix and final transpose.

The input and output buffers of each of these kernels are disjoint, and
each destination is written once in a kernel. A += reads the previous
dispatch's value. Never reorder dispatches or individual expressions.
"""
from math import isqrt
import re


KERNEL = re.compile(r"kernel void (map[01]_\d+|adj\d+|finish)\([^{}]*\{[^{}]*\}")
DEFINE = re.compile(r"\s*float(?:2|4)?\s+([uw]\d+)\s*=")
WIRE = re.compile(r"\b[uw]\d+\b")
ADDRESS = re.compile(r"\b(\w+)\[([ij])\+(\d+)u\]")


class Graph:
    def __init__(self, text):
        lines = text[:-1].splitlines(keepends=True)
        start = next(i for i, line in enumerate(lines) if DEFINE.match(line))
        self.prefix = "".join(lines[:start])
        self.lines = lines[start:]
        self.deps, self.masks, self.stores = [], [], []
        self.loads = set()
        defined, reads, writes = {}, set(), set()
        for i, line in enumerate(self.lines):
            lhs, rhs = line.strip().split("=")
            args = tuple(defined[w] for w in WIRE.findall(rhs))
            mask = 0
            for a in args:
                mask |= self.masks[a]
            var = DEFINE.match(line)
            if var:
                key = var[1]
                if key in defined:
                    raise ValueError("duplicate definition")
                defined[key] = i
                if key.startswith("u"):
                    load = ADDRESS.fullmatch(rhs.removesuffix(";"))
                    if not load or args:
                        raise ValueError("expected a simple input load")
                    reads.add(load[1])
                    mask = 1 << len(self.loads)
                    self.loads.add(i)
                elif not args or "[" in rhs:
                    raise ValueError("expected a pure expression")
            else:
                addr = ADDRESS.fullmatch(lhs.rstrip("+"))
                if not addr or not args or "[" in rhs or addr.groups() in writes:
                    raise ValueError("expected one store per destination")
                writes.add(addr.groups())
                self.stores.append(i)
            self.deps.append(args)
            self.masks.append(mask)
        if not writes or not reads or any(w[0] in reads for w in writes):
            raise ValueError("expected distinct input and output pointers")
        self.original = list(range(len(self.lines)))

    def greedy(self):
        """Prefer stores needing the fewest new loads. Ties keep source order."""
        pending = self.stores.copy()
        used = 0
        while pending:
            v = min(pending, key=lambda i: (self.masks[i] & ~used).bit_count())
            pending.remove(v)
            used |= self.masks[v]
            yield v

    def schedule(self, stores):
        issued, order = set(), []

        def emit(i):
            if i not in issued:
                for j in self.deps[i]:
                    emit(j)
                issued.add(i)
                order.append(i)

        for i in stores:
            emit(i)
        return order

    def peak(self, order):
        """Maximum simultaneously live source temporaries, excluding addresses."""
        live, peak = set(), 0
        for i in reversed(order):
            live.discard(i)
            live.update(self.deps[i])
            peak = max(peak, len(live))
        if live:
            raise ValueError("use before definition")
        return peak

    def advance(self, order, ahead):
        loads = [i for i in order if i in self.loads]
        out = []
        issued = needed = 0
        for i in order:
            if i in self.loads:
                needed += 1
                stop = min(needed+ahead, len(loads))
                out.extend(loads[issued:stop])
                issued = stop
            else:
                out.append(i)
        return out

    def render(self, ahead):
        choices = self.schedule(self.stores), self.schedule(self.greedy())
        best = min(choices, key=self.peak)
        order = self.advance(best, ahead)
        if self.peak(order) > self.peak(best)+ahead:
            raise ArithmeticError("load lookahead bound")
        if self.peak(order) > self.peak(self.original):
            order = min(best, self.original, key=self.peak)
        if sorted(order) != self.original:
            raise ArithmeticError("schedule lost or duplicated statements")
        return self.prefix + "".join(self.lines[i] for i in order) + "}"


def reorder(code, ahead=8):
    """Reschedule generated scalar maps without touching front or leaf code."""
    if not isinstance(ahead, int) or ahead < 0:
        raise ValueError("expected a nonnegative lookahead")
    result, count = KERNEL.subn(lambda m: Graph(m[0]).render(ahead), code)
    if not count:
        raise ValueError("no generated map kernels")
    return result


def verify(before, after, stages, space, n):
    """Check the statement permutation, use order, liveness and buffer bounds.

    Supply the unaliased plan and scratch bytes from the generator. This
    assumes the original in-tile index permutations, whose code must stay
    byte-identical. Return peak live name counts by kernel before and after.
    """
    if not __debug__:
        raise RuntimeError("enable assertions for verification")
    assert KERNEL.sub("", before) == KERNEL.sub("", after)
    plans = {s["name"]: s for s in stages if "name" in s}
    sizes = dict(space, out=4*n*n)
    peaks = {}
    for a, b in zip(KERNEL.finditer(before), KERNEL.finditer(after), strict=True):
        name = a[1]
        assert name == b[1] and name not in peaks
        old, new = Graph(a[0]), Graph(b[0])
        assert old.prefix == new.prefix and sorted(old.lines) == sorted(new.lines)
        p, q = old.peak(old.original), new.peak(new.original)
        assert q <= p
        peaks[name] = p, q
        stage = plans[name]
        args = re.findall(r"device (?:const )?float \*(\w+)", new.prefix)
        assert len(set(stage["buffers"])) == len(args)
        bindings = dict(zip(args, stage["buffers"], strict=True))
        area = stage["threads"]
        k = isqrt(area)
        assert k*k == area and n % k == 0
        for pointer, coord, raw in ADDRESS.findall(b[0]):
            offset = int(raw)
            if name == "finish" and coord == "j":
                row, col = divmod(offset, n)
                assert row % k == col % k == 0 and row+k <= n and col+k <= n
                end = offset+(k-1)*n+k
            else:
                assert offset % area == 0
                end = offset+area
            assert 4*end <= sizes[bindings[pointer]]
    assert set(peaks) == {s for s in plans if s.startswith(("map", "adj", "finish"))}
    return peaks


if __name__ == "__main__":
    import compact_wide
    import fragment_cut

    for n in (8192, 9216, 10240):
        code, stages, space, _ = (fragment_cut.method("early", n) if n == 8192
                                  else compact_wide.build(n//1024, 512, True))
        for ahead in (0, 8):
            peaks = verify(code, reorder(code, ahead), stages, space, n)
            print(n, "ahead", ahead, "kernels", len(peaks),
                  {s: peaks[s] for s in ("map0_0", "adj0", "finish")})
