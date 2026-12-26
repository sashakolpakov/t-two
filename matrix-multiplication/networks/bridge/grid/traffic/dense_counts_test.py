"""CPU checks of the dense schedules. Run python3 -B dense_counts_test.py."""
import json
import re
from types import SimpleNamespace
import unittest

import dense_counts as dc


class Matrix:
    def __init__(self, n):
        self.shape = (1,n,n)
        self.dtype = "f"
        self.flags = SimpleNamespace(c_contiguous=True)

    def __len__(self):
        return 1


def charge(name, src):
    """Replace a generated CUDA kernel with its per-launch reference count."""
    if name == "fused":
        # A thread owns one square entry in all four parent quadrants.
        refs = sum(src.count(s) for s in ("a[","b[","c["))
        return lambda grid,block,args: refs*block[0]*grid[0]
    active = int(re.search(r"if \(i >= ([0-9]+)ULL",src).group(1))
    if name == "multiply":
        # Dense has exactly one path. Expand only the live loop body.
        path = src.split("if (path")[0]
        u = int(re.search(r"for\(int t=1;t<([0-9]+);",path).group(1))
        first,loop = path.split("#pragma unroll")
        refs = sum(first.count(s)+(u-1)*loop.count(s) for s in ("left[","right["))
        return lambda grid,block,args: active*(refs+src.count("c["))
    assert name.startswith(("pack_", "recover_"))
    bodies = [src] if "switch" not in src else src.split("case ")[1:]
    names = ("a[","b0[","c[","x[","y[","z[","+=","-=")
    bills = [sum(body.count(pat) for pat in names) for body in bodies]
    return lambda grid,block,args: active*bills[args[-1]]


class Trace:
    """Bind the original Python launch list without allocating any matrices."""
    class Buffer:
        def __init__(self,n):
            self.size = n

        def __getitem__(self,slice_):
            return None

    def __init__(self):
        self.refs = 0

    def empty(self, n, dtype):
        return self.Buffer(n)

    def asarray(self, value, dtype):
        assert value == [[0,0,-1,-1]]
        return SimpleNamespace(nbytes=16)

    def RawModule(self, code):
        def get_function(name):
            src = code.split("void "+name+"(")[1].split('extern "C"')[0]
            bill = charge(name, src)
            def visit(grid, block, args):
                self.refs += bill(grid, block, args)
            return visit
        return SimpleNamespace(get_function=get_function)


class Dense(unittest.TestCase):
    def test_signed_launches(self):
        np = SimpleNamespace(float32="f",int32=int)
        for n in dc.ORDERS:
            for name,mod in (("signed",dc.signed),("signed_fused",dc.signed_fused)):
                with self.subTest(n=n,method=name):
                    trace = Trace()
                    depth = dc._selection(n)[1]["depth"]
                    execute,_ = mod.build(trace,np,Matrix(n),Matrix(n),Matrix(n),[[(0,0,0)]],depth)
                    execute()
                    self.assertEqual(4*trace.refs,dc.counts(n,name)["bytes"])

    def test_points(self):
        # Mirror bands.CORE's predicated loads and stores. Invalid lanes
        # make no references. Prove a single owner for every valid entry.
        for u in (4,5,6,7,8,10):
            rh = u if u<=5 else (u+1)//2
            cw = u if u<=8 else 5
            seen = []
            for lane in range(32):
                row,col = divmod(lane,cw)
                for i in range((u+rh-1)//rh):
                    for j in range((u+cw-1)//cw):
                        p,q = row+i*rh,col+j*cw
                        if row<rh and p<u and q<u:
                            seen.append(p*u+q)
                            for k in range(u):
                                self.assertLess(row*cw+k%cw,32)
                                self.assertLess((k%rh)*cw+col,32)
            self.assertEqual(sorted(seen),list(range(u*u)))

    def test_selected_banks(self):
        dc.verify()
        for n in dc.ORDERS:
            for variant in ("higher","pairedfusion"):
                path = dc.HERE.parent/f"{variant}-{n}.json"
                if path.exists():
                    data = json.loads(path.read_bytes())
                    self.assertEqual(data["counts"],dc._selection(n)[1])
                    dc.check_bank(n,data["bank_sha256"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    unittest.main()
