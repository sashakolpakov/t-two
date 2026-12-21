"""Leaf-only timing, including independent FP64 checks. No global map charges."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import numpy as np
import register_leaf as rl
from cycle_trials import cn,rd,cg


def main(n,batch,specs):
    labels = ["mps"] + specs
    layouts = {key:int(key[5]) if len(key)==6 else 0 for key in specs}
    names = {a+str(k) for a in "xy" for k in layouts.values()}
    plan = dict(buffers=dict(a="a",b="b",out=4*batch*n*n,**{key:key for key in names}),
                order=rd.orders(labels,44913,1),warmups=1,methods=dict(mps=[
                    dict(gemm=[n,n,n,batch],buffers=["a","b","out"])]))
    cg.check_memory(4*(3+len(names))*batch*n*n)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        cn.compile_driver(root)
        perm = cn.check_layout(root)
        lanes = np.array([2*i+j for i in perm for j in range(2)])
        for label in specs:
            mode,*opts = label
            code,stage = rl.kernel(n,batch,mode,*map(int,opts))
            stage.update(source=label+".metal",buffers=["x","y","out"])
            stage["buffers"] = ["x"+str(layouts[label]),"y"+str(layouts[label]),"out"]
            (root/stage["source"]).write_text(code)
            plan["methods"][label] = [stage]

        rng = np.random.default_rng(36178)
        t = n//8
        for side,name in enumerate("ab"):
            with (root/name).open("wb") as f:
                for _ in range(batch):
                    mat = rng.standard_normal((n,n),dtype="f4")
                    mat.tofile(f)
                    layout = mat.reshape(t,8,t,8).transpose(0,2,1,3)
                    for k in set(layouts.values()):
                        raw = layout.reshape(t,t,64)[:,:,lanes]
                        if k==0 and not side:
                            raw = raw.swapaxes(0,1)
                        if k>=2:
                            raw = raw.reshape(t,t//2,2,32,2).swapaxes(2,3)
                            if k==3 and not side:
                                raw = raw.swapaxes(0,1)
                        with (root/("xy"[side]+str(k))).open("ab") as q:
                            raw.tofile(q)
        (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
        subprocess.run([str(root/"driver")],cwd=root,check=True)
        d = json.loads((root/"results.json").read_bytes())
        scale = 2*n**3*batch/1e9
        for k in sorted(labels,key=lambda k:rd.median(d["samples_ms"][k])):
            time = rd.median(d["samples_ms"][k])
            print(k,"GPU ms",round(time,3),"equiv TF/s",round(scale/time,3),flush=True)
        def read(name):
            return np.memmap(root/name,dtype="f4",mode="r",shape=(batch,n,n))
        a,b = read("a"),read("b")
        inv = np.argsort(lanes)
        for h in range(batch):
            expected = a[h].astype("f8")@b[h].astype("f8")
            for name in labels:
                m = read(name+".bin")[h]
                if name!="mps":
                    m = m.reshape(t,t,64)[:,:,inv].reshape(t,t,8,8).transpose(0,2,1,3).reshape(n,n)
                err = np.linalg.norm(expected-m)/np.linalg.norm(expected)
                assert err<2e-4,(name,err)
        print("FP64 checks passed")


if __name__=="__main__":
    main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
