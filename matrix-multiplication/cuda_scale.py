"""Scale every block and strip in an exported 10240 CUDA schedule."""
import json
from pathlib import Path
import re
import sys


def scale(n):
    if n != 40960 and (not 10240 <= n <= 30720 or n % 2560):
        raise ValueError(n)
    root=Path(str(n))
    root.mkdir(exist_ok=True)
    def area(x):
        value,r=divmod(x*n*n,10240**2)
        assert not r
        return value
    plan=json.loads(Path("plan.json").read_text())
    plan["buffers"]={k:area(v) for k,v in plan["buffers"].items()}
    for label,steps in plan["methods"].items():
        side=512 if label=="d2" else 1280
        width=side*n//10240
        s=Path(label+".cu").read_text()
        s=s.replace(f"(i/{side})*10240+i%{side}",f"(i/{width})*{n}+i%{width}")
        assert s.count("[")==len(re.findall(r"\[[ij]\+\d+u\]",s))
        def address(m):
            x=int(m[2])
            if m[1]=="j" and not adj:
                row,col=divmod(x,10240)
                assert row%side==col%side==0
                x=(row//side*n+col//side)*width
            else:
                assert x%(side*side//2)==0
                x=area(x)
            return f"[{m[1]}+{x}u]"
        parts=s.split('extern "C"')
        for i in range(1,len(parts)):
            adj="void adj" in parts[i]
            parts[i]=re.sub(r"\[([ij])\+(\d+)u\]",address,parts[i])
        (root/(label+".cu")).write_text('extern "C"'.join(parts))
        for step in steps:
            if "gemm" in step:
                b,m,k=step["gemm"]
                step["gemm"]=[b,m*n//10240,width]
            else:
                step["threads"]=area(step["threads"])
                assert step["threads"]%128==0
                if "params" in step:
                    step["params"]=list(map(area,step["params"]))
    (root/"plan.json").write_text(json.dumps(plan,sort_keys=True))
    runner=Path("cuda_trials.py").read_text().replace("n=10240",f"n={n}")
    (root/"cuda_trials.py").write_text(runner)


if __name__=="__main__":
    scale(int(sys.argv[1]))
