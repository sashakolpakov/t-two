"""Read whole-call DRAM and L2 bytes. Requires the CUDA 12.9 CUPTI headers and library."""
import ctypes as c
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
METRICS=('dram__bytes_read.sum','dram__bytes_write.sum','lts__t_bytes.sum')


class Counters:
    def __init__(self,cp):
        self.cp=cp
        self.sync=cp.cuda.Stream.null.synchronize
        self.sync()
        self.context=c.c_void_p(cp.cuda.driver.ctxGetCurrent())
        assert self.context.value and os.environ['CUDA_VISIBLE_DEVICES'].isdigit()
        root=Path(os.environ['CUPTI_ROOT'])
        cuda=Path(os.environ['CUDA_PATH'])
        with TemporaryDirectory(dir=HERE) as tmp:
            lib=Path(tmp)/'ranges.so'
            subprocess.run(['g++','-std=c++17','-O2','-shared','-fPIC',HERE/'ranges.cpp',
                            '-I'+str(root/'include'),'-I'+str(cuda/'include'),
                            '-L'+str(root/'lib'),'-Wl,-rpath,'+str(root/'lib'),
                            '-l:libcupti.so.12','-o',lib],check=True)
            self.lib=c.CDLL(str(lib))
        version=c.c_uint32()
        self.call('prepare',self.context,c.byref(version))
        self.version=version.value

    def call(self,name,*args):
        func=getattr(self.lib,name)
        func.restype=c.c_char_p
        error=func(*args)
        if error:
            raise RuntimeError(error.decode())

    def sample(self,run):
        out=(c.c_double*len(METRICS))()
        self.sync()
        self.call('begin_sample',self.context)
        run()
        self.sync()
        self.call('end_sample',out)
        assert all(v>0 and int(v)==v for v in out),list(out)
        return dict(zip(METRICS,map(int,out),strict=True))

    def close(self):
        self.call('finish')

    def stream(self, power=26):
        # Independent, nontrivial copy that cannot use a driver copy engine.
        cp=self.cp
        assert power in (23,26,27)
        n=2**power
        x=cp.arange(n,dtype=cp.float32)
        y=cp.empty_like(x)
        kernel=cp.RawKernel('extern "C" __global__ void scale(const float* x,float* y){'
                            'unsigned i=blockIdx.x*blockDim.x+threadIdx.x; y[i]=x[i]*2.f;}','scale')
        def run():
            kernel((n//256,),(256,),(x,y))
        run()
        samples=[]
        for _ in range(3):
            start,end=cp.cuda.Event(),cp.cuda.Event()
            start.record()
            run()
            end.record()
            end.synchronize()
            samples.append(dict(gpu_ms=cp.cuda.get_elapsed_time(start,end),**self.sample(run)))
        assert cp.all(y==x*2)
        return dict(per_direction=n*4,samples=samples)


if __name__=='__main__':
    import cupy as cp
    p=Counters(cp)
    print(p.version,p.stream())
    p.close()
