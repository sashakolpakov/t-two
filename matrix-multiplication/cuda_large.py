"""Build the order 40960 runner with panelled FP64 validation."""
from pathlib import Path
import cuda_scale

N=40960


def prepare():
    cuda_scale.scale(N)
    path=Path(str(N))/"cuda_trials.py"
    s=path.read_text()
    start=s.index('    ref=a.astype')
    end=s.index('    errors={}',start)
    s=s[:start]+'''    # Keep the FP64 reference on the host. Form each tile on the GPU.
    ref=np.empty((n,n),dtype="f8")
    norm2=0.
    for j in range(0,n,8192):
        right=b[:,j:j+8192].astype("f8")
        for i in range(0,n,4096):
            tile=a[i:i+4096].astype("f8")@right
            norm2+=float(cp.linalg.norm(tile))**2
            ref[i:i+4096,j:j+8192]=tile.get()
            del tile
        del right
        print("reference columns",j+8192,flush=True)
    def error():
        total=0.
        for i in range(0,n,1024):
            diff=cp.asarray(ref[i:i+1024])-out[i:i+1024]
            total+=float(cp.linalg.norm(diff))**2
            del diff
        return (total/norm2)**0.5
''' + s[end:]
    path.write_text(s.replace('float(cp.linalg.norm(ref-out))/norm','error()'))


if __name__=="__main__":
    prepare()
