"""Scan valid zero-workspace cuBLASLt FP32 strided algorithms on real leaves.

Only GEMM is timed. Padded copies and the extra storage for full batches are
deliberately excluded. This script does not implement an end-to-end schedule.
"""
from itertools import product
from statistics import median
import json

from screen import C, cp, np, ptr, ref, lt, call, Choices, Heuristic, load


def cap(algo,key):
    n = C.c_size_t()
    call("MatmulAlgoCapGetAttribute", ref(algo), key, ptr(), C.c_size_t(0), ref(n))
    if not n.value:
        return [0]
    values = (C.c_int32*(n.value//4))()
    call("MatmulAlgoCapGetAttribute", ref(algo), key, values, n, ref(n))
    return list(values)


def options(cfg):
    """Sweep advertised IDs, tiles, stages, swizzles and custom options, no split-K."""
    types = (68,0,0,0,0,0)  # FP32 compute, scale, A, B, C, D
    ids = (C.c_int*256)()
    count = C.c_int()
    call("MatmulAlgoGetIds",cfg.handle,*types,len(ids),ids,ref(count))
    assert count.value < len(ids)
    configs = {}
    for i in ids[:count.value]:
        algo = (C.c_uint64*8)()
        call("MatmulAlgoInit",cfg.handle,*types,i,ref(algo))
        if not cap(algo,3)[0]:  # STRIDED_BATCH_SUPPORT
            continue
        choices = product(cap(algo,6),cap(algo,13),
                          range(cap(algo,2)[0]+1),range(cap(algo,7)[0]+1))
        for values in choices:
            for key,value in zip((1,6,4,5),values):
                call("MatmulAlgoConfigSetAttribute",ref(algo),key,ref(C.c_int32(value)),C.c_size_t(4))
            answer = Heuristic()
            status = lt.cublasLtMatmulAlgoCheck(cfg.handle,cfg.op,cfg.left,cfg.right,
                                                cfg.dest,cfg.dest,ref(algo),ref(answer))
            if not status and not answer.status and not answer.workspace:
                name = '/'.join(map(str,(i,*values)))
                configs[name] = Heuristic(algo)
    return configs


def descriptors(handle,b,m,k,pad,mode):
    # Replace the leading dimensions and strided-batch offsets, preserving
    # logical matrix sizes in the descriptors. ld is in FP32 elements.
    cfg = Choices(handle,b,m,k)
    # cuBLAS operand A is the mathematical Y and operand B is X.
    for key,flag in ((3,mode[1]),(4,mode[0])):
        call("MatmulDescSetAttribute",cfg.op,key,ref(C.c_int(flag=="T")),C.c_size_t(4))
    rows_x,cols_x = (m,k) if mode[0]=="T" else (k,m)
    for desc,rows,cols in ((cfg.left,k,k),(cfg.right,rows_x,cols_x),(cfg.dest,k,m)):
        ld = rows+pad
        for key,value in [(2,rows),(3,cols),(4,ld),(6,ld*cols)]:
            call("MatrixLayoutSetAttribute",desc,key,ref(C.c_int64(value)),C.c_size_t(8))
    cfg.options = options(cfg)
    return cfg


def run_rounds(methods,reps,rng):
    times = {key:[] for key in methods}
    orders = []
    begin,end = cp.cuda.Event(),cp.cuda.Event()
    for _ in range(reps):
        order = list(methods)
        rng.shuffle(order)
        orders.append(order)
        for tag in order:
            begin.record()
            methods[tag]()
            end.record()
            end.synchronize()
            times[tag].append(cp.cuda.get_elapsed_time(begin,end))
    return dict(order=orders,gpu_ms=times,median_ms={k:median(t) for k,t in times.items()})


def error(z,expected):
    # Check the entire logical output, including the last row in every tile.
    numerator = denominator = 0.
    for i in range(0,len(z),48):
        val = expected[i:i+48]
        numerator += float(cp.linalg.norm(z[i:i+48]-val))**2
        denominator += float(cp.linalg.norm(val))**2
    rel = (numerator/denominator)**.5
    if not rel < 1e-5:
        raise ArithmeticError(rel)
    return rel


def scan(handle,x,y,expected,storage,pad,mode,rng):
    b,m,k = x.shape
    def view(buf,rows,cols):
        return buf[:b*rows*(cols+pad)].reshape(b,rows,cols+pad)[:,:,:cols]
    left = view(storage[0],k,m) if mode[0]=="T" else view(storage[0],m,k)
    right = view(storage[1],k,k)
    z = view(storage[2],m,k)
    left[:] = x.swapaxes(1,2) if mode[0]=="T" else x
    right[:] = y.swapaxes(1,2) if mode[1]=="T" else y
    cfg = descriptors(handle,b,m,k,pad,mode)
    native_out = storage[-1][:b*m*k].reshape(b,m,k)
    methods = {"native-contiguous": lambda: cp.matmul(x,y,out=native_out)}
    methods.update({tag:cfg.bind(tag,left,right,z) for tag in cfg.options})
    unsupported = []
    for tag,fn in list(methods.items()):
        try:
            fn()
        except RuntimeError as exc:
            if exc.args != ("Matmul",15):  # CUBLAS_STATUS_NOT_SUPPORTED
                raise
            unsupported.append(tag)
            del methods[tag]
    cp.cuda.Stream.null.synchronize()
    prelim = run_rounds(methods,2,rng)
    ranking = sorted((tag for tag in methods if tag in cfg.options),
                     key=prelim['median_ms'].get)
    finalists = {"native-contiguous":methods["native-contiguous"]}
    finalists.update({tag:methods[tag] for tag in ranking[:3]})
    check = {}
    for tag,fn in finalists.items():
        storage[-1].fill(cp.nan)
        fn()
        check[tag] = error(native_out if tag == "native-contiguous" else z,expected)
    detail = run_rounds(finalists,7,rng)
    print(x.shape,pad,mode,len(methods)-1, {k:round(t,4) for k,t in detail['median_ms'].items()},flush=True)
    cfg.close()
    return dict(pad=pad,mode=mode,unsupported=unsupported,screen=prelim,final=detail,relative_to_native=check)


def workload(handle,commands,size):
    # Concatenate in schedule order. For smaller shapes use the first matching
    # batch, without replicating a single block or changing either operand.
    shapes = [args[0].shape for fn,args,_ in commands if fn is cp.matmul]
    full = sum(s[0] for s in shapes)
    m,k = shapes[0][1:]
    assert all(s[1:]==(m,k) for s in shapes)
    x = cp.empty((size,m,k),'f4')
    y = cp.empty((size,k,k),'f4')
    pos = 0
    for fn,args,kwargs in commands:
        if fn is cp.matmul:
            n = len(args[0])
            if size==full or size==n:
                x[pos:pos+n] = args[0]
                y[pos:pos+n] = args[1]
                pos += n
                if pos==size:
                    break
        fn(*args,**kwargs)
    assert pos==size
    expected = cp.matmul(x,y)
    storage = [cp.empty(size*rows*(k+32),'f4') for rows in (m,k,m)]
    rng = np.random.default_rng(2)
    layouts = [(0,"NN"),(0,"NT"),(0,"TN"),(16,"NN"),(32,"NN")]
    results = [scan(handle,x,y,expected,storage,pad,mode,rng) for pad,mode in layouts]
    return dict(shape=list(x.shape),full_batch=full,results=results)


def main():
    output,meta,tasks,a,b,out = load()
    import timing
    meta.update(timing.guard(34),sweep_sha256=timing.digest(__file__))
    seed = 20261222
    hashes = timing.generate(a,b,seed,"normal")
    handle = ptr()
    call("Create",ref(handle))
    results = {}
    for method,sizes in (("d2",(136,144,3990)),("hs2",(49,686))):
        results[method] = []
        for size in sizes:
            cp.get_default_memory_pool().free_all_blocks()
            results[method].append(workload(handle,tasks[method],size))
    call("Destroy",handle)
    with output.open("x") as f:
        json.dump(dict(meta=meta,seed=seed,hashes=hashes,results=results),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
