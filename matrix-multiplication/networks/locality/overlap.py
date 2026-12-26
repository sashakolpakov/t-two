"""Submit completed product groups to the original recovery kernels in order."""
from tiles import Q, R, task, sequence


def leaves(cp,library,arrays,chunk,streams):
    x,y,z=arrays[-3:]
    # Bind the CUDA stream to the common FP32 cuBLASLt kernel.
    import ctypes as C
    from sweep import call
    launches=[]
    for lo in range(0,R,chunk):
        parts=[a[lo:lo+chunk] for a in (x,y,z)]
        kernel=library.bind(*parts)
        from inspect import getclosurevars
        args=getclosurevars(kernel).nonlocals['args']
        stream=streams[len(launches)%len(streams)]
        def launch(args=(*args[:-1],C.c_void_p(stream.ptr))):
            call('Matmul',*args)
        launches.append((launch,stream,min(R,lo+chunk)))
    return launches


def plan(cp,library,arrays,chunk,counts,adjs,concurrency,overlap):
    main=cp.cuda.Stream.null
    workers=[main] if concurrency==1 else [cp.cuda.Stream(non_blocking=True) for _ in range(concurrency)]
    ready=cp.cuda.Event(disable_timing=True)
    recover=cp.cuda.Stream(non_blocking=True) if overlap else main
    groups=leaves(cp,library,arrays,chunk,workers)
    events=[cp.cuda.Event(disable_timing=True) for _ in groups]
    done=cp.cuda.Event(disable_timing=True)
    from itertools import accumulate
    ends=list(accumulate(counts))
    assert ends[-1]==R
    def run():
        ready.record(main)
        for worker in workers:
            if worker!=main:
                worker.wait_event(ready)
        index=0
        for (fn,worker,stop),event in zip(groups,events):
            fn()
            event.record(worker)
            if overlap:
                recover.wait_event(event)
                with recover:
                    while index<len(ends) and ends[index]<=stop:
                        adjs[index]()
                        index+=1
        if overlap:
            done.record(recover)
            main.wait_event(done)
        else:
            if concurrency>1:
                for event in events[-concurrency:]:
                    main.wait_event(event)
            for adj in adjs:
                adj()
    return run
