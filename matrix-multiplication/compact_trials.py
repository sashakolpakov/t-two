"""Repeat saved wide inputs with an identical order and a smaller shared pool."""
import ctypes
from threading import Thread, Event
import time
from unittest.mock import patch

import compact_wide
import wide_trials as wt


def pins():
    return wt.pins()|{f:wt.ct.rd.sg.digest(wt.ct.rd.HERE/f)
                      for f in ("compact_wide.py","compact_trials.py")}


def method(n,label):
    if label not in wt.LIFT:
        return base(n,label)
    k = 64 if n<2000 else 512
    return compact_wide.build(n//(2*k),k,label=="wide_reg")


base = wt.method
execute = wt.ct.execute


def specification(n,cohort,seed):
    assert n in (1152,1280,9216,10240)
    with patch.object(wt,"method",method):
        result = wt.specification(n,cohort,seed)
    size = 8*n*n+sum(b for b in result[0]["buffers"].values() if type(b)==int)
    assert size=={1152:2150,1280:2602,9216:2150,10240:2602}[n]*2**(14 if n<2000 else 20)
    return result


def observed(n,cohort,seed,integer):
    # Keep the unmodified native runner and sample pressure from the parent.
    # One user-space syscall every 0.5 s, with no subprocess per sample.
    read = ctypes.CDLL(None).sysctlbyname
    event = Event()
    history = []

    def sample():
        level = ctypes.c_int()
        count = ctypes.c_size_t(ctypes.sizeof(level))
        ret = read(b"kern.memorystatus_vm_pressure_level",ctypes.byref(level),
                   ctypes.byref(count),None,0)
        value = -1 if ret else level.value
        if not history or history[-1][1]!=value:
            print("VM pressure",value,flush=True)
        history.append((time.time(),value))

    def monitor():
        while not event.wait(0.5):
            sample()

    def guard(size):
        free = wt.guard(size)
        if size>2**31 and free<50:
            raise RuntimeError(("compact launch memory",size,free))
        return free

    sample()
    assert history[0][1]==1
    thread = Thread(target=monitor)
    thread.start()
    try:
        with (patch.multiple(wt.ct,specification=specification,hashes=pins),
              patch.object(wt.ct.cg,"check_memory",guard)):
            data = execute(n,cohort,seed,integer)
    finally:
        event.set()
        thread.join()
        sample()
    data["vm_samples"] = history
    return data


if __name__=="__main__":
    with patch.object(wt.ct,"execute",observed):
        wt.main()
