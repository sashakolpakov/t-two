"""Wait in place at the two existing memory checks for a large trial.

This wraps only the host's preflight check. Both original floors remain
enforced. The two calls occur before the measured driver starts.
"""
from argparse import ArgumentParser
import sys
import time
from unittest.mock import patch

import deferred_trials as dt
import quad_trials as qt

wt = dt.bt.compact.wt
original = wt.guard


def ready(size):
    for i in range(151):
        try:
            free = original(size)
            if size<=2**31 or free>=50:
                print("Launch check passed",size,free,flush=True)
                return free
        except RuntimeError as exc:
            if size>3000*2**20 or not (str(exc)=="memory pressure elevated" or
                    isinstance(exc.args[0],tuple) and exc.args[0][0]=="memory guard"):
                raise
            free = str(exc)
        if i%12==0:
            print("Preflight waiting",size,free,time.strftime("%T"),flush=True)
        if i<150:
            time.sleep(4)
    raise RuntimeError("no launch after memory wait")


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("trial",choices=("deferred","quad"))
    ap.add_argument("--seed",type=int,required=True)
    a = ap.parse_args()
    module = dt if a.trial=="deferred" else qt
    sys.argv = [module.__file__,"--size","10240","--seed",str(a.seed),
                "--directory",a.trial+"-trials"]
    with patch.object(wt,"guard",ready):
        module.main()
