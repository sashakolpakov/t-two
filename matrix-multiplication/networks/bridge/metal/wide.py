"""Separate q=16 width-2,048 run, with a larger pool and explicit headroom checks."""
import argparse
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

import audit
import plans as p


def pins():
    return audit.pins() | {"wide.py":p.digest(Path(__file__).read_bytes())}


def main(output):
    import measure
    gib=2**30
    memory=int(subprocess.check_output(["sysctl","-n","hw.memsize"]))
    guard=measure.guard
    def headroom(root,needed):
        percent=guard(root,2112*p.MIB)
        level=int(subprocess.check_output(["sysctl","-n","kern.memorystatus_vm_pressure_level"]))
        if (needed>7*gib or memory<24*gib or level!=1 or percent<55
                or shutil.disk_usage(root).free<3*needed):
            raise RuntimeError("Insufficient headroom for the 2,048-wide cycle")
        return percent
    with patch.object(measure,"guard",headroom),patch.object(audit,"pins",return_value=pins()):
        measure.suite(output,[],[2048])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("Enable assertions and use a new output path")
    main(args.output)
