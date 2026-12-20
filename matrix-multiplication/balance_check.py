"""Scale sensitivity of mixed gates in the pinned two-level LITA circuit."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np

from lita_orbits import URL, DIGEST, read_axis


def main():
    if len(sys.argv) == 2:
        data = Path(sys.argv[1]).read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("pinned archive mismatch")
    norms = []
    with np.load(BytesIO(data), allow_pickle=False) as z:
        for name in "uvw":
            ptr, _, num, den = read_axis(z,name)
            norms.append(np.sqrt(np.add.reduceat((num/den)**2, ptr[:-1])))
    a, b, c = norms
    e = 0.5*np.log2(b/a)
    s = np.exp2(np.rint(e))
    lower = 2*np.sum(a*b*c)**2
    print(f"max larger/smaller input norm {np.exp2(2*np.abs(e)).max():.6f}")
    for label, scale in (("raw",1.), ("per factor",s), ("continuous",np.exp2(e))):
        # The tensor product of coefficient vectors multiplies their
        # Euclidean norms. This avoids materializing the 201M term pairs.
        value = np.sum(c*(a*scale)**2)**2 + np.sum(c*(b/scale)**2)**2
        print(f"{label}: {value:.9g}, ratio to minimum {value/lower:.9g}")
    # Group identical floating-point residuals before rounding once per pair.
    residual = e-np.rint(e)
    weights = a*b*c
    groups, inv = np.unique(residual, return_inverse=True)
    w = np.bincount(inv,weights=weights)
    total = 0.
    for v, weight in zip(groups,w):
        x = v+groups
        t = np.exp2(2*(np.rint(x)-x))
        terms = t+1/t
        if terms.max() > 2.5000000001:
            raise ValueError("nearest power bound violated")
        total += weight*np.dot(terms,w)
    print(f"per pair (approx): {total:.9g}, ratio to minimum {total/lower:.9g}")


if __name__ == "__main__":
    main()
