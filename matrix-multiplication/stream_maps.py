"""Sparse side-32 maps for the two-base contraction.

build(pin) returns (A, B, C) with A,B=(L,S,F) and C=(Lt,St,Ft).
Apply C in reverse order. Its result is in trace coordinates. Each CSR
entry is an index and two float32 bit patterns, with absolute word offsets
as in matched_tables._csr. No downloaded tables are needed.

Run python3 -B stream_maps.py with NumPy to compare the two factorizations
against the original signed tapes and to check a complete dense product.
"""
from array import array
from fractions import Fraction
from heapq import heappop, heappush

import numpy as np

from shear_potential import axis


SIDE = 32
DIM = SIDE**2
# One logical pin coordinate has several physical copies for the transpose.
COPIES = (12,8)


def widths(pin, *, compact=True):
    """Physical output sizes of L, S, F, the same in all three slots."""
    if compact:
        return (1104,1168,14180) if pin else (1091,1159,14186)
    return (1989,1161,14180) if pin else (1987,1159,14186)


def _cuts(tape,compact):
    ordinary = tape.n+sum(tape.totals["ordinary inputs"])
    margins = ordinary+sum(tape.totals["border"])+sum(tape.totals["margins"])
    # In the compact version fuse the first 4d path sums of the border
    # into L. Their lengths are d-1,d,d-1,d for each label, before scaling.
    d = SIDE//2
    middle = ordinary+(d*(4*d-6) if compact else 0)
    live = set(map(abs,tape.outputs))
    high = tape.n+len(tape.gates)
    result = []
    for low in (margins,middle,tape.n):
        for wire in range(high,low,-1):
            if wire in live:
                live.remove(wire)
                x,y,_ = tape.gates[wire-tape.n-1]
                live.add(abs(x))
                if y is not None:
                    live.add(abs(y))
        result.append((low,tuple(sorted(live))))
        high = low
    if live!=set(range(1,DIM+1)):
        raise ArithmeticError("missing matrix input")
    return result[::-1]+[(None,tape.outputs)]


def _form(tape,cut,output,stop=0):
    """Expand one signed row down to a cut in reverse topological order."""
    terms = {abs(output): 1 if output>0 else -1}
    queue = [-abs(output)] if abs(output)>cut else []
    while queue:
        wire = -heappop(queue)
        coeff = terms.pop(wire)
        if not coeff:
            continue
        x,y,c = tape.gates[wire-tape.n-1]
        if y is None:
            coeff *= c
        for source in (x,y):
            if source is None:
                continue
            idx = abs(source)
            if idx>cut and idx!=stop and idx not in terms:
                heappush(queue,-idx)
            terms[idx] = terms.get(idx,0)+(coeff if source>0 else -coeff)
    return {idx:c for idx,c in terms.items() if c}


def _rows(tape,stage,cut,basis,outputs,g,shift):
    """Use the pin once per row, distributing reads among identical copies."""
    positions = {wire:i for i,wire in enumerate(basis)}
    if g and stage:
        replicas = [positions[g]]+list(range(len(basis),len(basis)+COPIES[stage-1]-1))
        uses = 0
    for i in range(len(outputs)+(COPIES[stage]-1 if g and stage<2 else 0)):
        out = outputs[i] if i<len(outputs) else g
        if g and stage==0 and out!=g:
            row = _form(tape,cut,out,g)
            # Store w-c*g at L. A pure multiple (2g) stays on the tape.
            if g in row and len(row)>1:
                shift[out] = row.pop(g)
            elif g in row:
                row = _form(tape,cut,out)
        else:
            row = _form(tape,cut,out)
        if g and stage==1:
            # Restore the removed coefficients in every linear combination.
            extra = sum(c*shift[idx] for idx,c in row.items() if idx in shift)
            if extra:
                row[g] = row.get(g,0)+extra
        sparse = {positions[idx]:c for idx,c in row.items() if c}
        if g and stage and row.get(g):
            value = sparse.pop(positions[g])
            sparse[replicas[uses%len(replicas)]] = value
            uses += 1
        yield sparse


def _pack(rows,inputs,outputs,transpose):
    """Round only at the final packing step. Preserve term order in Ft."""
    indices,values = array("I"),array("d")
    ends = [0]
    for row in rows:
        for col in sorted(row):
            indices.append(col)
            values.append(float(row[col]))
        ends.append(len(indices))
    if len(ends)>outputs+1 or max(indices)>=inputs:
        raise ArithmeticError("wrong map width")
    # An absent interface coordinate, if any, is an actual empty CSR row.
    ends.extend([len(indices)]*(outputs+1-len(ends)))
    cols = np.frombuffer(indices,dtype=np.uint32)
    weights = np.frombuffer(values,dtype=np.float64)
    lengths = np.diff(np.asarray(ends,dtype=np.int64))
    if transpose:
        order = np.argsort(cols,kind="stable")
        weights = weights[order]
        counts = np.bincount(cols,minlength=inputs)
        cols = np.repeat(np.arange(outputs,dtype=np.uint32),lengths)[order]
        lengths = counts
        outputs = inputs
    size = outputs+1+3*len(cols)
    if size>np.iinfo(np.uint32).max:
        raise OverflowError("Metal CSR word count")
    words = np.empty(size,dtype=np.uint32)
    words[0] = outputs+1
    words[1:outputs+1] = outputs+1+3*np.cumsum(lengths)
    entries = words[outputs+1:].reshape(-1,3)
    hi = weights.astype(np.float32)
    lo = (weights-hi.astype(np.float64)).astype(np.float32)
    entries[:,0] = cols
    entries[:,1] = hi.view(np.uint32)
    entries[:,2] = lo.view(np.uint32)
    return words


def _slot(pin,slot,compact):
    tape = axis(SIDE,slot,pin,narrow=True)
    cuts = _cuts(tape,compact)
    dims = (DIM,*widths(pin,compact=compact))
    g = 0
    if compact and pin:
        g = next(i for i,(_,_,c) in enumerate(tape.gates,tape.n+1)
                 if c==Fraction(1,3))
        if not all(g in cut[1] for cut in cuts[1:3]):
            raise ArithmeticError("missing pin coordinate")
    if len(tape.outputs)!=dims[-1]:
        raise ArithmeticError("wrong product count")
    result,shift = [],{}
    for j,((low,source),(_,dest)) in enumerate(zip(cuts,cuts[1:])):
        data = _rows(tape,j,low,source,dest,g,shift)
        result.append(_pack(data,dims[j],dims[j+1],slot==2))
    return tuple(result)


def build(pin, *, compact=True):
    """Use compact=False for the literal ordinary-inputs and margins cuts."""
    return tuple(_slot(pin,slot,compact) for slot in range(3))


def _evaluate(maps,vector):
    for packed in maps:
        start = int(packed[0])
        ptr = packed[:start]
        data = packed[start:].reshape(-1,3)
        if int(ptr[-1])!=len(packed) or np.any(np.diff(ptr)%3):
            raise ArithmeticError("invalid CSR")
        owner = np.repeat(np.arange(start-1),np.diff(ptr).astype(np.int64)//3)
        if np.any((owner[1:]==owner[:-1]) & (data[1:,0]<=data[:-1,0])):
            raise ArithmeticError("indices are not strictly ordered")
        coeff = data[:,1].view(np.float32).astype(np.float64)+data[:,2].view(np.float32)
        vector = np.bincount(owner,weights=coeff*vector[data[:,0]],minlength=start-1)
    return vector


def _check(pin,compact):
    rng = np.random.default_rng(123+pin)
    tables = build(pin,compact=compact)
    dim = widths(pin,compact=compact)
    print("pinned" if pin else "free","compact",compact,"widths",dim)
    def compare(actual,expected):
        err = np.max(np.abs(actual-np.asarray(expected,dtype=np.float64)))
        if not np.isfinite(err) or err>1e-8:
            raise ArithmeticError(("coefficient mismatch",err))
        return err

    matrices,values = [],[]
    for slot,maps in enumerate(tables):
        size = dim[-1] if slot==2 else DIM
        x = rng.integers(-5,6,size=size)
        tape = axis(SIDE,slot,pin,narrow=True)
        if slot==2:
            expected = tape.transpose(x.tolist())
            got = _evaluate(maps[::-1],x)
        else:
            expected = tape.apply(x.tolist())
            got = _evaluate(maps,x)
            matrices.append(x.reshape(SIDE,SIDE))
            values.append(got)
        err = compare(got,expected)
        stats = [(int((len(a)-int(a[0]))//3),int(np.diff(a[:a[0]]).max()//3))
                 for a in maps]
        print("ABC"[slot],"nnz and longest row",stats,"error",err)
        del tape,expected
    result = _evaluate(tables[2][::-1],values[0]*values[1])
    print("dense error",compare(result,(matrices[0]@matrices[1]).T.ravel()))


if __name__=="__main__":
    for pinned in (False,True):
        for compact_cut in (True,False):
            _check(pinned,compact_cut)
