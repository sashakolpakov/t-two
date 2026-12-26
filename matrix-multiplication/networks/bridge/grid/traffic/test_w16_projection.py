"""CPU equivalence check for W16 compact projections and the streamed cycle.

Run python3 -B test_w16_projection.py. Reconstruct both plans, check all
point addresses and signed adjoint incidences, verify projection.tables
against those plans, and test FP32 summation order with one scalar per
projected star. Hashes cover tables and probes, not a GPU benchmark.
"""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import projection
import dense
import numpy as np
import sparse_join
import stream


def check_maps(compact, staged):
    """Return the stream-to-compact Z numbering and its inverse.

    Dense banks number all first omissions, then all second omissions.
    Stream interleaves the omissions by the retained five-digit address.
    A matched pair of Z lookups and first adjoint needs no runtime reorder.
    """
    assert compact["q"] == staged["Q"] == 512
    assert compact["maps"] == staged["maps"]
    lookups = np.stack(compact["lookups"][4:],axis=1).ravel()
    perm = lookups[lookups!=0]-1
    assert len(perm) == compact["layers"][2][0].n
    inverse = np.empty_like(perm)
    inverse[perm] = np.arange(len(perm),dtype="i")
    assert np.array_equal(inverse[perm], np.arange(len(perm)))
    for s in range(3):
        assert np.array_equal(compact["coords"][s], staged["coords"][s])
        layers = zip(compact["layers"][s],staged["layers"][s],strict=True)
        for k,(x,y) in enumerate(layers):
            assert x.n == y.n and np.array_equal(x.ptr,y.ptr)
            assert np.array_equal(x.scale,y.scale)
            col = y.col
            if s==2 and k==0:
                col = np.sign(col)*(perm[np.abs(col)-1]+1)
                print("Z input permutation:",len(perm),"stars,",len(col),"ordered map edges")
            # Compare column by column, not as a sorted multiset. Equal
            # pointers and signed sequences imply identical reduction order.
            assert np.array_equal(x.col,col), (s,k)
    return perm,inverse


def check_points(compact, staged, inverse):
    """Expand the compact suffix tables exactly once per live point."""
    d = 18
    dd = d*d
    meta, live, cols = (compact[k] for k in ("meta","live","cols"))
    assert meta.shape == (d**4,5) and live.shape == (256,dd)
    assert cols.shape == (256,2,d,d+1)
    slabs = iter(staged["slabs"])
    points = stars = edges = 0
    digest = sha256()
    for start in range(0,d**4,dd):
        m = meta[start:start+dd]
        key = np.abs(m[:,0])-1
        # A few full prefixes have no live suffix. Both schedules skip
        # these, without emitting a point or advancing the compact row base.
        prefix, suffix = np.nonzero(live[key])
        if not len(prefix):
            continue
        left,right,offset,adj = next(slabs)
        assert stars == offset and adj.n == len(prefix)
        points += len(prefix)
        for slot, expected in enumerate((left,right)):
            for bit in (0,1):
                i = 2*slot+bit
                idx = m[prefix,1+i]*dd + suffix
                actual = compact["lookups"][i][idx]
                assert np.array_equal(actual,expected[:,bit]), (start,slot,bit)
                digest.update(actual.astype("<i4",copy=False))

        # Each compact Z suffix table uses unpruned point numbers. Translate
        # to signed slab-local live gate numbers, then compare CSR rows in
        # stream order. The prefix sign and the suffix sign both participate.
        numbers = np.zeros(dd*dd,dtype="i")
        numbers[prefix*dd+suffix] = np.arange(1,adj.n+1,dtype="i")
        labels = np.stack([v[start*d:(start+dd)*d].reshape(dd,d)
                           for v in compact["lookups"][4:]],axis=1)
        packed = cols[key]
        assert np.array_equal(labels!=0,packed[:,:,:,0]!=0)
        i,bit,v = np.nonzero(labels)
        rows = inverse[labels[i,bit,v]-1]-offset
        assert np.array_equal(np.sort(rows),np.arange(adj.rows))
        terms = packed[i,bit,v]
        lengths = terms[:,0]
        assert np.array_equal(lengths,np.diff(adj.ptr)[rows])
        # Scatter by destination and position within row, never sorting terms.
        src = np.repeat(np.arange(len(rows)),lengths)
        pos = np.arange(len(src)) - np.repeat(lengths.cumsum()-lengths,lengths)
        signed = terms[src,pos+1]
        index = numbers[i[src]*dd+np.abs(signed)-1]
        assert np.all(index>0)
        expanded = np.empty_like(adj.col)
        expanded[adj.ptr[rows[src]]+pos] = index*np.sign(signed)*np.sign(m[i[src],0])
        assert np.array_equal(expanded,adj.col), start
        digest.update(adj.ptr.astype("<i4",copy=False))
        digest.update(expanded.astype("<i4",copy=False))
        edges += len(expanded)
        stars += adj.rows
    assert next(slabs,None) is None
    assert (points,stars,edges) == (staged["R"],len(inverse),60519016)
    print("Live points:",points,"Z incidences:",edges,"address SHA-256:",digest.hexdigest())


def check_production(compact, inverse):
    """Check the actual kernel arguments against the proven compact addresses."""
    d, area = 18, 16
    stride = projection.STRIDE
    assert stride == 19 and projection.TILE == (3,2,2,2)
    heads, pairs, targets, cols = projection.tables(np)
    digest = sha256()
    for arr in (heads,pairs,targets,cols):
        assert arr.dtype == np.int32 and arr.flags.c_contiguous
        digest.update(arr)
    meta, live = compact["meta"], compact["live"]
    # Independently order live prefixes by their four tile coordinates,
    # followed by the four coordinates inside the tile.
    keep = np.flatnonzero(live.any(axis=1)[np.abs(meta[:,0])-1])
    digits = np.array(np.unravel_index(keep,(d,)*4)).T
    tile, within = np.divmod(digits,np.asarray(projection.TILE))
    keys = np.column_stack((tile,within))
    perm = keep[np.lexsort(keys.T[::-1])]
    assert len(perm) == len(heads) == 101885
    assert np.array_equal(heads,meta[perm,0])
    assert pairs.shape == (len(perm),324,4) and targets.shape == (len(perm),2,d)
    assert cols.shape == (256,2,d,d+1)

    # Decode every signed one-based FP32 offset. Each of the 36 half
    # warps handles nine points, writing 16 consecutive scalars per point.
    h = np.arange(36)[:,None] + 36*np.arange(9)
    tile_base = ((h//d)*stride+h%d)*area
    locations = tile_base[:,:,None]+np.arange(area)
    assert np.unique(locations).size == 324*area
    assert locations.min()==0 and locations.max() < d*stride*area
    length = cols[:,:,:,0]
    term = cols[:,:,:,1:]
    valid = np.arange(d) < length[:,:,:,None]
    assert np.array_equal(length,compact["cols"][:,:,:,0])
    assert np.array_equal(term!=0,valid)
    addr = np.abs(term[valid])-1
    assert np.all(addr%area == 0)
    row,col = np.divmod(addr//area,stride)
    assert np.all((row<d)&(col<d))
    logical = row*d+col
    assert np.array_equal(addr,tile_base[logical%36,logical//36])
    decoded = np.sign(term[valid])*(logical+1)
    assert np.array_equal(decoded,compact["cols"][:,:,:,1:][valid])

    pitch = len(inverse)
    assert pitch == 3420706 and compact["sizes"] == [pitch]*3
    lookups = compact["lookups"]
    moved = [0,0]
    points = stars = incidences = 0
    for start in range(0,len(perm),512):
        take = slice(start,start+512)
        prefixes = perm[take]
        key = np.abs(heads[take])-1
        active = live[key]!=0
        actual = pairs[take]
        # The first slot is also the final wraparound predicate. Inactive
        # points must be completely zero, including their right addresses.
        assert np.array_equal(actual[:,:,0]>0,active)
        assert np.array_equal(actual[:,:,2]>0,active)
        assert not actual[~active].any()
        assert actual.min()>=0 and actual.max()<=pitch
        points += int(active.sum())
        for s in (0,1):
            a,b = [lookups[i].reshape(-1,324)[meta[prefixes,1+i]]
                   for i in (2*s,2*s+1)]
            single = active & (a==0)
            assert np.all(b[single]>0)
            moved[s] += int(single.sum())
            # Keep two-term additions in their original order. Only a
            # second-only address moves, leaving the second slot zero.
            first = np.where(active,np.where(a==0,b,a),0)
            second = np.where(active & (a!=0),b,0)
            assert np.array_equal(actual[:,:,2*s],first)
            assert np.array_equal(actual[:,:,2*s+1],second)

        # Production writes directly to the interleaved stream bank. The
        # inverse permutation was independently checked through its CSR.
        want = np.stack([x.reshape(-1,d)[prefixes] for x in lookups[4:]],axis=1)
        mask = want!=0
        want[mask] = inverse[want[mask]-1]+1
        assert np.array_equal(targets[take],want)
        assert np.array_equal(mask,length[key]>0)
        stars += int(mask.sum())
        incidences += int(length[key].sum())
    assert (points,stars,incidences) == (31969861,pitch,60519016)
    assert min(moved)>0
    print("Production heads:",len(heads),"moved X/Y singletons:",moved,
          "table SHA-256:",digest.hexdigest())


def z_probe(plan, values):
    """Use serial FP32 additions and keep nonunit scales on their edges."""
    for step in plan["layers"][2]:
        lengths = np.diff(step.ptr)
        out = np.empty(step.rows,dtype="f")
        for length in np.unique(lengths):
            rows = np.flatnonzero(lengths==length)
            for low in range(0,len(rows),32768):
                part = rows[low:low+32768]
                idx = step.ptr[part,None]+np.arange(length)
                col = step.col[idx]
                x = values[np.abs(col)-1]
                np.negative(x,out=x,where=col<0)
                if step.scale is not None:
                    x *= step.scale[idx].astype("f")
                out[part] = np.add.accumulate(x,axis=1,dtype="f")[:,-1]
        values = out
    result = np.empty_like(values)
    result[plan["coords"][2]] = values
    return result


def cycle_probe(seed):
    """Check both path contributions, including the last-to-first wrap."""
    _,_,dest,groups = dense.ag.schedule.geometry(16,seed)
    rng = np.random.default_rng(seed)
    a,b = rng.standard_normal((2,32,17,4,4),dtype="f")
    ref = np.empty((len(dest),17,4,4),dtype="f")
    got = np.empty_like(ref)
    for k,group in enumerate(groups):
        for x,y,z in group:
            value = a[x]@b[y]
            if k:
                ref[z] += value
            else:
                ref[z] = value
    route = sparse_join.tour(groups)
    for k,(x,y,h,j,o,s,t) in enumerate(route):
        ac = a[x]@b[h]
        got[s],got[t] = a[x]@b[j],a[y]@b[h]
        if k:
            got[o] = carry+ac
        else:
            first = ac
        carry = a[y]@b[j]
    got[route[0][4]] = carry+first
    assert got.tobytes() == ref.tobytes()
    print("Cycle seed",seed,"probe SHA-256:",sha256(got).hexdigest())


def main():
    if not __debug__:
        sys.exit("Enable assertions")
    compact = dense.plan(np,stream,16,3)
    staged = stream.plan(16)
    perm,inverse = check_maps(compact,staged)
    check_points(compact,staged,inverse)
    rng = np.random.default_rng(16)
    values = rng.integers(-2**23,2**23,size=len(perm)).astype("f")*np.float32(2**-23)
    z = z_probe(compact,values)
    ref = z_probe(staged,values[perm])
    assert z.tobytes() == ref.tobytes()
    print("Z FP32 scalar probe SHA-256:",sha256(z).hexdigest())
    del staged
    check_production(compact,inverse)
    for seed in dense.ag.schedule.SEEDS:
        cycle_probe(seed)


if __name__ == "__main__":
    main()
