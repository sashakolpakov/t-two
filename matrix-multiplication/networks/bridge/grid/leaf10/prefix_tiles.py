"""Group independent W32 prefixes into cubes of side eight.

Each band fixes the first digit. The next three digits are independent
prefixes. Their original meta rows and recovery addresses move together.
No projected operand changes address or value.
"""
import numpy as np

def permutation(side):
    """Sort first by a cube of prefixes, then lexicographically inside it."""
    index=np.arange(34**3,dtype=np.int32)
    a,b,c=index//(34*34),index//34%34,index%34
    key=(a//side*34+b//side)*34+c//side
    perm=np.argsort(key,kind='stable').astype(np.int32)
    assert np.array_equal(np.sort(perm),index)
    return perm


def indices(p,perm):
    # A band's 34 consecutive launches remain contiguous, and the table of
    # signed recovery segment edges is unchanged.
    order=(np.arange(34,dtype=np.int32)[:,None]*34**3+perm).ravel()
    yield np.ascontiguousarray(p['meta'][order])
    for table in p['lookups'][4:]:
        yield np.ascontiguousarray(table.reshape(-1,34)[order]).reshape(-1)


def set_order(p,seq,side):
    # Reuse the existing integer buffers, without an additional device copy.
    a=next(i for i,v in enumerate(seq) if v[0].name=='points')
    meta=seq[a][3][3]
    z0,z1=seq[a+1][3][4:6]
    for arr,table in zip((meta,z0,z1),indices(p,permutation(side)),strict=True):
        assert arr.size==table.size
        arr.set(table.reshape(arr.shape))


def function(seq):
    def execute():
        for kernel,grid,block,args in seq:
            kernel(grid,block,args)
    return execute
