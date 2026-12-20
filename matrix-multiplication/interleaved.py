"""Two independently chosen origins and early binary changes on whole paths."""
from functools import lru_cache

from section_total import ceil
from shear_potential import rows
from triangle_exchange import front

BASE = {(n,pin):(r,e,c-r+n*n) for n,pin,r,c,e in rows()}


@lru_cache(maxsize=512)
def plans(a,b,pa,pb,j,v,w):
    """Return a starting bill (L,R) and successive, cumulative choices.

    Each entry (count,h,z) permits any integer prefix. Finish every preceding
    entry before starting the next. Keep a fixed order within a path class.
    """
    ra,ea,ga = BASE[a,pa]
    rb,eb,gb = BASE[b,pb]
    ma,mb = ra-ea,rb-eb
    ia,ib = ra-4*ea,rb-4*eb
    fa,ka,da = front(a//2,pa)
    fb,kb,db = front(b//2,pb)
    prefix = min(fa*b*b+ka*fb,fb*a*a+kb*fa)
    ab = prefix+(ga-fa+da)*kb+ma*(gb-fb+db)
    ba = prefix+(gb-fb+db)*ka+mb*(ga-fa+da)
    best = min(ab,ba,ga*b*b+ma*gb,gb*a*a+mb*ga)

    n = (a*b*v)<<j
    q = 1 if w==1 else 3
    r = q*7**j*ra*rb*v**3
    common = 3*j*n*n//4+3*(7**j-4**j)*v*v*ma*mb
    other = w*common+r-w*n*n
    if w==2:
        other += 3*7**j*ma*mb*v*v+9*n*n

    u,f = divmod(v,2)
    new = q*7**j*(3*u*u+u*f)
    outside = w*4**j*u*u
    copy = w*4**j*u*f
    product = q*7**j*u**3
    def late(k):
        z = 4**k*product
        return 3*3**k*(new+outside-copy)-z,z

    h,z = late(2)
    both = ea*eb,h,z
    none = ia*ib,*late(0)
    endings = [(best, (both,(ea*ib+eb*ia,*late(1)),none))]
    for cost,paths,inner_rank,inner_paths,K,M,isolates in (
            (ab,ea,rb,eb,kb,mb,ia),(ba,eb,ra,ea,ka,ma,ib)):
        # Replacing the previously chosen double paths avoids double billing.
        # An early change makes the raw values unavailable for the copy rebate.
        rz = 4*inner_rank*product
        rh = 9*(M*new+K*outside)-rz
        extend = paths,rh-inner_paths*h,rz-inner_paths*z
        endings.append((cost,(both,extend,(isolates*inner_paths,*late(1)),none)))
    return tuple((other+w*cost*(v<<j)**2,r,steps) for cost,steps in endings)


def prefixes(L,R,x,y,steps):
    """The minimum of two affine savings peaks at an endpoint or crossing."""
    for count,h,z in steps:
        slope = h*R+z*L
        if slope>0:
            t = (x*R-y*L)//slope
            if 0<=t<count:
                yield x-t*h,y+t*z
                yield x-(t+1)*h,y+(t+1)*z
        yield x,y
        x -= count*h
        y += count*z
    yield x,y


def offered(side,w,L,R,linear,products,best):
    """Compare either the core alone or an entire padded multiplication."""
    for v in (5,6,7,8,9,4,10):
        for j in range(5):
            m = v<<j
            for a in range(14,51,2):
                b = 2*ceil(side,2*m*a)
                if b<a:
                    break
                if b>50 or a*b*m>side*104//100:
                    continue
                for pa,pb in ((1,1),(0,1),(1,0),(0,0)):
                    for l,r,steps in plans(a,b,pa,pb,j,v,w):
                        if ((linear-l)*10**6<=best*L and
                                all(h>=0 for _,h,_ in steps)):
                            continue
                        for x,y in prefixes(L,R,linear-l,products-r,steps):
                            best = max(best,min(x*10**6//L,y*10**6//R))
    return best
