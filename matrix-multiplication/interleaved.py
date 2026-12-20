"""Two independently chosen origins and early binary changes on whole paths."""
from functools import lru_cache

from section_total import ceil
from shear_potential import rows
from triangle_exchange import front

BASE = {(n,pin):(r,e,c-r+n*n) for n,pin,r,c,e in rows()}


def postpone(a,pa,suffix,groups,width):
    """A finishes before B. Reconstruct eligible A outputs only after B."""
    d = a//2
    x = 2*(d*(d-1)-pa)
    triangles = 2*d*(d-1)*(d-2)
    # Each slot can defer all X,Z sums by sending d diagonal wires.
    paths = (x-d)*suffix-3*x*(groups-width)
    # Restore mixed forms with two additions from a pure cycle and two
    # ordinary edge forms. All three are retained outputs of the first map.
    mixed = triangles*(suffix-6*(groups-width))
    return max(0,paths)+max(0,mixed)


def paired(v,k,j,w):
    """Extra linear work and real products saved by scalar polarization."""
    d = v//2
    n,s = (1 if w==1 else 3)*7**j,w*4**j
    terms,groups = 4**k,3**k
    saved = n*(terms*d*v*v-2*groups*d*v)
    extra = n*(terms*d*v*v+2*groups*v*(d-1))
    # Pull back two vectors through the common binary and three-point maps,
    # then use one signed incidence per path digit before broadcasting.
    extra += 4*groups*(n-s)*v+2*s*(k*groups//3)*v+2*groups*s*v*v
    return extra,saved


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
    best = min(ab-postpone(a,pa,gb-fb+db,mb,kb),
               ba-postpone(b,pb,ga-fa+da,ma,ka),
               ga*b*b+ma*gb,gb*a*a+mb*ga)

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


def offered(side,w,L,R,linear,products,best,*,mixed=False):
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
                    routes = plans(a,b,pa,pb,j,v,w)
                    if mixed:
                        l,r,steps = routes[0]
                        routes = ((l,r,tuple((c,*paired(v,2-i,j,w))
                                             for i,(c,_,_) in enumerate(steps))),)
                    for l,r,steps in routes:
                        if ((linear-l)*10**6<=best*L and
                                all(h>=0 for _,h,_ in steps)):
                            continue
                        for x,y in prefixes(L,R,linear-l,products-r,steps):
                            best = max(best,min(x*10**6//L,y*10**6//R))
    return best


def examples():
    """Reprice the mixed prefixes at the two narrowest complex cores."""
    import csv
    from pathlib import Path
    control = {}
    with Path(__file__).with_name("selected-pairs.tsv").open() as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            n = int(row["order"])
            if row["field"]!="complex" or n not in (13200,13208,15600,15612):
                continue
            control[n] = tuple(int(row[k]) for k in
                               ("control_core","control_linear","control_products"))
    for n in (13200,13208,15600,15612):
        s,L,R = control[n]
        _,A,B = control[s]
        a,b = s//600,30
        l,r,steps = plans(a,b,1,0,2,5,2)[1]
        (count,h,z),(rows,dh,dz),(cap,hh,zz),_ = steps
        best = (-1,)
        # The remaining B paths paired with isolated A terms can always be
        # selected independently, even before all A paths have been extended.
        for t in range(rows+1):
            x,y = A-l-count*h-t*dh,B-r+count*z+t*dz
            k = (x*R-y*L)//(hh*R+zz*L)
            for p in (min(cap,max(k,0)),min(cap,max(k+1,0))):
                score = min((x-p*hh)*10**6//L,(y+p*zz)*10**6//R)
                best = max(best,(score,t,p,L-x+p*hh,R-y-p*zz))
        score,t,p,x,y = best
        # Direct wire counts, without the subtraction for an extended row.
        ra,ea,ga = BASE[a,1]
        rb,eb,gb = BASE[b,0]
        fa,ka,da = front(a//2,True)
        fb,kb,db = front(b//2,False)
        groups = (ra-ea)*(rb-eb)
        cut = min(fa*b*b+ka*fb,fb*a*a+kb*fa)
        suffix = (ga-fa+da)*kb+(ra-ea)*(gb-fb+db)
        early = 3*t*(rb-eb)
        late = 9*(ea-t)*eb+3*p
        terms = 4*t*rb+16*(ea-t)*eb+4*p
        products = 3*49*(125*ra*rb-8*terms)
        common = 2*((cut+suffix)*400+3*s*s//2+3*33*25*groups)
        split = 3*49*25*groups+9*s*s
        outside = 3*2*16*4*(3*t*kb+late)
        inside = 3*3*49*14*(early+late)-3*2*16*2*late
        linear = common+split+outside+inside+products-2*s*s
        if (x,y)!=(linear+L-A,products+R-B) or score<9600:
            raise ArithmeticError(("row example",n,best))
        print(n,"early rows",t,"extra late",p,"linear",x,"products",y,"ppm",score)


if __name__=="__main__":
    examples()
