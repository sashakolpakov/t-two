"""Simultaneous savings in linear work and products via ordered grid choices."""
from fractions import Fraction
from functools import cache
from io import StringIO
from pathlib import Path
import argparse

from grid_tail import BASES,H,M,W_LO,W_HI,power,grids,POINT_LIMIT
from weighted_replay import leaves
from weighted_tail import KNOTS
from joint_bound import steps


D = 4000
N = 500000
PREFIX = 20480
PROFILE = KNOTS+((1,0,181,258),)
TARGET = 9900


def direct(w,i):
    out=set()
    for j in range(5):
        l=(i-1)//(1<<j)+1
        f=7**j
        r=f*l**3
        a=(f*(l-1)+4*(f-4**j)+3*j*4**j//4)*l*l
        if w==1:
            out.add((a,r))
        else:
            out.add((3*a+4*i*i,3*r))
    return out


def points():
    data = list(leaves())
    return {w:[None]+[sorted(set((t[w][i][0]-t[w][i][1],t[w][i][1]) for t in data)|direct(w,i))
                      for i in range(1,POINT_LIMIT+1)] for w in (1,2)}


@cache
def factors():
    base = []
    for d,r,a,u,z,g in steps():
        if (d,r,a) not in BASES:
            continue
        a -= g
        for z,rows,rank,maps in grids():
            groups = (r+rows-1)//rows
            d0,r0,a0 = d*z,groups*rank,groups*maps+a*z*z
            for b in range(3):
                side = 2**b*d0
                rank0 = 7**b*r0
                linear = 4**b*a0 + 4*r0*(7**b-4**b) + 3*b*side*side//4
                base.append((side,rank0,linear,d,z,rows,b))
    return tuple(sorted(base))


def skyline(n,w,pts):
    """Unaffected by dropping pairs with both charges weakly greater."""
    out = []
    for j in range(5):
        h = (n-1)//32**j+1
        if h<15000:
            break
        mult = 14180**j
        for side,rank,linear,d,z,rows,b in factors():
            if side*POINT_LIMIT<h or (h>262144 and b):
                continue
            if side>2*h:
                break
            k = (h-1)//side+1
            factor = mult*rank
            base = mult*(w*k*k*linear+(20*w+9*(w==2))*(side*k)**2)
            for i,(la,lr) in enumerate(pts[k]):
                r,a = factor*lr,base+factor*la
                for x,y,_ in out:
                    if x<=r and y<=a:
                        break
                else:
                    out = [(x,y,g) for x,y,g in out if x<r or y<a]
                    out.append((r,a,(j,d,z,rows,b,k,i)))
    return sorted(out)


def lower(n,w):
    leading,second = power(n,W_LO),power(n,H)
    return [(p,q,w*n*n*((1+w)*(p+q)*50*leading+p*row[w-1]*second))
            for p,q,*row in PROFILE]


def worst(n,w,lines):
    """Find the largest unexcluded corner, scaled by its strongest lower bound."""
    floors = lower(n,w)
    def ratio(r,a,tests):
        return min(Fraction(100*M*(r*q+p*a),f) for p,q,f in tests)
    values = [ratio(lines[0][0],0,floors[-2:-1]),ratio(0,lines[-1][1],floors[-1:])]
    for (_,a,_),(r,_,_) in zip(lines,lines[1:]):
        values.append(ratio(r,a,floors))
    return max(values)


def thin(n,w,lines):
    """Greedily discard unneeded plans only after checking every skipped corner."""
    floors = lower(n,w)
    def fits(r,a,tests):
        return any(100*M*10000*(r*q+p*a)<=TARGET*f for p,q,f in tests)
    kept = []
    for r,a,g in reversed(lines):
        if fits(r,0,floors[-2:-1]):
            kept.append((r,a,g))
            break
    while kept and not fits(0,kept[-1][1],floors[-1:]):
        for row in reversed(lines):
            if row[0]<=kept[-1][0]:
                raise ArithmeticError("missing corner")
            if fits(row[0],kept[-1][1],floors):
                kept.append(row)
                break
    if not kept or 10000*worst(n,w,kept)>TARGET:
        raise ArithmeticError("insufficient choices")
    return kept


def generate():
    ps = points()
    dst = StringIO()
    print("width","lower","upper","grid_choices",sep="\t",file=dst)
    for w in (1,2):
        n,count,total = D*N,0,0
        peak = (0,None)
        while n>N:
            lines = skyline(n,w,ps[w])
            score = worst(n,w,lines)
            peak = max(peak,(score,n))
            if score*10000>=TARGET:
                raise ArithmeticError(("gap",w,n,float(score),count))
            f = (2+score*10000/TARGET)/3
            lo = max(N,(n*f.numerator-1)//f.denominator+1)
            if lo>=n or worst(lo,w,lines)*10000>TARGET:
                raise ArithmeticError(("step",lo,n,score))
            kept = thin(lo,w,lines)
            print(w,lo,n,*(",".join(map(str,row[2])) for row in kept),sep="\t",file=dst)
            count += 1
            total += len(kept)
            n = lo
            if count%200==0: print("width",w,"reached",n,count,flush=True)
        print("width",w,"intervals",count,"plans",total,"tightest upper endpoint",
              peak[1],float(peak[0]),flush=True)
    return dst.getvalue()


def check_linear():
    """Induct a linear-only lower bound. Use an independent rank floor per path."""
    rates = tuple(steps())
    coeff = PROFILE[-1]
    if not (coeff[:2]==(1,0) and coeff[2:]==(181,258) and PREFIX==20480):
        raise ArithmeticError("linear constants")
    for d,r,a,u,z,g in rates:
        for count,rebate in ((0,0),(u,z)):
            m = PREFIX//d+1
            gap = M*(r-count)-d*d*power(d,H,True)
            deficit = 8*(r-count-d*d)-a+rebate
            if gap<=0 or coeff[2]*gap*power(m,H)<100*M*M*deficit:
                raise ArithmeticError(("linear induction",d,r,u))
    if (3*coeff[2]-2*coeff[3]<4 or power(PREFIX,H)<100*M or
        10**5>N or (8*M)>power(16,W_LO) or (6*M)>power(16,H)):
        raise ArithmeticError("non-square constants")
    lower_rank = [0]+[s*s*power(s,W_LO) for s in range(1,PREFIX+1)]
    real = None
    for mode in range(3):
        w = 1+(mode!=0)
        c = coeff[1+w]
        rank = [v*(1+w)*w//(2*M) for v in lower_rank]
        linear = [0]
        margin = None
        for s in range(1,PREFIX+1):
            best = w*(w*s-1)*s*s
            if mode:
                split = 3*real[s]+(4 if mode==2 else 5)*s*s
                best = split if mode==2 else min(best,split)
            if s>1:
                x,y,h = (s+2)//3,(s+1)//2,(s+5)//6
                best = min(best,15*linear[x]+60*linear[h]+w*x*(22*y+36*x))
                for d,r,a,u,z,_ in rates:
                    v = (s-1)//d+1
                    sub = linear[v]
                    raw = r*sub+w*a*v*v
                    cost = raw+min(0,u*(rank[v]-sub)-z*w*v*v)
                    if cost<best:
                        best = cost
            linear.append(best)
            need = w*s*s*((1+w)*50*power(s,W_HI,True)+c*power(s,H,True))
            if ((best+8*w*s*s)*100*M<need or
                    (s<16 and 2*(best+w*s*s)<w*s**3)):
                raise ArithmeticError(("linear prefix",mode,s,best,need))
            ratio = Fraction((best+8*w*s*s)*100*M,need),s
            margin = min(margin,ratio) if margin is not None else ratio
        print("linear lower bound",mode,"tightest prefix test",margin[1])
        if mode==0:
            real = linear


def replay():
    """Charge each listed plan, paying the actual outer maps before the allowance."""
    by_base = {d:(r,a-g) for d,r,a,u,z,g in steps() if (d,r,a) in BASES}
    by_grid = {(z,m):(r,a) for z,m,r,a in grids()}
    if len(by_base)!=len(BASES) or len(by_grid)!=len(grids()):
        raise ArithmeticError("ambiguous plan")
    if not (D==4000 and N==500000 and TARGET==9900):
        raise ArithmeticError("certificate parameters")
    num,linear = by_grid[1000,24]
    rank = 2*num
    maps = 2*linear+276*1000**2
    if not ((4,48,276) in BASES and rank==7365261936 and maps==70994387328
            and rank**27<=D**74 and maps<=20*(rank-D*D)
            and (32,14180,104810) in BASES and 104810<=20*(14180-32**2)):
        raise ArithmeticError("outer lifting steps")
    pts = points()
    top = {1:D*N,2:D*N}
    intervals = [0,0,0]
    plans = [0,0,0]
    with FILE.open() as fp:
        if next(fp).split()!=["width","lower","upper","grid_choices"]:
            raise ArithmeticError("table format")
        for line in fp:
            sw,sl,sh,*choices = line.split()
            w,lo,hi = int(sw),int(sl),int(sh)
            if not (choices and N<=lo<hi==top[w]):
                raise ArithmeticError(("interval",w,lo,hi))
            top[w] = lo
            lines = []
            for recipe in choices:
                j,d,z,m,b,k,i = map(int,recipe.split(","))
                if not (0<=j<=4 and 0<=b<=2 and 1<=k<=POINT_LIMIT and i>=0):
                    raise ArithmeticError(("tuple",recipe))
                r,a = by_base[d]
                rg,ag = by_grid[z,m]
                groups = (r+m-1)//m
                a,r = a*z*z+groups*ag,groups*rg
                side = d*z
                for depth in range(b):
                    # Transport each new outer change across the preceding bits.
                    a = 4*a+12*r+3*side*side
                    r *= 7
                    side *= 2
                leaf_a,leaf_r = pts[w][k][i]
                side *= k
                a = w*a*k*k+r*leaf_a+(9*side*side if w==2 else 0)
                r *= leaf_r
                for _ in range(j):
                    a,r = 14180*a+104810*w*side*side,14180*r
                    side *= 32
                if side<hi:
                    raise ArithmeticError(("padding",recipe))
                lines.append((r,a+20*w*side*side,recipe))
            # The order needed for the covering argument is increasing products.
            if any(x[0]>=y[0] for x,y in zip(lines,lines[1:])):
                raise ArithmeticError("rank order")
            if worst(lo,w,lines)*10000>TARGET:
                raise ArithmeticError(("uncovered corner",w,lo,hi))
            intervals[w] += 1
            plans[w] += len(lines)
    if top!={1:N,2:N}:
        raise ArithmeticError("missing interval")
    print("Verified intervals",intervals[1:],"plans",plans[1:])


FILE = Path(__file__).with_name("joint-grid.tsv")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate",action="store_true",help="also compare search output")
    parser.add_argument("--receipts-only",action="store_true",help="assume the lower bounds")
    args = parser.parse_args()
    if not args.receipts_only:
        import weighted_tail
        weighted_tail.check_induction()
        weighted_tail.profile()
        weighted_tail.finite()
        check_linear()
    replay()
    if args.regenerate and generate().encode()!=FILE.read_bytes():
        raise ArithmeticError("different search output")
