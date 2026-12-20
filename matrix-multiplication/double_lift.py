"""Fuse independently ordered LITA lifts for the three slots of a tensor product.

Use two bases and up to four binary factors per base, exactly as in the
standalone control. The two lifts precede either expanding suffix. The
test map is transposed after reordering. See double-lift.md for the proof.
"""
from array import array
from dataclasses import dataclass
from functools import cache
from itertools import combinations, combinations_with_replacement

from batch_only import BASES
from lift_prefix import slot_stats
from path_prices import steps
from section_total import ceil
from weighted_cover import Prices


@dataclass(frozen=True)
class Cut:
    side: int
    rank: int
    paths: int
    wires: int
    front: tuple
    back: tuple

    @property
    def mapped(self):
        return self.rank-self.paths

    @property
    def singles(self):
        return self.rank-4*self.paths

    def stages(self, slot):
        return ((self.side**2, self.wires, self.front[slot]),
                (self.wires, self.mapped, self.back[slot]))


@cache
def cuts():
    """The live width and forward charges in each of the 28 bases."""
    out = {}
    for entry, (_,_,_,n,j) in zip(steps(closing=True,gauge=True),BASES,strict=True):
        if n < 10 or j:
            continue
        d,r,a,e,q,rebate = entry
        l,k = zip(*(slot_stats(n,s,True) for s in range(3)),strict=True)
        # Relative to slots 1 and 2, slot 0 has extra triangle scales,
        # boundary scales and a different first center circuit.
        h = n//2
        extra = 4*h*(h-1)+13*h+5+2
        other,rem = divmod(a-(r-n*n)-sum(l)-extra,3)
        c = Cut(n,r,e,k[0],l,(other+extra,other,other))
        if (d != n or q != 1 or e != rebate or rem or len(set(k)) != 1
                or not n*n < c.wires < c.mapped or c.singles < 0):
            raise ArithmeticError(("invalid split",entry))
        for slot in range(3):
            x,y = c.stages(slot)
            # Uniform separation lets each front precede every back, even
            # across unequal bases. Internal binary stages have ratio one.
            if not (x[2] > 10*(x[1]-x[0]) and 2*(y[1]-y[0]) < y[2] < 3*(y[1]-y[0])):
                raise ArithmeticError("incompatible exchange order")
        out[n] = c
    if len(out)!=28:
        raise ArithmeticError("missing bases")
    return out


def joint_maps(a,b):
    """Linear bill including one transposed slot, before binary factors."""
    total = a.mapped*b.mapped-(a.side*b.side)**2
    for s in range(3):
        total += min(a.front[s]*b.side**2+b.front[s]*a.wires,
                     b.front[s]*a.side**2+a.front[s]*b.wires)
        total += min(a.back[s]*b.wires+b.back[s]*a.mapped,
                     b.back[s]*a.wires+a.back[s]*b.mapped)
    return total


@dataclass(frozen=True)
class Pair:
    first: int
    second: int
    levels: int
    side: int
    maps: int
    weights: tuple


@cache
def rates():
    out = []
    for a,b in combinations_with_replacement(cuts().values(),2):
        m = a.mapped*b.mapped
        total = joint_maps(a,b)
        paths = (a.singles*b.singles, a.singles*b.paths+b.singles*a.paths, a.paths*b.paths)
        for j in range(9):
            q,h = 7**j,4**j
            d = a.side*b.side*2**j
            linear = h*total+4*m*(q-h)+3*j*d*d//4
            out.append(Pair(a.side,b.side,j,d,linear,tuple(k*q for k in paths)))
    return tuple(out)


def price(n, t):
    """Padded pair prices for one internal coordinate system."""
    w = t[0].width
    u,v,z = (t[i].value for i in range(3))
    best = array("Q",[2**64-1])*(n+1)
    best[0] = 0
    which = array("H",[0])*(n+1)
    for j,r in enumerate(rates()):
        x,y,h = r.weights
        for k in range(1,ceil(n,r.side)+1):
            end = min(n,r.side*k)
            cost = x*u[k]+y*v[k]+h*z[k]+w*r.maps*k*k
            if cost < best[end]:
                best[end] = cost
                which[end] = j
    for i in range(n-1,0,-1):
        if best[i] > best[i+1]:
            best[i],which[i] = best[i+1],which[i+1]
    return Prices(w,best,which)


def witness(t, n):
    r = rates()[t.path[n]]
    return r,ceil(n,r.side)


def exhaustive(a,b,slot):
    """All six interleavings of the two real forward tapes at this cut."""
    values = []
    for first in combinations(range(4),2):
        live = [a.side**2,b.side**2]
        axis = [iter(t.stages(slot)) for t in (a,b)]
        cost = 0
        for i in range(4):
            label = int(i not in first)
            n,m,operations = next(axis[label])
            if n != live[label]:
                raise ArithmeticError("illegal interleaving")
            cost += operations*live[1-label]
            live[label] = m
        values.append(cost)
    return min(values)


def verify():
    """Check the exchange against both orders and all binary placements."""
    from lift_prefix import trace
    for n,a in cuts().items():
        for slot in range(3):
            if trace(n,slot,True) != a.front[slot]+a.back[slot]:
                raise ArithmeticError(("slot charge",n,slot))
    old = {(b,j):(d,r,a-rebate,r-e*q) for (d,r,a,e,q,rebate),(_,_,_,b,j)
           in zip(steps(closing=True,gauge=True),BASES,strict=True) if b>=10}
    count = 0
    for tag in rates():
        a,b = cuts()[tag.first],cuts()[tag.second]
        if tag.levels == 0:
            expected = sum(exhaustive(a,b,s) for s in range(3))
            if tag.maps != expected+a.mapped*b.mapped-tag.side**2:
                raise ArithmeticError(("interleaved maps",tag))
        x,y,z = tag.weights
        for left,right in ((a,b),(b,a)):
            for j in range(5):
                i = tag.levels-j
                if i not in range(5):
                    continue
                d,r,l,m = old[left.side,j]
                h,s,k,p = old[right.side,i]
                if not (d*h == tag.side and x+4*y+16*z == r*s
                        and x+3*y+9*z == m*p and tag.maps < l*h*h+m*k):
                    raise ArithmeticError(("ordinary price",left,right,i,j))
                count += 1
            if a == b:
                break
    if len(rates()) != 3654 or count != (28*5)**2:
        raise ArithmeticError("incomplete placements")
    r = rates()[0]
    x,y,z = r.weights
    if r.side!=100 or r.maps+x+5*y+23*z != 4361300:
        raise ArithmeticError("order-100 fixture")
    print("Checked 84 slot tapes, 406 pairs, 3654 steps and", count, "ordered placements.")


if __name__ == "__main__":
    verify()
