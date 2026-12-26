"""The regular triangle on rows/inner 0,1 and columns 1,2 of the 13-gate formula."""
from fractions import Fraction
from itertools import permutations, product
from math import sqrt

from structured_cubes import gates as signed, support

# (a,b) denotes a+b*sqrt(3). All emitted coefficients have denominator six.
ONE = (6,0)
POINTS = (((2,0),(0,0)), ((-1,0),(0,1)), ((-1,0),(0,-1)))


def mul(x,y):
    a,b = x
    c,d = y
    return (a*c+3*b*d, a*d+b*c)


def edge(i,j):
    return [[mul(u,(x-a,y-b)) for (x,y),(a,b) in zip(POINTS[j],POINTS[i])]
            for u in POINTS[i]]


def exact():
    def embed(a,b,c):
        # The trace test's (j,i) coefficient contributes to output (i,j).
        return [{(i,j+offset):matrix[j][i] if transpose else matrix[i][j]
                 for i,j in product(range(2),repeat=2)
                 if (matrix[j][i] if transpose else matrix[i][j]) != (0,0)}
                for matrix,offset,transpose in ((a,0,False),(b,1,False),(c,1,True))]
    trace = [[ONE,(0,0)],[(0,0),ONE]]
    yield embed(trace,trace,trace)
    for i,j,k in permutations(range(3)):
        yield embed(edge(i,j),edge(j,k),edge(k,i))
    for term in list(signed(3,True))[7:]:
        yield [{ij:(6*v,0) for ij,v in form.items()} for form in term]


def gates():
    """Return ordinary real signed forms, rounded to FP32 only in the benchmark."""
    return [[{ij:(a+b*sqrt(3))/6 for ij,(a,b) in form.items()} for form in term]
            for term in exact()]


def check():
    coefficients = {}
    phi = Fraction(0)
    for term in exact():
        energy = (1,0)
        for form in term:
            squares = [mul(x,x) for x in form.values()]
            energy = mul(energy,tuple(map(sum,zip(*squares))))
        assert energy[1] == 0
        phi += Fraction(energy[0],6**6)
        for (a,x),(b,y),(c,z) in product(*(form.items() for form in term)):
            u,v = mul(mul(x,y),z)
            r,s = coefficients.get((a,b,c),(0,0))
            coefficients[a,b,c] = r+u,s+v
    expected = {((i,h),(h,j),(i,j)):(6**3,0) for i,h,j in support(3,True)}
    assert {p:v for p,v in coefficients.items() if v!=(0,0)} == expected
    assert len(gates()) == 13 and phi == Fraction(254,9)
    return phi


if __name__ == "__main__":
    print("Verified all 13 gates over Q(sqrt(3)), Phi =",check())
