"""Numerical search for the complex-structure case. No exactness by tolerance."""
import argparse
from itertools import combinations
import json

import numpy as np
from scipy.optimize import minimize


def target():
    eye=np.eye(4)
    return np.array([1j*np.kron(np.outer(i,j)-np.outer(j,i),np.eye(2))
                     for i,j in combinations(eye,2)])


def factors(x):
    z=x.view(np.complex128).reshape(-1,8)
    return z/np.linalg.norm(z,axis=1,keepdims=True)


def fit(x):
    z=factors(x)
    p=z[:,:,None]*z[:,None,:].conj()
    # Real least squares on the real and imaginary coordinates avoids
    # squaring the condition number by forming normal equations.
    b=p.reshape(len(z),64)
    c=np.linalg.lstsq(b.view(float).T,T.reshape(6,64).view(float).T,rcond=None)[0]
    r=(c.T@b).reshape(T.shape)-T
    return r,c


def loss(x):
    z=factors(x)
    r,c=fit(x)
    # Variable projection. The residual is orthogonal to all 17 projectors.
    g=4*np.einsum("tq,qij,tj->ti",c,r,z)
    g-=z*np.sum(g*z.conj(),axis=1,keepdims=True).real
    g/=np.linalg.norm(x.reshape(-1,16),axis=1,keepdims=True)
    return np.vdot(r,r).real,g.ravel().view(float)


T=target()
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--starts",type=int,default=8)
    ap.add_argument("--steps",type=int,default=2000)
    ap.add_argument("--rank",type=int,default=17)
    args=ap.parse_args()
    for seed in range(args.starts):
        rng=np.random.default_rng(seed)
        x=rng.normal(size=16*args.rank)
        v=rng.normal(size=x.size)
        d=(loss(x+1e-6*v)[0]-loss(x-1e-6*v)[0])/2e-6
        np.testing.assert_allclose(d,loss(x)[1]@v,rtol=1e-5,atol=1e-7)
        result=minimize(loss,x,method="L-BFGS-B",jac=True,
                        options=dict(maxiter=args.steps,ftol=1e-15,gtol=1e-10))
        r,c=fit(result.x)
        print(json.dumps(dict(seed=seed,steps=result.nit,rank=args.rank,
                  relative=float(np.linalg.norm(r)/np.linalg.norm(T)),
                  largest=float(abs(c).max()),status=result.message)),flush=True)
        if np.linalg.norm(r)<1e-5:
            with open(f"candidate-{args.rank}-{seed}.npz","xb") as f:
                np.savez(f,z=factors(result.x),c=c)
