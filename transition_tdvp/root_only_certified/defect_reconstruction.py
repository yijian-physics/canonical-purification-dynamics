"""Bernstein control coefficients of the *scaled* physical defect h D_sigma.

An algebra supplies the represented square, bounded linear combination and true
generator action. A zero endpoint coefficient is retained as a symbolic zero.
"""
from math import comb
import numpy as np


class DenseOps:
    def __init__(self, generator):
        self.generator = generator

    def square(self, x):
        return x @ x

    def mix(self, terms):
        return sum(a*x for a,x in terms)

    def linear(self, x):
        return self.generator(x)


def bernstein_defects(x0,x1,h,ops,methods=("density","root","hermite")):
    if h<=0 or not np.isfinite(h):
        raise ValueError("interval width must be positive and finite")
    if not methods or set(methods)-{"density","root","hermite"}:
        raise ValueError("unknown or empty reconstruction")
    q0,q1=ops.square(x0),ops.square(x1)
    delta=ops.mix(((1,q1),(-1,q0)))
    f0,f1=ops.linear(q0),ops.linear(q1)
    result={}
    if "density" in methods:
        result["density"]=[ops.mix(((1,delta),(-h,f))) for f in (f0,f1)]
    if "root" in methods:
        # Delta^2 and delta q suffice even for noncommuting Hermitian roots.
        c=ops.square(ops.mix(((1,x1),(-1,x0))))
        lc=ops.linear(c)
        result["root"]=[ops.mix(((1,delta),(-1,c),(-h,f0))),
                        ops.mix(((1,delta),(-h/2,f0),(-h/2,f1),(h/2,lc))),
                        ops.mix(((1,delta),(1,c),(-h,f1)))]
    if "hermite" in methods:
        # P0'=hL(q0), P3'=hL(q1) by the definition using *true* L.
        # Analytically zero endpoints introduce no TT compression error.
        result["hermite"]=[None,
            ops.mix(((2,delta),(-4*h/3,f0),(-2*h/3,f1),(-h*h/3,ops.linear(f0)))),
            ops.mix(((2,delta),(-2*h/3,f0),(-4*h/3,f1),(h*h/3,ops.linear(f1)))),
            None]
    return result


def midpoint_subdivide(coefficients,ops,depth=1):
    if int(depth)!=depth or depth<0 or depth>8:
        raise ValueError("subdivision depth must be an integer from 0 through 8")
    blocks=[coefficients]
    for _ in range(depth):
        children=[]
        for block in blocks:
            layer=block
            left=[block[0]]; right=[block[-1]]
            while len(layer)>1:
                nxt=[]
                for a,b in zip(layer,layer[1:]):
                    terms=[(.5,e) for e in (a,b) if e is not None]
                    nxt.append(ops.mix(terms) if terms else None)
                layer=nxt
                left.append(layer[0]);right.append(layer[-1])
            children.extend((left,list(reversed(right))))
        blocks=children
    return blocks


def evaluate(coefficients,u):
    """Evaluate dense Bernstein coefficients for independent integral checks."""
    d=len(coefficients)-1
    return sum(comb(d,i)*u**i*(1-u)**(d-i)*v for i,v in enumerate(coefficients) if v is not None)
