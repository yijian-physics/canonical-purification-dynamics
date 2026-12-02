"""Outward initial root/density allowances from the actual binary uniform-odd TT.

Only low-bond tensors for the initialization enter these exact integer moment
contractions. The number of scalar operations is polynomial in N and bond;
no population vector or independent physical trajectory is used.
"""
from fractions import Fraction
from math import isqrt,prod
import numpy as np


def _dyadic_cores(train):
    if len(train.q) != len(train.a)+1 or list(train.q[0])!=[0] or list(train.q[-1])!=[1]:
        raise ValueError("expected an open odd-parity train")
    for a,l,r in zip(train.a,train.q,train.q[1:]):
        if not np.isrealobj(a) or not np.all(np.isfinite(a)):raise ValueError("finite real cores required")
        allowed=(l[:,None,None]^np.arange(2)[None,:,None])==r[None,None,:]
        if np.any(a[~allowed]):raise ValueError("even-sector leakage cannot be silently discarded")
        entries=[float(v).as_integer_ratio() for v in a.flat]
        den=max(d for _,d in entries)
        yield np.array([v*(den//d) for v,d in entries],dtype=object).reshape(a.shape),den


def _power_moment(arrays,order):
    env=np.ones(1,dtype=object)
    for a in arrays:
        ds=[]
        for i in (0,1):
            m=a[:,i,:];v=m
            for _ in range(order-1):v=np.kron(v,m)
            ds.append(v)
        env=env@(ds[0]+ds[1])
    return int(env[0])


def _sqrt_pair(x):
    """Enclose sqrt of a nonnegative rational with outward binary endpoints."""
    scale=1<<216
    if x<0:raise ArithmeticError("negative squared error")
    z=isqrt((x.numerator*scale*scale)//x.denominator)
    upper=z+int(z*z*x.denominator!=x.numerator*scale*scale)
    return Fraction(z,scale),Fraction(upper,scale)


def _float_up(x):
    y=float(x)
    return float(np.nextafter(y,np.inf)) if Fraction(y)<x else y


def uniform_odd_initial_bound(train):
    arrays,dens=zip(*_dyadic_cores(train))
    denominator=prod(dens)
    s,p,p2=(Fraction(_power_moment(arrays,k),denominator**k) for k in (1,2,4))
    r=1<<(len(arrays)-1)
    u=Fraction(1,r)
    density_fro2=p2-2*u*p+u
    density=_sqrt_pair(r*density_fro2)[1]
    rl,ru=_sqrt_pair(u)
    overlap_lower=(rl if s>=0 else ru)*s
    signed=_sqrt_pair(p+1-2*overlap_lower)[1]
    return dict(density=_float_up(density),cp=_float_up(signed),
                source="exact dyadic TT moments; outward square roots")
