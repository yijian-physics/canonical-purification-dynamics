"""Finite-channel preparations from vacuum in paired physical-site coordinates."""
import numpy as np
from scipy.linalg import expm
from factor_tdvp.tangent_solver import tn,mpo
from ..spcg_galerkin_scaling.tensor_runs import coherent_seed
from .coherent_algebra import multiply,compact,identity,dark_projector,Support


def _diagonal_train(weights,cap):
    a=tn.MPS(len(weights),max_bond=cap)
    a.tensors=[np.array([v[0],0.,0.,v[1]]).reshape(1,4,1) for v in weights]
    return a


def gaussian_open(n,dt,chi,work):
    """Independent pumping channels obtained by a unitary rotation of jump operators.

    In normal modes the finite channel acting on the vacuum is a product of
    independent Bernoulli occupations. This is used once, at the initial
    rank-opening event, without querying a trajectory/reference accessor.
    """
    jump=np.eye(n)[:-1]+np.eye(n,k=1)[:-1]
    _,s,V=np.linalg.svd(jump,full_matrices=True)
    rates=np.r_[s*s,0.]
    p=-np.expm1(-dt*rates)
    q=np.exp(-dt*rates)
    weights=np.stack((q,p),axis=1)
    inverse=np.zeros_like(weights)
    positive=weights>0
    inverse[positive]=weights[positive]**(-.25)
    x=_diagonal_train(np.sqrt(weights),work)
    C=_diagonal_train(inverse,work)
    u=V.T.copy()
    rotations=[]
    for j in range(n-1):
        for i in range(n-1,j,-1):
            a,b=u[i-1,j],u[i,j]
            r=np.hypot(a,b)
            if r==0:continue
            g=np.array([[a,b],[-b,a]])/r
            u[i-1:i+1]=g@u[i-1:i+1]
            rotations.append((i-1,g.T))
    for i,g in reversed(rotations):
        gate=np.eye(4)
        gate[np.ix_([2,1],[2,1])]=g
        paired=np.kron(gate,gate).reshape((2,)*8).transpose(0,2,1,3,4,6,5,7).reshape(16,16)
        x.apply_gate(i,2,paired);C.apply_gate(i,2,paired)
    sup=Support(dark_projector(n),True)
    stored=sup.store(x,chi)
    eps=float(sum(np.sqrt(x.discarded_weights)))+tn.distance(x,stored)
    return stored,C,sup,dict(backend="vacuum_gaussian_finite_channel",dense_startup=False,root_trunc_bound=eps,
                seed_density_bound=2*eps,seed_support=sup.leak(stored),whitener_discard=float(sum(np.sqrt(C.discarded_weights))))


def spin_channel(n,dt,work):
    """Apply each commuting dephasing semigroup, including both exterior bonds."""
    x=np.array([[0.,1.],[1.,0.]])
    j=np.kron(np.eye(2),x)+np.kron(x,np.eye(2))
    def dephase(a):
        d=len(a);z=a@a
        return expm(dt*(np.kron(a,a)-.5*(np.kron(z,np.eye(d))+np.kron(np.eye(d),z.T))))
    two=dephase(j).reshape((2,)*8).transpose(0,2,1,3,4,6,5,7).reshape(16,16)
    rho=tn.vacuum(n);rho.max_bond=work
    for i in range(n-1):rho.apply_gate(i,2,two)
    for i in (0,n-1):rho.apply_gate(i,1,dephase(x))
    return rho,float(np.sqrt(rho.discarded_weights).sum())


def _root_pair(a,I,work,steps):
    """Coupled polynomial Newton–Schulz square root and inverse square root.

    Compression can break commutation. Nothing downstream assumes these are
    exact functions: whitening and seed-density residuals are checked afresh.
    """
    scale=tn.norm(a)
    y,z=tn.scale(a,1/scale),I
    def cut(q):return tn.compress(q,work,tolerance=1e-14)[0]
    converged=False
    for i in range(steps):
        zy=multiply(z,y)
        change=tn.distance(zy,I)
        if change<1e-8:
            converged=True;break
        if not np.isfinite(change) or change>10*tn.norm(I):break
        f=tn.add(I,zy,alpha=1.5,beta=-.5)
        y,z=cut(multiply(y,f)),cut(multiply(f,z))
    return tn.scale(y,np.sqrt(scale)),tn.scale(z,1/np.sqrt(scale)),dict(iterations=i+1,converged=converged,inverse_residual=change)


def spin_open(n,dt,chi,work,regularization=1e-10):
    rho,tail=spin_channel(n,dt,work)
    I=identity(n);sup=Support(I,False)
    y,_,first=_root_pair(tn.add(rho,I,beta=regularization),I,work,48)
    stored=sup.store(y,chi)
    _,C,second=_root_pair(stored,I,work,48)
    defect=tn.distance(multiply(stored,stored),rho)
    return stored,C,sup,dict(backend="commuting_channels_newton_schulz",dense_startup=False,regularization=regularization,
            density_channel_tail=tail,seed_density_bound=2**(n/2)*(tail+defect),newton=[first,second])


def prepare(model,dt,chi,work,mode="native"):
    if mode=="native":
        return (gaussian_open if model.fermion else spin_open)(model.n,dt,chi,work)
    pair,s,info=coherent_seed(model,dt,chi,chi)
    return pair.x,s.C,Support(s.P,model.fermion),dict(backend="dense_common_finite_channel",dense_startup=True,
            seed_min_on_support=info["seed_min_on_support"],seed_support=info["seed_support_leak"])


def audit_stored(x,c,support,work):
    """Endpoint-only sign audit, with a fresh inverse if sparse transport stalls."""
    from .coherent_algebra import white_test
    c,sign=white_test(x,c,support,max_updates=18)
    if sign["ok"] or sign.get("reason")=="stored_dark_leak":return c,sign
    I=identity(x.n)
    xp=support.projected_exact(x)
    if support.dark:xp=tn.add(xp,tn.add(I,support.P,beta=-1.))
    _,fresh,iteration=_root_pair(xp,I,work,56)
    fresh,check=white_test(x,fresh,support,max_updates=18)
    check["fresh_from_stored_root"]=True
    check["newton_steps"]=iteration["iterations"]
    return fresh,check
