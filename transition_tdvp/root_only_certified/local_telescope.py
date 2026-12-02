"""Independent one-step Hellinger bound for a dense *numerical* root pair."""
import numpy as np


def trace_norm(x):
    return float(np.abs(np.linalg.eigvalsh((x+x.conj().T)/2)).sum())


def root(x, power):
    eig,u=np.linalg.eigh((x+x.conj().T)/2)
    return (u*power(eig))@u.conj().T


def interval(x0,x1,h,generator,*,degree=48,tail_tol=1e-23):
    """Taylor's integral remainder uses trace contraction on Hermitian inputs."""
    if not h>0 or degree<1:raise ValueError("positive interval and degree required")
    term=x0@x0
    q=term.copy()
    for k in range(1,degree+2):
        term=(h/k)*generator(term)
        # Frobenius/rank upper bound avoids an eigensolve at each scaled term.
        tail=np.sqrt(len(term))*float(np.linalg.norm(term))
        if tail<=tail_tol or k==degree+1:break
        q+=term
    q=(q+q.conj().T)/2
    eig,u=np.linalg.eigh(q)
    qroot=(u*np.sqrt(np.maximum(0.,eig)))@u.conj().T
    clip=float(-np.minimum(0.,eig).sum())
    displacement=float(np.linalg.norm(root(x1,np.abs)-qroot))
    return dict(density=trace_norm(x1@x1-q)+tail,absolute_cp=displacement+np.sqrt(tail+clip),
                displacement=displacement,negative_mass=clip,tail=tail,degree=k-1)
