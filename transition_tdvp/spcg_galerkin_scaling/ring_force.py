"""Odd diagonal two-site variational velocities. State-space length is 2**N."""
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import LinearOperator,lsmr
from ..adaptive_stabilized.scan_tdvp import parity


class OddFrame:
    """Projector in the intersection of the two-site tangent frame and odd support.

    Prefix and suffix Schmidt spaces are closed under prefix/suffix parity, so their
    orthogonal projectors commute with joint parity. Enforce the restriction on
    both input and output. No frame matrix is assembled during a trajectory.
    """
    def __init__(self,cores):
        self.n=len(cores)
        self.odd=parity(self.n).astype(bool)
        right=[None]*(self.n+1)
        right[-1]=np.ones((1,1))
        carry=np.ones((1,1))
        for j in range(self.n-1,1,-1):
            a=cores[j]
            block=((a.reshape(-1,a.shape[-1])@carry)@right[j+1]).reshape(a.shape[0],-1)
            q,r=np.linalg.qr(block.T,mode="reduced")
            right[j],carry=q.T,r.T
        left=np.ones((1,1))
        self.blocks=[]
        for j in range(self.n-1):
            a=cores[j]
            basis=a.reshape(2*a.shape[0],a.shape[-1])
            size=basis.shape[0]
            q=(np.eye(size) if j==self.n-2 else
               np.linalg.qr(basis,mode="complete")[0][:,basis.shape[1]:])
            if q.shape[1]:
                prefix=np.einsum("ab,bsk->ask",left,q.reshape(a.shape[0],2,-1)).reshape(left.shape[0]*2,-1)
                self.blocks.append((prefix,right[j+2]))
            left=(left@a.reshape(a.shape[0],-1)).reshape(-1,a.shape[2])

    def project(self,vec):
        out=np.zeros_like(vec)
        source=vec*self.odd
        for l,r in self.blocks:
            # Split out physical site j+1, which is free on the two-site variation.
            local=(l.T@source.reshape(l.shape[0],-1)).reshape(-1,r.shape[1])@r.T
            out+=(l@(local@r).reshape(l.shape[1],-1)).ravel()
        return out*self.odd

    def basis(self):
        """Independent rank extraction in the compact odd Hilbert space, diagnostic only."""
        indices=np.flatnonzero(self.odd)
        if len(indices)>1024: raise ValueError("explicit diagnostic frame limited to 1024 odd states")
        col=np.zeros(len(self.odd))
        p=np.empty((len(indices),len(indices)))
        for k,i in enumerate(indices):
            col[i]=1.
            p[:,k]=self.project(col)[indices]
            col[i]=0.
        e,u=np.linalg.eigh((p+p.T)/2)
        return u[:,e>.5],float(np.linalg.norm(p@p-p)),float(np.linalg.norm(p-p.T))


def product_metric(x,n):
    rho=x*x
    mass=np.ones(1)
    for j in range(n):
        marginal=rho.reshape(2**j,2,-1).sum(axis=(0,2))
        local=1/np.sqrt(np.maximum(1e-12,marginal))
        mass=np.kron(mass,local/local.max())
    return mass


def pcg(action,b,z0,precondition,gap,goal,budget=400):
    """Terminate on a recomputed Euclidean forward-error bound for the positive range."""
    x=z0.copy()
    r=b-action(x)
    initial=np.linalg.norm(r)
    tol=max(2e-16*np.linalg.norm(b),gap*goal)
    tries=0
    direction=None;rz_old=None
    while np.linalg.norm(r)>tol and tries<budget:
        z=precondition(r)
        rz=float(r@z)
        if rz<=0:break
        direction=z if direction is None else z+(rz/rz_old)*direction
        ad=action(direction)
        curvature=direction@ad
        if curvature<=0:break
        x+=rz/curvature*direction
        r-=rz/curvature*ad
        rz_old=rz
        tries+=1
        if tries%40==0:
            r=b-action(x)
            direction=None
    residual=np.linalg.norm(b-action(x))
    return x,dict(iterations=tries,initial_residual=float(initial),residual=float(residual),
                  forward_bound=float(residual/gap),goal=float(goal),converged=bool(residual<=max(2*tol,5e-15*np.linalg.norm(b))))


def forces(x,cores,rhs,method,*,rtol=1e-7,diagnostics=False):
    start=perf_counter()
    f=OddFrame(cores)
    t1=perf_counter()
    odd=f.odd; xodd=x[odd]
    if xodd.min() <= 1e-12*xodd.max():raise ArithmeticError("unresolved_or_signed_occupied_root")
    gap=2*xodd.min()
    # The cold-start ablation uses a RHS-based accuracy scale. Neither its
    # starting state nor its tolerance requires the unconstrained force.
    cold=method=="G-P0" and not diagnostics
    star=None if cold else np.divide(rhs,2*x,out=np.zeros_like(rhs),where=odd)
    fa=None if cold else f.project(star)
    projection_seconds=perf_counter()-t1
    scale=np.linalg.norm(rhs)/(2*xodd.max()) if method=="G-P0" else np.linalg.norm(star)
    goal=rtol*max(scale,1e-10)
    b=f.project(rhs)
    act=lambda y:f.project(2*x*y)
    inv=np.divide(1.,2*x,out=np.zeros_like(x),where=odd)
    rev=lambda y:f.project(inv*y)
    stats=dict(iterations=0,converged=True,residual=0.,forward_bound=0.,goal=goal)
    if method=="A-PCG":
        weight=product_metric(x,f.n)
        ambient,stats=pcg(lambda y:2*x*y,rhs,np.zeros_like(x),lambda y:weight*y,gap,goal)
        chosen=f.project(ambient)
    elif method=="E-A":
        chosen=fa
    elif method in ("G-P","G-P0","G-I","G-product"):
        metric=(rev if method in ("G-P","G-P0") else (lambda y:y))
        if method=="G-product":
            weight=product_metric(x,f.n)
            metric=lambda y:f.project(weight*y)
        # Ambient inverse is available explicitly on this diagonal algebra. Its
        # projection is only the starting guess; every trial solves the Galerkin equation.
        chosen,stats=pcg(act,b,np.zeros_like(x) if method=="G-P0" else fa,metric,gap,goal)
    elif method=="G-LSMR":
        # Same zero start and stopping conventions as projected.projected_force.
        # Use P D P on the surrounding vector space for a symmetric rmatvec.
        op=lambda y:act(f.project(y))
        operator=LinearOperator((len(x),len(x)),matvec=op,rmatvec=op,dtype=float)
        raw,stop,it,*_=lsmr(operator,b,atol=1e-5*rtol,btol=.5*rtol,conlim=0,maxiter=120)
        chosen=f.project(raw)
        residual=float(np.linalg.norm(b-act(chosen)))
        stats.update(iterations=int(it),lsmr_stop=int(stop),residual=residual,
                     forward_bound=residual/gap,converged=bool(residual/gap<=goal))
    elif method=="E-G":
        basis,_,_=f.basis()
        k=basis.T@((2*xodd[:,None])*basis)
        chosen=np.zeros_like(x)
        chosen[odd]=basis@np.linalg.solve(k,basis.T@rhs[odd])
    else: raise ValueError(method)
    used=chosen-x*(x@chosen)
    stats.update(frame_seconds=t1-start,one_projection_seconds=projection_seconds,
                 force_norm=float(np.linalg.norm(used)),gap=float(gap),
                 condition_upper=float(xodd.max()/xodd.min()),radial=float(x@chosen),
                 null_source=float(np.linalg.norm(rhs[~odd])),full_residual=float(np.linalg.norm(2*x*chosen-rhs)))
    if diagnostics:
        stats.update(frozen(x,rhs,f,star,fa,chosen))
    return used,stats


def frozen(x,rhs,frame,star,fa,chosen):
    odd=frame.odd
    b=frame.project(rhs)
    off=star-fa
    coupling=frame.project(2*x*off)
    if odd.sum()<=512:
        B,idem,adj=frame.basis()
        K=B.T@((2*x[odd,None])*B)
        eig,U=np.linalg.eigh(K)
        v=np.zeros_like(x)
        v[odd]=B@(U@((U.T@(B.T@rhs[odd]))/eig))
        solcoupling=np.zeros_like(x)
        solcoupling[odd]=B@np.linalg.solve(K,B.T@coupling[odd])
        limit="direct_odd_K"
        extra=dict(dimension=len(eig),frame_idempotence=idem,frame_selfadjoint=adj,
                   min_K=float(eig[0]),max_K=float(eig[-1]),coupling_identity_residual=float(np.linalg.norm((v-fa)-solcoupling)))
    else:
        gap=2*x[odd].min()
        inv=np.divide(1.,2*x,out=np.zeros_like(x),where=odd)
        v,e=pcg(lambda z:frame.project(2*x*z),b,fa,lambda z:frame.project(inv*z),gap,
                1e-11*max(np.linalg.norm(star),1e-10),1000)
        limit="refined_range_bounded_CG"
        extra=dict(projected_forward_bound=e["forward_bound"],converged=e["converged"])
    def length(y):return float(np.linalg.norm(y))
    def weighted(y):return float(np.sqrt(max(0.,(2*x*y)@y)))
    da=v-fa;rad=da-x*(x@da)
    return dict(comparison_type=limit,proj=length(da),proj_relative=length(da)/max(length(v),1e-12),
                radial_proj=length(rad),off=length(off),off_relative=length(off)/max(length(star),1e-12),
                coupling=length(coupling),coupling_relative=length(coupling)/max(length(b),1e-12),
                chosen_vs_FA=length(chosen-fa),chosen_vs_FG=length(chosen-v),rhs_norm=length(rhs),
                fa_norm=length(fa),fg_norm=length(v),A_projected_residual=length(frame.project(2*x*fa-rhs)),
                G_projected_residual=length(frame.project(2*x*v-rhs)),G_full_residual=length(2*x*v-rhs),
                A_unweighted=length(fa-star),G_unweighted=length(v-star),
                A_weighted=weighted(fa-star),G_weighted=weighted(v-star),**extra)
