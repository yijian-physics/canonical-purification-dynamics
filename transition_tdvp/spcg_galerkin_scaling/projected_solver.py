"""Projected Sylvester solvers. Tensor contractions are the default; dense validation is opt-in."""
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator,lsmr
from factor_tdvp.tangent_solver import tn,mpo,matrix
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from galerkin_sylvester_tdvp.galerkin_solver import _geometric_reduce
from ..projected import _LEFT,_COORDS,_check_hermitian
from ..exact_solver_comparison.solvers import dense_columns
from .charge_frame import make_space


def columns(space,max_elements=8_000_000):
    """Physical row-major matrix columns for small explicit validation."""
    rows=4**space.frame.n
    if rows*space.dimension>max_elements:
        raise ValueError("explicit restricted frame exceeds the diagnostic element cap")
    if space.support=="none": return dense_columns(space.frame)
    if rows*space.frame.dimension<=max_elements:
        full=dense_columns(space.frame)
        out=np.empty((rows,space.dimension),complex)
        for j,parts in enumerate(space.blocks):
            lo,hi=space.frame.offsets[j:j+2]
            for s in parts:
                block=np.kron(s.left,s.right)
                if s.paired: block=np.sqrt(2.)*np.concatenate((block.real,-block.imag),axis=1)
                out[:,s.start:s.stop]=full[:,lo:hi]@block
        return out
    eye=np.eye(space.dimension)
    return np.column_stack([matrix(space.decode(v)).ravel() for v in eye])


def _environments(frame,ops):
    left=[np.ones((1,1,1),complex)]
    for a,o in zip(frame.left.tensors,ops):
        left.append(np.einsum("aub,asr,usvt,bvh->rth",left[-1],a.conj(),o,a,optimize=True))
    right=[None]*(frame.n+1)
    right[-1]=left[0]
    for i in range(frame.n-1,-1,-1):
        a=frame.right.tensors[i]
        right[i]=np.einsum("asr,usvt,bvh,rth->aub",a.conj(),ops[i],a,right[i+1],optimize=True)
    return left,right


def jacobi_diagonal(space,ops):
    """Diagonal of K before charge rotation; fixed environment contractions, no K columns."""
    frame=space.frame
    left,right=_environments(frame,ops)
    values=[]
    for j,q in enumerate(frame.complements):
        tile=np.einsum("aub,usvt->asbvt",left[j],ops[j]).reshape(q.shape[0],q.shape[0],-1)
        ld=np.einsum("iq,ijw,jq->qw",q.conj(),tile,q,optimize=True)
        suffix=right[j+frame.width]
        if frame.width==2:
            rd=np.einsum("wssu,rur->wsr",ops[j+1],suffix,optimize=True).reshape(ld.shape[1],-1)
        else:
            rd=np.einsum("rur->ur",suffix)
        values.append(2*(ld@rd).real.ravel())
    return np.concatenate(values)


class Problem:
    def __init__(self,x,rhs,support,cutoff):
        if x.n!=rhs.n or _check_hermitian(x)==0:
            raise ValueError("a nonzero Hermitian root and matching source chain are required")
        self.source_norm=_check_hermitian(rhs)
        self.space=make_space(x,support)
        self.x,self.rhs,self.cutoff=x,rhs,cutoff
        self.b=self.space.encode(rhs)
        self.ops=[np.einsum("asb,ist->aitb",c,_LEFT) for c in x.tensors]
        self.matvecs=0
        self.work_bond=0
        self.action_seconds=0.

    def apply(self,v):
        start=perf_counter()
        frame=self.space.frame
        decoded=frame.decode(self.space.lift(v))
        self.work_bond=max(self.work_bond,decoded.bond_dimension())
        result=2*self.space.restrict(encode_action(frame,self.ops,decoded).real)
        self.matvecs+=1
        self.action_seconds+=perf_counter()-start
        return result

    def metric(self,name):
        if name=="identity": return lambda z:z
        if name=="jacobi":
            diag=jacobi_diagonal(self.space,self.ops)
            inverse=1/np.maximum(abs(diag),max(1e-14,1e-8*np.max(abs(diag))))
            return lambda z:self.space.restrict(inverse*self.space.lift(z))
        if name!="product": raise ValueError("unknown metric")
        weights=mpo.product_preconditioner(self.x)
        # Local Pauli coefficients of Y -> W Y W for a positive product W.
        ops=[(_COORDS.conj()@np.kron(w,w.T)@_COORDS.T).reshape(1,4,4,1) for w in weights]
        frame=self.space.frame
        return lambda z:self.space.restrict(encode_action(frame,ops,frame.decode(self.space.lift(z))).real)


def explicit_system(problem):
    B=columns(problem.space)
    x=matrix(problem.x)
    k=problem.space.dimension
    bases=B.T.reshape(k,*x.shape)
    K=2*(B.conj().T@(x@bases).reshape(k,-1).T).real
    return B,(K+K.T)/2


def _solver(apply,b,precondition,method,rtol,atol,budget):
    if np.linalg.norm(b)<=atol:return np.zeros_like(b),0,0
    shape=(len(b),len(b))
    op=LinearOperator(shape,matvec=apply,rmatvec=apply,dtype=float)
    if method=="pcg":
        v=np.zeros_like(b)
        r=b.copy()
        z=precondition(r)
        slope=float(r@z)
        direction=z.copy()
        threshold=max(atol,rtol*np.linalg.norm(b))
        for i in range(1,budget+1):
            action=apply(direction)
            curvature=float(direction@action)
            if curvature<=0 or slope<=0 or not np.isfinite(curvature+slope):
                return v,i,-1
            alpha=slope/curvature
            v+=alpha*direction
            r-=alpha*action
            if np.linalg.norm(r)<=threshold:return v,i,0
            z=precondition(r)
            next_slope=float(r@z)
            direction=z+(next_slope/slope)*direction
            slope=next_slope
        return v,budget,budget
    v,stop,i,*_=lsmr(op,b,atol=1e-5*rtol,btol=.5*rtol,conlim=0.,maxiter=budget)
    return v,int(i),int(stop)


def projected_force(x,rhs,*,support="none",solver="product",positive_lower_bound=None,
                    rtol=1e-7,atol=1e-12,maxiter=100,cutoff=1e-12,dense_range=False):
    """Invert the projected Sylvester operator in two-site variation coordinates.

    The caller may supply a strictly positive lower bound on X on the complete
    occupied working support. Otherwise PCG requires the opt-in explicit range
    audit. The latter is a small-system diagnostic with its own allocation guard.
    """
    if solver not in ("lsmr","identity","product","jacobi","exact"):raise ValueError("unknown solver")
    if x.n!=rhs.n or not np.isfinite([rtol,atol,cutoff]).all() or not (0<rtol<1 and atol>=0 and 0<cutoff<1):
        raise ValueError("invalid chain lengths or tolerances")
    if int(maxiter)!=maxiter or maxiter<1:raise ValueError("a positive iteration budget is required")
    if positive_lower_bound is not None and (not np.isfinite(positive_lower_bound) or positive_lower_bound<0):
        raise ValueError("invalid positivity bound")
    started=perf_counter()
    p=Problem(x,rhs,support,cutoff)
    b=p.b
    method="pcg" if solver not in ("lsmr","exact") and positive_lower_bound else "lsmr"
    size=float(np.linalg.norm(b))
    spec={}
    apply=p.apply
    expand=lambda z:z
    reduce=lambda z:z
    B=K=range_basis=None
    explicit=bool(dense_range or solver=="exact")
    if explicit:
        B,K=explicit_system(p)
        eig,U=np.linalg.eigh(K)
        floor=cutoff*float(np.max(abs(eig)))
        keep=abs(eig)>floor
        null_weight=float(np.linalg.norm(U[:,~keep].T@b))
        spec=dict(retained=int(sum(keep)),nullity=int(sum(~keep)),null_source_norm=null_weight,
                  min_projected_eigenvalue=float(eig[0]),threshold=floor)
        if solver=="exact":
            v=U[:,keep]@((U[:,keep].T@b)/eig[keep])
            count=stop=0
            method="spectral"
        elif solver!="lsmr" and eig[0]>=-floor and null_weight<=max(atol,rtol*size):
            method="pcg"
            if not np.all(keep):
                range_basis=U[:,keep]
                expand=lambda z:range_basis@z
                reduce=lambda z:range_basis.T@z
            apply=lambda z:reduce(K@expand(z))
        else:
            method="lsmr"
            if solver!="lsmr" and not np.all(keep):
                # For an audited indefinite/incompatible solve use the same
                # numerical null gauge as E-II, even when a discarded level is
                # small but nonzero. The historical LSMR comparator stays raw.
                range_basis=U[:,keep]
                expand=lambda z:range_basis@z
                reduce=lambda z:range_basis.T@z
            apply=lambda z:reduce(K@expand(z))
    setup=perf_counter()-started
    mt=perf_counter()
    if method=="pcg":
        if explicit and solver=="product":
            w=np.array([[1.]])
            for local in mpo.product_preconditioner(x):w=np.kron(w,local)
            tiles=B.T.reshape(p.space.dimension,*w.shape)
            M=(B.conj().T@(w@tiles@w).reshape(len(tiles),-1).T).real
            metric=lambda z:reduce(M@expand(z))
        else:
            action=p.metric(solver)
            metric=lambda z:reduce(action(expand(z)))
    else: metric=None
    metric_setup=perf_counter()-mt
    krylov=perf_counter()
    krylov_calls=0
    action_time=0.
    breakdown=False
    def counted(z):
        nonlocal krylov_calls,action_time
        t=perf_counter()
        value=apply(z)
        krylov_calls+=1
        action_time+=perf_counter()-t
        return value
    if solver!="exact":
        vc,count,stop=_solver(counted,reduce(b),metric,method,rtol,atol,maxiter)
        if method=="pcg" and stop==-1:
            # Losing positivity invalidates the CG recurrence. A zero-start
            # unpreconditioned solve leaves the Euclidean null gauge fixed.
            breakdown=True
            method="lsmr_after_curvature_loss"
            vc,extra,stop=_solver(counted,reduce(b),None,"lsmr",rtol,atol,max(1,maxiter-count))
            count+=extra
        v=expand(vc)
    iterative_seconds=perf_counter()-krylov
    raw_out=p.space.decode(v)
    out=_geometric_reduce(raw_out)
    residual=K@v-b if explicit else p.apply(v)-b
    pres=float(np.linalg.norm(residual))
    raw_product=mpo.multiply(x,out)
    full=_geometric_reduce(raw_product)
    anticommutator=tn.add(full,mpo.adjoint(full))
    raw_residual=tn.add(anticommutator,rhs,beta=-1.)
    rest=_geometric_reduce(raw_residual)
    work_bonds=[value.bond_dimension() for value in
                (raw_out,out,raw_product,full,anticommutator,raw_residual,rest)]
    fullres=float(tn.norm(rest))
    stored_pres=float(np.linalg.norm(p.space.encode(rest)))
    threshold=max(atol,rtol*size)
    rounding=20*np.finfo(float).eps*p.source_norm
    status="converged" if max(pres,stored_pres)<=threshold*1.00001+rounding else "residual_above_tolerance"
    if spec.get("null_source_norm",0.)>threshold:status="incompatible_kernel"
    return out,dict(status=status,iterations=count,stop=stop,requested_metric=solver,linear_method=method,
                    dense_range=explicit,dimension=p.space.dimension,full_frame_dimension=p.space.frame.dimension,
                    frame_setup_seconds=p.space.setup_seconds,system_setup_seconds=setup,
                    metric_setup_seconds=metric_setup,solve_seconds=iterative_seconds,matvecs=krylov_calls,curvature_failure=breakdown,
                    matvec_seconds=action_time,tensor_action_seconds=p.action_seconds,decode_work_bond=p.work_bond,
                    peak_measured_bond=max(p.work_bond,*work_bonds),
                    projected_residual_abs=stored_pres,coordinate_residual_abs=pres,
                    projected_rhs_norm=size,full_residual_abs=fullres,
                    range_policy=(("explicit_positive_range" if method=="pcg" else "explicit_resolved_ls_range")
                                  if range_basis is not None else method),
                    **spec)
