"""Matched finite-chain force, retraction, witness and symmetry controls.

Each accepted state retains its MPO gauge. Dense copies passed to the scorer
are observational. The hybrid predictor and correction controls receive only their declared density inputs.
"""
from dataclasses import dataclass
import numpy as np

from factor_tdvp.baseline import _legacy_module
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, mpo, tn
from transition_tdvp.benchmarks import get_model
from transition_tdvp.davidson import davidson_force, fit_witness, herm
from transition_tdvp.evolution import Settings, initial_pair, retracted
from transition_tdvp.method_a import preconditioned_force
from transition_tdvp.projected import projected_force, projected_witness
from transition_tdvp.rank_opening import confirm_opening, opening_probe, opening_step
from transition_tdvp.swssb_relaxation import UniformOddStart


@dataclass(frozen=True)
class Arm:
    force: str
    retract: str
    witness: str = "none"
    active: bool = False


ARMS = {
    "A0": Arm("pcg","polar"), "I": Arm("davidson","hermitian","legacy_I"),
    "II": Arm("lsmr","hermitian","legacy_II"), "E0": Arm("exact","hermitian"),
    "E1": Arm("exact","polar"), "Ep": Arm("exact","abs"), "EII": Arm("exact_projected","hermitian","legacy_II"),
    "A+": Arm("anchor","hermitian","hybrid",True), "Aw": Arm("pcg","polar","davidson",True),
    "Ew": Arm("exact","polar","davidson",True), "Aw-exactH": Arm("pcg","polar","exact",True),
    "Ew-exactH": Arm("exact","polar","exact",True), "I-active": Arm("davidson","hermitian","davidson",True),
    "II-active": Arm("lsmr","hermitian","projected",True), "I-off": Arm("davidson","hermitian"),
    "A0+target": Arm("pcg","polar","hybrid",True), "A+-predictor": Arm("anchor","hermitian"),
    "E0-passive": Arm("exact","hermitian","davidson"), "II-off": Arm("lsmr","hermitian"),
}


@dataclass(frozen=True)
class Case:
    model: str
    arm: str
    n: int
    chi: int
    steps: int
    stop: float
    start: float = 0.
    alpha: float = 0.
    rtol: float = 1e-7
    maxiter: int = 100
    bridge: bool = True
    constraint: str = "none"
    cutoff: float = 1e-12

    def key(self):
        return (f"{self.model}_n{self.n}_a{self.alpha:g}_{self.arm}_c{self.chi}_"
                f"s{self.steps}_t{self.start:g}-{self.stop:g}_i{self.maxiter}_r{self.rtol:g}"
                f"_{self.constraint}_{'bridge' if self.bridge else 'no_bridge'}_k{self.cutoff:g}")

    def grid(self):
        if self.model in ("s120","fermion") and self.start == .001 and self.stop == .5:
            return np.geomspace(self.start,self.stop,self.steps+1)
        return np.linspace(self.start,self.stop,self.steps+1)


def compact(info):
    """Drop inner iteration histories while retaining measured residuals, flags and budgets."""
    if isinstance(info,dict):
        return {k:compact(v) for k,v in info.items() if k not in ("history","residual_history")}
    if isinstance(info,(tuple,list)):
        return [compact(v) for v in info]
    return info


def state_audit(value, odd):
    z = herm(value)
    s = np.linalg.eigvalsh(z)
    size = float(np.linalg.norm(value))
    d = dict(norm=size, min_eigenvalue=float(s[0]), negative_norm=float(np.linalg.norm(np.minimum(s,0))),
             hermiticity=float(np.linalg.norm(value-z)))
    if odd is not None:
        outside = np.linalg.norm(value[~odd,:])
        d.update(even_weight=float((outside/size)**2) if size else 0.,
                 outside_odd_norm=float(np.linalg.norm(value - odd[:,None]*value*odd)),
                 offdiagonal_norm=float(np.linalg.norm(value-np.diag(np.diag(value)))))
    return d


def audit_retraction(raw, case, style, scorer, time, odd):
    """Replay polar substeps for observation and use the legacy routine for its output."""
    from .diagnostics import parity_retract, odd_operator_retract
    a = matrix(raw)
    source = herm(a)
    info = dict(raw=state_audit(a,odd))
    if style == "polar":
        compressed, first = tn.compress(raw, case.chi, normalize=True)
        b = matrix(compressed)
        u, s, _ = np.linalg.svd(b,full_matrices=False)
        positive = (u*s) @ u.conj().T
        info.update(prepolar=state_audit(b,odd), precut_norm=first["norm_before"],
                    branch=state_audit(positive,odd), branch_move=float(np.linalg.norm(b-positive)))
        pre, detail = _legacy_module().polar_retractor(case.n,case.chi)(raw)
        info["polar_discarded_bound"] = detail["discarded_bound"]
    elif style == "abs":
        values, vectors = np.linalg.eigh(source)
        positive = (vectors*abs(values)) @ vectors.conj().T
        info.update(branch=state_audit(positive,odd), branch_move=float(np.linalg.norm(positive-a)),
                    branch_density_move=float(np.linalg.norm(positive@positive-source@source)))
        pre = matrix_to_mpo(positive,case.n)
    else:
        pre = raw
    if case.constraint in ("odd", "odd_operator"):
        constrain = parity_retract if case.constraint == "odd" else odd_operator_retract
        out, detail = constrain(matrix(pre),case.chi)
        info["symmetry"] = detail
        unnormalized_norm = float(np.linalg.norm(matrix(constrain(matrix(pre),case.chi,normalize=False)[0])))
    else:
        if case.constraint == "diagonal":
            pre = matrix_to_mpo(np.diag(np.diag(matrix(pre))),case.n)
        unnormalized_norm = float(tn.norm(retracted(pre,case.chi,False)))
        out = retracted(pre,case.chi,True)
    stored = matrix(out)
    unnorm = stored * unnormalized_norm
    target = scorer.reference(time)[1]
    info.update(stored=state_audit(stored,odd), norm_before_normalization=unnormalized_norm,
                raw_cp_error=float(np.linalg.norm(a-target)), normalized_cp_error=float(np.linalg.norm(stored-target)),
                compressed_cp_error=float(np.linalg.norm(unnorm-target)),
                retraction_move=float(np.linalg.norm(stored-a)))
    if style in ("polar","abs"):
        info["branch_cp_error"] = float(np.linalg.norm(positive-target))
    return out,info


def _square_rhs(model,stage):
    square=mpo.multiply(stage,stage)
    square=tn.compress(square,square.bond_dimension())[0]
    rhs=model.mpo_rhs(square)
    return tn.compress(rhs,rhs.bond_dimension())[0]


def velocity(model, stage, case, arm, odd, anchor):
    from .solvers import exact_ambient_force, exact_projected_force
    a = matrix(stage)
    projected = arm.force in ("lsmr","exact_projected")
    opts = dict(rtol=case.rtol,maxiter=case.maxiter)
    if projected:
        rhs = _square_rhs(model,stage)
        if arm.force == "lsmr":
            f, evidence = projected_force(stage,rhs,**opts)
        else:
            v,evidence = exact_projected_force(stage,rhs,cutoff=case.cutoff)
            f = matrix_to_mpo(v,case.n)
            evidence["force_export_error"] = float(np.linalg.norm(matrix(f)-v))
        k = f
    else:
        b = model.rhs(a@a)
        if arm.force == "pcg":
            f,evidence = preconditioned_force(stage,b,**opts)
        else:
            if arm.force == "davidson":
                v,evidence = davidson_force(a,b,**opts)
            elif arm.force == "anchor":
                from .witness import hybrid_force
                v,evidence = hybrid_force(a,b,anchor)
            else:
                v,evidence = exact_ambient_force(a,b,cutoff=case.cutoff)
            f=matrix_to_mpo(v,case.n)
            evidence["force_export_error"] = float(np.linalg.norm(matrix(f)-v))
        k=tn.tangent_project_two(stage,f)
    audit=compact(evidence)
    audit.update(inversion=state_audit(matrix(f),odd), tangent=state_audit(matrix(k),odd))
    if not projected:
        radial=tn.overlap(stage,f).real
        k=tn.add(k,stage,beta=-radial)
        audit["radial_removed"]=float(radial)
    kd=matrix(k)
    physical=model.rhs(a@a)
    audit["used_force"]=state_audit(kd,odd)
    audit["used_ambient_residual_abs"]=float(np.linalg.norm(a@kd+kd@a-physical))
    return k,audit


def fit_candidate(case, arm, model, old_x, old_h, candidate, odd, rho_in, rho_end):
    if arm.witness=="none":return candidate,None,{}
    if arm.witness=="legacy_II":
        factor,info=projected_witness(candidate,old_h,case.chi,rtol=case.rtol,maxiter=case.maxiter,max_newton=3)
        return candidate,factor,compact(info)
    if arm.witness=="legacy_I":
        def retract_dense(a):
            return matrix(retracted(matrix_to_mpo(a,case.n),case.chi))
        hd,info=fit_witness(matrix(candidate),matrix(old_h),retract_dense,rtol=case.rtol,maxiter=case.maxiter,updates=3)
        return candidate,matrix_to_mpo(hd,case.n),compact(info)
    from .witness import hybrid_endpoint, witness_endpoint
    raw=matrix(candidate)
    if arm.witness=="hybrid":
        x,h,info=hybrid_endpoint(matrix(old_x),matrix(old_h),raw,rho_end,case.chi,anchor_density=rho_in)
    else:
        x,h,info=witness_endpoint(raw,matrix(old_h),case.chi,solver=arm.witness,active=arm.active,
                                  odd=odd,rtol=case.rtol,maxiter=case.maxiter,updates=3)
    # Preserve the candidate tensor gauge when a fit only monitors X.
    out=candidate if np.array_equal(x,raw) else matrix_to_mpo(x,case.n,case.chi)
    return out,matrix_to_mpo(h,case.n,case.chi),compact(info)


def trajectory(case):
    from .diagnostics import Scorer
    from .references import IndependentDensity
    arm=ARMS[case.arm]
    model=UniformOddStart(case.n,case.alpha) if case.model=="swssb" else get_model(
        "swssb" if case.model=="swssb_local" else case.model,case.n,case.alpha)
    scorer=Scorer(model,case.chi)
    hybrid_correction = arm.witness == "hybrid"
    targets=IndependentDensity(model) if hybrid_correction or arm.force == "anchor" else None
    odd=(np.array([bin(i).count("1")%2 for i in range(2**case.n)],dtype=bool)
         if case.model.startswith("swssb") else None)
    cfg=Settings("A" if arm.witness=="none" else "I",case.chi)
    x,h=initial_pair(model,cfg)
    def score(t,x,h):
        return scorer.score(t,matrix(x),None if h is None else matrix(h))
    grid=case.grid()
    clock=np.r_[0.,grid] if grid[0]>0 else grid
    yield dict(kind="initial",time=0.,metrics=score(0.,x,h),representation=scorer.representation(0.))
    for i,(start,end) in enumerate(zip(clock[:-1],clock[1:])):
        dt=end-start
        row=dict(kind="preparation" if grid[0]>0 and i==0 else "step", time=float(end),
                 start=float(start),stages=[],opening_checks=[])
        mid=x
        rho_in=targets.at(start) if targets is not None else None
        for j in range(2):
            t=start+j*dt/2
            stage=x if j==0 else mid
            if case.bridge:
                p=opening_probe(model,stage,dt=dt if j==0 else dt/2)
                if p["trigger"]:
                    confirm=confirm_opening(model,x,dt)
                    row["opening_checks"].append(dict(stage=j,probe=p,confirmation=confirm))
                    if confirm["confirmed"]:
                        x,h,event=opening_step(model,x,h,dt,case.chi,probe=p if j==0 else None)
                        row["opening"]=event
                        break
            k,force=velocity(model,stage,case,arm,odd,rho_in)
            midpoint=j==0
            evaluation_time=start+dt/2 if midpoint else end
            raw=tn.add(x,k,beta=dt/2 if midpoint else dt)
            candidate,ret=audit_retraction(raw,case,arm.retract,scorer,evaluation_time,odd)
            row["stages"].append(dict(time=float(t),metrics=score(t,stage,h),
                                      witness_time=float(start),force=force,retraction=ret))
            if midpoint:
                mid=candidate
            else:
                row["before_witness"]=score(end,candidate,h)
                x,h,fit=fit_candidate(case,arm,model,x,h,candidate,odd,rho_in,
                                      targets.at(end) if hybrid_correction else None)
                row["witness_fit"]=fit
        row["metrics"]=score(end,x,h)
        if hybrid_correction:
            from .witness import certificate
            checked=certificate(matrix(x),matrix(h),targets.at(end))
            checked["slack_vs_independent_score"]=checked["bound"]-row["metrics"]["cp_error"]
            checked["within_requested_bound"]=bool(checked["bound"]<=1e-5)
            row["certificate"]=checked
        row["representation"]=scorer.representation(end)
        yield row
