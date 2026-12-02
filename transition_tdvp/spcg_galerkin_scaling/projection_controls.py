"""Five-site odd-sector controls with and without Sylvester coupling to the tangent complement."""
import json
import numpy as np

from factor_tdvp.tangent_solver import matrix_to_mpo
from .frozen_comparison import OUT,summarize_system


def tensor(sites):
    out=np.ones((1,1))
    for site in sites:out=np.kron(out,site)
    return out


def main():
    n=5
    odd=np.array([bin(i).count("1")%2 for i in range(2**n)])
    X=np.array([[0,1],[1,0]])
    Y=np.array([[0,-1j],[1j,0]])
    Z=np.diag([1,-1])
    I=np.eye(2)
    x=tensor([I+.25*X+.37*Z+.08*Y]*n)*odd[:,None]*odd
    x/=np.linalg.norm(x)
    jump=tensor([X,I,Y,I,I])+.4*tensor([I,Y,I,X,I])
    rho=x@x
    rhs=jump@rho@jump-(jump@jump@rho+rho@jump@jump)/2
    cases=(("coherent_odd",x),("scalar_odd_same_source",np.diag(odd)/np.linalg.norm(odd)))
    with (OUT/"projection_controls.jsonl").open("w") as f:
        for name,root in cases:
            r=summarize_system(matrix_to_mpo(root,n,4),rhs,"odd",compare_legacy=True)
            r.update(case=name,source="Hermitian pair-jump dissipator on coherent odd input, held fixed")
            f.write(json.dumps(r,allow_nan=False)+"\n")


if __name__=="__main__":main()
