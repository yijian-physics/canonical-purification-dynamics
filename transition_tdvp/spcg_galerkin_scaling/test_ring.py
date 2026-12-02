"""Numerical invariants of the explicit odd-diagonal validation tier."""
import unittest
from unittest.mock import patch
import numpy as np
from ..adaptive_stabilized.scan_tdvp import parity,parity_round,project_two
from .ring_force import OddFrame,forces
from .ring_reference import references
from .ring_runs import Case,generator,integrate,midpoint,scores


class OddDiagonalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n=8
        density=next(references(n,.44,"uniform",[2.]))
        cls.x,cls.cores,_=parity_round(np.sqrt(density),n,4)
        cls.f=OddFrame(cls.cores)
        cls.rhs=generator(n,.44)@(cls.x**2)

    def test_frame_and_radial(self):
        rng=np.random.default_rng(112)
        f=self.f
        a,b=rng.normal(size=(2,len(self.x)))
        p=f.project(a);self.assertLess(np.linalg.norm(f.project(p)-p),1e-12)
        self.assertAlmostEqual(float(b@p),float(a@f.project(b)),places=11)
        self.assertEqual(np.linalg.norm(p[~f.odd]),0.)
        joint=a*f.odd
        legacy=project_two(self.x,self.cores,joint)*f.odd
        np.testing.assert_allclose(p-self.x*(self.x@p),legacy,atol=1e-13)
        B,idem,adj=f.basis()
        np.testing.assert_allclose(B.T@B,np.eye(B.shape[1]),atol=1e-13)
        self.assertLess(max(idem,adj),1e-12)

    def test_force_optima_on_same_frozen_state(self):
        va,ma=forces(self.x,self.cores,self.rhs,"E-A",diagnostics=True)
        vg,mg=forces(self.x,self.cores,self.rhs,"E-G",diagnostics=True)
        self.assertGreater(mg["proj_relative"],.001)
        self.assertLess(mg["coupling_identity_residual"],1e-12)
        self.assertLessEqual(ma["A_unweighted"],mg["G_unweighted"]+1e-13)
        self.assertLessEqual(mg["G_weighted"],ma["A_weighted"]+1e-13)
        for m,expected in [("A-PCG",va),("G-P",vg),("G-P0",vg),("G-I",vg),("G-product",vg)]:
            ans,s=forces(self.x,self.cores,self.rhs,m,rtol=1e-9)
            self.assertTrue(s["converged"])
            self.assertLess(np.linalg.norm(ans-expected),s["forward_bound"]+1e-13)
            self.assertLess(abs(self.x@ans),1e-14)

    def test_signed_and_singular_guard(self):
        a=self.x.copy();a[np.flatnonzero(self.f.odd)[0]]*=-1
        with self.assertRaises(ArithmeticError):forces(a,self.cores,self.rhs,"G-P")

    def test_null_support_and_reference_noninterference(self):
        cases=[Case(6,.44,4,"A-PCG",stop=.2),Case(6,.44,4,"G-P",stop=.2)]
        p=next(references(6,.44,"uniform",[.2]))
        results=[]
        for c in cases:
            with patch(__package__+".ring_runs.references",side_effect=AssertionError("observer called in dynamics")):
                hist=list(integrate(c))
            self.assertTrue(hist[-1][0]["accepted"])
            x=hist[-1][1][0]
            self.assertEqual(np.linalg.norm(x[parity(6)==0]),0.)
            s=scores(x,p);self.assertLess(s["cp"],.01)
            self.assertLess(abs(s["sign_identity_residual"]),1e-14)
            results.append(x)
        np.testing.assert_allclose(*results,atol=2e-8)
        source=np.zeros(64);source[1]=1.
        initial=parity_round(source,6,8)[:2]
        opened,audit=midpoint(initial,.05,Case(6,.44,8,"G-P"),generator(6,.44))
        self.assertTrue(audit["opening"])
        self.assertGreater(np.count_nonzero(opened[0]),1)
        self.assertGreaterEqual(opened[0].min(),-1e-13)


if __name__=="__main__":unittest.main()
