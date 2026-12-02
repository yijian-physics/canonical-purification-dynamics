import unittest
import numpy as np
from factor_tdvp.tangent_solver import tn,matrix,matrix_to_mpo
from ..coherent import make_fermion,make_s120
from .coherent_reference import gaussian_root_mpo,gaussian_root_error,gaussian_cmi,gaussian_spectra,spin_density_mpo
from ..evolution import psd_root
from .general import Case
from .stage import stage_provider
from ..adaptive_stabilized.controller import Structure


class ReferenceTests(unittest.TestCase):
    def test_gaussian_signed_complex_overlap(self):
        rng=np.random.default_rng(63)
        model=make_fermion(4)
        ref=model.reference_root(.25)
        probe=rng.normal(size=(16,16))+1j*rng.normal(size=(16,16))
        probe=probe+probe.conj().T
        for x in (ref,-ref,probe/np.linalg.norm(probe)):
            exact=np.linalg.norm(x-ref)
            for cap in (2,16):
                b=gaussian_root_error(matrix_to_mpo(x,4),4,.25,cap)
                self.assertLessEqual(b["lower"],exact+4e-13)
                self.assertGreaterEqual(b["upper"],exact-4e-13)
        np.testing.assert_allclose(matrix(gaussian_root_mpo(4,0.,1)[0]),model.initial_density,atol=2e-13)

    def test_entanglement_and_intervals(self):
        for n in (3,4,5):
            m=make_fermion(n)
            for t in (.001,.5):
                r=m.reference_root(t)
                p=tn.to_interleaved(r,n)
                for cut in gaussian_spectra(n,t,cap=3):
                    s=np.linalg.svd(p.reshape(4**cut["cut"],-1),compute_uv=False)
                    np.testing.assert_allclose(cut["top_schmidt"],s[:3],atol=6e-13)
                    self.assertAlmostEqual(cut["discarded_mass"],s[3:]@s[3:],12)
                ref=m.observables(m.reference(t))["cmi"]
                for b,v in gaussian_cmi(n,t).items():
                    self.assertAlmostEqual(v,ref.get(b,ref.get(str(b))),11)

    def test_spin_transfer_includes_end_channels(self):
        for n in (2,3,5):
            m=make_s120(n)
            for t in (0.,.003,2.):
                np.testing.assert_allclose(matrix(spin_density_mpo(n,t)),m.reference(t),atol=1e-13)

    def test_common_force_and_radial(self):
        for model in ("fermion","s120","swssb"):
            n=4
            spec=Case(model,n,16,"E-A")
            m=spec.model_instance()
            struct=Structure(n,spec.config().support)
            root=(m.reference_root(.25) if hasattr(m,"reference_root") else
                  psd_root(m.reference(.25)))
            x=struct.store(root,16,True)
            results=[]
            for arm in ("E-A","E-II","S-II-P"):
                cfg=Case(model,n,16,arm).config()
                k,info=stage_provider(arm)(m,x,.001,cfg,struct,1e-4)
                self.assertTrue(info["reliable"])
                self.assertLess(abs(np.vdot(matrix(x),k)),3e-12)
                results.append(k)
            np.testing.assert_allclose(results[0],results[1],atol=2e-9)
            np.testing.assert_allclose(results[1],results[2],atol=3e-7)


if __name__=="__main__":unittest.main()
