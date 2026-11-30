import sys, types, pathlib, unittest
import numpy as np
pkg=types.ModuleType('gaussian_stereo');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1]/'gaussian_stereo')];sys.modules['gaussian_stereo']=pkg
from gaussian_stereo.ipd_surface import propagate
from gaussian_stereo.ipd_deformation_guard import limit_component,DISPARITY_SLOPE

class TestSurface(unittest.TestCase):
    def test_fill_holes_without_crossing_depth(self):
        h,w=64,96
        d=np.zeros((h,w),np.float32);d[:,48:]=10
        gray=np.full((h,w),120,np.uint8);domain=np.ones((h,w),bool)
        seed=np.zeros((h,w),bool);seed[:,:48]=True;seed[10:54,22:24]=False
        f=np.where(seed,2.,0.).astype(np.float32)
        p,diag=propagate(f,seed,domain,d,gray)
        self.assertGreater(float(p[32,22:24].min()),1.8)
        self.assertTrue(np.all(p[:,48:]==0))
        self.assertTrue(np.all(p<=2.00001))
        self.assertGreater(diag['propagated_fraction'],0.)
        a=limit_component(f,DISPARITY_SLOPE);b=limit_component(p,DISPARITY_SLOPE)
        self.assertGreater(b[32,22],a[32,22]+.1)
        for axis in (0,1):self.assertLessEqual(float(np.abs(np.diff(b,axis=axis)).max()),DISPARITY_SLOPE+1e-4)
    def test_invalid_domain_vector_and_opposed_surfaces(self):
        h,w=32,64;d=np.zeros((h,w),np.float32);d[:,32:]=15
        g=np.zeros((h,w),np.uint8);domain=np.ones((h,w),bool);domain[:,30:32]=False
        seed=domain.copy();seed[5:10,9:11]=False
        field=np.zeros((h,w,2),np.float32);field[:,:32]=[2,.5];field[:,32:]=[-2,-.5]
        out,_=propagate(field,seed,domain,d,g)
        self.assertTrue(np.all(out[:,30:32]==0))
        self.assertTrue(np.all(out[:,:30,0]>=0))
        self.assertTrue(np.all(out[:,32:,0]<=0))
        self.assertLessEqual(float(np.abs(out[...,0]).max()),2.00001)
        self.assertLessEqual(float(np.abs(out[...,1]).max()),.50001)
        out,_=propagate(field,np.zeros_like(seed),domain,d,g)
        self.assertFalse(out.any())
if __name__=='__main__':unittest.main()
