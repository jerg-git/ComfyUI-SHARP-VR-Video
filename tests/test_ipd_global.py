import pathlib,sys,types,unittest
import numpy as np
pkg=types.ModuleType('gaussian_stereo');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1]/'gaussian_stereo')];sys.modules['gaussian_stereo']=pkg
from gaussian_stereo.ipd_global import fit_shot,shift_eyes

class TestGlobal(unittest.TestCase):
    def scene(self,anchor):
        rng=np.random.default_rng(14);t=np.arange(60);base=rng.uniform(-5,70,180)
        s=1+.06*(-1.)**t+(.09*np.sin(t/8) if anchor else 0)
        offset=2*(-1.)**t+(12*np.sin(t/14) if anchor else .3*t)
        d=s[:,None]*base+offset[:,None]+rng.normal(0,.1,(60,len(base)))
        d[rng.random(d.shape)<.2]=np.nan
        rows,diag=fit_shot(d[:,:100],24,anchor)
        shift=np.array([r['shift_px'] for r in rows]);k=np.array([r['scale_factor'] for r in rows]);c=np.array([r['combined_shift_px'] for r in rows]);corrected=k[:,None]*d[:,100:]+c[:,None]
        def rms(a):return np.sqrt(np.nanmean(np.diff(a,n=2,axis=0)**2))
        print('stationary',anchor,'raw RMS',rms(d[:,100:]),'combined',rms(corrected),'baseline ratio',k.mean(),diag)
        self.assertLess(rms(corrected),rms(d[:,100:])*.35)
        self.assertTrue(np.all((k>=.8)&(k<=1.2)))
        self.assertAlmostEqual(k.mean(),1.,places=2)
        if anchor:
            self.assertLess(np.nanstd(np.nanmedian(corrected,axis=1)),np.nanstd(np.nanmedian(d[:,100:],axis=1))*.5)
        else:
            v=np.nanmedian(corrected[-5:],axis=0)-np.nanmedian(corrected[:5],axis=0)
            self.assertGreater(np.nanmedian(v),12.)
    def test_stationary(self):self.scene(True)
    def test_moving(self):self.scene(False)
    def test_no_support(self):
        rows,diag=fit_shot(np.full((20,30),np.nan),24,True)
        self.assertEqual(diag['shift_supported_frames'],0)
        self.assertTrue(all(r['shift_px']==0 and r['scale_factor']==1 and r['combined_shift_px']==0 for r in rows))
    def test_rigid(self):
        a=np.random.default_rng(0).integers(0,255,(24,80,3),dtype=np.uint8)
        b=shift_eyes(a,40,3)
        np.testing.assert_array_equal(b[:,3:40],a[:,:37]);np.testing.assert_array_equal(b[:,40:77],a[:,43:80])
        self.assertIs(shift_eyes(a,40,0),a)
if __name__=='__main__':unittest.main()
