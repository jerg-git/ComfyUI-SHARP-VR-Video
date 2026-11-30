import sys,types,pathlib,unittest,time
import cv2,numpy as np,torch
pkg=types.ModuleType('gaussian_stereo');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1]/'gaussian_stereo')];sys.modules['gaussian_stereo']=pkg
from gaussian_stereo.ipd_redistribute import redistribute,RedistributionComparison
from gaussian_stereo.ipd_width_coherence import detect_lines,paired_edges,low_composed,width_constraints,stabilize_weights
from gaussian_stereo.ipd_stabilizer import DisparityStabilizer
from gaussian_stereo.ipd_parallel import ParallelCorrespondence
from concurrent.futures import ThreadPoolExecutor

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cv2.setNumThreads(2);torch.set_num_threads(2)
    def stripe(self):
        h,w=240,320;xx,yy=np.meshgrid(np.arange(w),np.arange(h));mid=100.+.09*yy
        mask=(np.abs(xx-mid)<4);g=np.full((h,w),35,np.uint8);g[mask]=185;g=cv2.GaussianBlur(g,(3,3),.5)
        depth=np.where(mask,20,50).astype(np.float32);dv=np.ones_like(mask)
        # One edge receives little correction and part of the rod is unknown.
        known=(~mask)|((yy<125)&(xx<mid+1));f=np.where(mask&known,2.,0.).astype(np.float32)
        lines=detect_lines(g)
        return g,mask,xx,yy,mid,depth,dv,known,f,lines
    def test_width_preservation(self):
        g,mask,xx,yy,mid,z,dv,known,f,lines=self.stripe()
        new,_=redistribute(f,known,g,z,dv,2.,2.,lines=lines)
        # Deliberately add unequal residual motion across the rod after the
        # longitudinal redistribution, to test final composed map constraint.
        r=np.zeros((*g.shape,2),np.float32);r[...,0]=np.where(mask & (xx<mid),.7,0.)
        total=low_composed(f,new,r,g.shape[1]*2,g.shape[0]*2)
        t,b,s=width_constraints(total,f,known,g,z,dv,lines,2.,2.)
        final=total+(t-total)*b[...,None];core=mask&(yy>30)&(yy<200)
        def side_gap(v):
            vals=[]
            for row in range(35,200):
                left=int(np.ceil(mid[row,0]-3));right=int(np.floor(mid[row,0]+3))
                vals.append(abs(v[row,left,0]-v[row,right,0]))
            return float(np.mean(vals))
        print('paired width',s,'cross-stripe discrepancy',side_gap(total),side_gap(final))
        self.assertGreater(s['pairs_accepted'],0);self.assertGreater(np.mean(b[core]),.8)
        self.assertLess(side_gap(final),side_gap(total)*.35)
        self.assertGreater(np.median(final[core,0]),1.5)
        self.assertEqual(float(np.max(b[:,160:])),0.)
        # Test the actual composed RGB warp, not only low-grid field.
        c=RedistributionComparison(640,480,(320,240),parallel=False)
        im=cv2.resize(np.repeat(g[...,None],3,2),(640,480),interpolation=cv2.INTER_LINEAR)
        original=c.compose(im,f,new,r);corrected=c.compose(im,f,new,r,(t,b))
        raw=cv2.resize(g,(640,480),interpolation=cv2.INTER_LINEAR)
        def widths(a):return np.sum(a[80:380,140:300]>100,axis=1)
        e0=float(np.mean(np.abs(widths(original[...,0])-widths(raw))));e1=float(np.mean(np.abs(widths(corrected[...,0])-widths(raw))))
        print('width pixel error',e0,e1);self.assertLessEqual(e1,e0)
        c.close()
    def test_no_support_and_conflict(self):
        g,mask,xx,yy,mid,z,dv,known,f,lines=self.stripe();total=np.stack((f,f*0),-1)
        _,b,s=width_constraints(total,f,np.zeros_like(known),g,z,dv,lines,2.,2.);self.assertFalse(b.any())
        f=np.where(mask,np.where(yy<120,2.,-2.),0.).astype(np.float32)
        _,b,s=width_constraints(total,f,np.ones_like(known),g,z,dv,lines,2.,2.);self.assertFalse(b.any())
    def test_temporal_weights(self):
        shape=(60,100);w=np.zeros(shape,np.float32);w[10:40,20:30]=.5;w[20:30,24:26]=1.
        target=np.zeros((*shape,2),np.float32);target[...,0]=2.
        prev=w.copy();prev[10:40,20:30]=.8;prev[45:,45:]=1.
        flow=np.zeros((*shape,2),np.float32);valid=np.ones(shape,bool);old=np.zeros(shape,np.float32)
        out=stabilize_weights(w,target,(prev,target),flow,valid,old,old,2.,2.)
        self.assertAlmostEqual(float(out[11,24]),.575,places=5);self.assertEqual(float(out[23,25]),1.)
        self.assertTrue(np.all(out[w==0]==0.))
        np.testing.assert_array_equal(stabilize_weights(w,target,(prev,-target),flow,valid,old,old,2.,2.),w)
        np.testing.assert_array_equal(stabilize_weights(w,target,(prev,target),flow,~valid,old,old,2.,2.),w)
    def test_parallel_parity(self):
        w,h=320,192;g=cv2.GaussianBlur(np.random.default_rng(11).integers(0,256,(h,w),dtype=np.uint8),(5,5),0)
        est=DisparityStabilizer(w,h,(w,h));ref=DisparityStabilizer(w,h,(w,h))
        with ThreadPoolExecutor(max_workers=1) as pool:
            c=ParallelCorrespondence(est,pool)
            for i in range(7):
                b=np.roll(g,i+1,axis=1);a=ref.correspondence(g,b,True);d=c(g,b,True)
                for x,y in zip(a,d):np.testing.assert_array_equal(x,y)
            print('parallel calibration',c.report());self.assertTrue(all(s['exact'] for s in c.samples))
if __name__=='__main__':unittest.main()
