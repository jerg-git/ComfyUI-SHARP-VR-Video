import pathlib,sys,types,unittest
import cv2,numpy as np,torch
pkg=types.ModuleType('gaussian_stereo');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1]/'gaussian_stereo')];sys.modules['gaussian_stereo']=pkg
from gaussian_stereo.ipd_tensor_proposals import redistribute_tensor,width_tensor,quantile
from gaussian_stereo.ipd_packed_proposals import redistribute_packed,width_constraints_packed
from gaussian_stereo.ipd_width_coherence import detect_lines
class Tests(unittest.TestCase):
    def test_proposals(self):
        cv2.setNumThreads(2);torch.set_num_threads(2)
        h,w=240,400;g=np.full((h,w),25,np.uint8);f=np.zeros((h,w),np.float32)
        for x in range(25,330,27):
            cv2.line(g,(x,15),(x+35,220),220,7);cv2.line(f,(x,15),(x+18,118),2,7)
        kn=f!=0;z=np.broadcast_to(np.linspace(8,12,h,dtype=np.float32)[:,None],f.shape).copy();dv=np.ones_like(kn);lines=detect_lines(g)
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            a,sa=redistribute_packed(f,kn,g,z,dv,2,2,lines=lines);b,sb=redistribute_tensor(f,kn,g,z,dv,2,2,lines=lines,device=device)
            print(device,sa['lines_accepted'],sb['lines_accepted'],np.max(np.abs(a-b)),np.mean(np.abs(a-b)));self.assertGreater(sa['lines_accepted'],0);self.assertEqual(sa['lines_accepted'],sb['lines_accepted']);np.testing.assert_allclose(a,b,atol=.001)
            total=np.stack([a,np.zeros_like(a)],-1);aa,aw,ast=width_constraints_packed(total,f,kn,g,z,dv,lines,2,2);bb,bw,bst=width_tensor(total,f,kn,g,z,dv,lines,2,2,device=device)
            print(device,ast['pairs_accepted'],bst['pairs_accepted'],np.max(np.abs(aw-bw)));self.assertGreater(ast['pairs_accepted'],0);self.assertEqual(ast['pairs_accepted'],bst['pairs_accepted']);np.testing.assert_allclose(aa,bb,atol=.001);np.testing.assert_allclose(aw,bw,atol=.001)
    def test_quantile(self):
        a=torch.tensor([[1.,4.,2.,3.],[4.,3.,2.,1.]]);m=torch.tensor([[True,True,True,True],[False,False,False,False]])
        np.testing.assert_allclose(quantile(a,m).numpy(),[2.5,0.])
if __name__=='__main__':unittest.main()
