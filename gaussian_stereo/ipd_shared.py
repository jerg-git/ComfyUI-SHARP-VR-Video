"""v0.3.20 shared-grid motion and deferred resampling experiment."""
import cv2
import numpy as np
from .ipd_stabilizer import sample


def prepare(stage,source,center,raw,shift):
    src=stage.gray(source);c=stage.gray(center[:,:stage.w]);eyes=[]
    for i,sign in enumerate((1,-1)):
        g=stage.gray(raw[:,i*stage.w:(i+1)*stage.w])
        if abs(shift)>1e-6:g=cv2.warpAffine(g,np.float32([[1,0,sign*shift/stage.scale],[0,1,0]]),(stage.aw,stage.ah),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        eyes.append(g)
    return src,c,eyes


def transport(stage,center,eyes,fields,matches,fade=False):
    """Reuse eye-to-center inverse flow on the disparity-corrected proxy grid.
    Recheck inverse/forward consistency and photometry at the transported point;
    no new correspondence is invented at invalid/occluded locations.
    """
    proxies=[]; pairs=[]
    for eye,d,(forward,inverse) in zip(eyes,fields,matches):
        if fade:
            xx=(stage.x+.5)*stage.scale-.5
            d=d*np.clip(np.minimum(xx,stage.w-1-xx)/10.,0,1)
        x=stage.x-d/stage.scale;y=stage.y
        proxy=cv2.remap(eye,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        back=sample(inverse,x,y);cx=x+back[...,0];cy=y+back[...,1]
        f=sample(forward,cx,cy)
        photo=np.abs(proxy.astype(np.float32)-sample(center,cx,cy).astype(np.float32))
        ok=stage.inside(x,y)&stage.inside(cx,cy)&(np.hypot(f[...,0]+back[...,0],f[...,1]+back[...,1])<1.)&(photo<25)&(np.abs(back[...,1])<1.)
        flow=np.stack((cx-stage.x,cy-stage.y),axis=-1).astype(np.float32)
        proxies.append(proxy);pairs.append((flow,ok))
    return proxies,pairs
