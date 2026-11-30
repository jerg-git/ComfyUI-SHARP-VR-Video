"""Stateless per-frame stereo analysis. No temporal state, one DIS owner per
worker. Optional batched CUDA correspondence masks; exact CPU fallback.
"""
import cv2
import numpy as np
import torch
from .ipd_stabilizer import sample
from .ipd_accel import pixel_grid


def masks_cpu(center,eyes,flows):
    h,w=center.shape;y,x=np.mgrid[:h,:w].astype(np.float32);out=[]
    for eye,(f,r) in zip(eyes,flows):
        xx=x+f[...,0];yy=y+f[...,1];back=sample(r,xx,yy)
        photo=np.abs(center.astype(np.float32)-sample(eye,xx,yy).astype(np.float32))
        ok=(xx>=2)&(xx<w-2)&(yy>=2)&(yy<h-2)&(np.linalg.norm(f+back,axis=2)<1.)&(photo<25)&(np.abs(f[...,1])<1.)
        out.append(ok)
    return out


def masks_tensor(center,eyes,flows,device):
    # Match cv2's quantized bilinear samples, including round-half-up uint8.
    h,w=center.shape
    def ten(x):return torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.float32)
    f=ten(np.stack([q[0] for q in flows]));r=ten(np.stack([q[1] for q in flows]));e=ten(np.stack(eyes));c=ten(center)
    x,y=pixel_grid(h,w,device);xx=x+f[...,0];yy=y+f[...,1]
    qx=torch.round(xx*32)/32;qy=torch.round(yy*32)/32
    grid=torch.stack((2*qx/max(1,w-1)-1,2*qy/max(1,h-1)-1),-1)
    vals=torch.nn.functional.grid_sample(torch.cat((r.permute(0,3,1,2),e[:,None]),1),grid,align_corners=True,padding_mode='zeros')
    back=vals[:,:2].permute(0,2,3,1);photo=(c-vals[:,2].add(.5).floor().clamp(0,255)).abs()
    ok=(xx>=2)&(xx<w-2)&(yy>=2)&(yy<h-2)&((f+back).square().sum(-1)<1.)&(photo<25)&(f[...,1].abs()<1.)
    return list(ok.cpu().numpy())


class StereoPrecompute:
    def __init__(self,w,size,gpu=False):
        self.w=w;self.size=size;self.gpu=gpu and torch.cuda.is_available();self.errors=[]
        self.dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);self.dis.setUseSpatialPropagation(True)
    def gray(self,rgb):return cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),self.size,interpolation=cv2.INTER_AREA)
    def flow(self,a,b):return np.nan_to_num(self.dis.calc(a,b,None),nan=0.,posinf=0.,neginf=0.)
    def __call__(self,source,center,raw):
        src=self.gray(source);c=self.gray(center[:,:self.w]);eyes=[self.gray(raw[:,i*self.w:(i+1)*self.w]) for i in range(2)]
        flows=[(self.flow(c,e),self.flow(e,c)) for e in eyes]
        if self.gpu:
            try:valid=masks_tensor(c,eyes,flows,'cuda')
            except Exception as exc:
                self.errors.append(str(exc));self.gpu=False;valid=masks_cpu(c,eyes,flows)
        else:valid=masks_cpu(c,eyes,flows)
        return (src,c,eyes),[(*f,v) for f,v in zip(flows,valid)]
