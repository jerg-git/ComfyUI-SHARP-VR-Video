"""Specialization of RedistributionComparison.compose for exactly zero residual.
Keep the original identity displacement sampling on CUDA (roundoff matters).
No change to disparity, fade, paired-edge blending or RGB interpolation.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from .ipd_accel import pixel_grid,grid_warp


def compose_zero(engine,eye,new_field,pair):
    a=engine.accel;h,w=engine.h,engine.w
    if a.device=='cuda':
        try:
            key=(h,w)
            if key not in a.grid:a.grid[key]=pixel_grid(h,w,a.device)
            x,y=a.grid[key]
            # Same identity resampling as reference, but no old displacement,
            # zero residual upsampling, local fade or residual grid_sample.
            dx=F.interpolate(a.tensor(new_field)[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0]
            dx=dx*(torch.minimum(x,w-1-x)/10.).clamp(0,1)
            qx=(x-grid_warp(dx[None,None],x,y)[0,0]).clamp(0,w-1);qy=y
            if pair is not None:
                target,weight=pair
                t=F.interpolate(a.tensor(target).permute(2,0,1)[None],size=(h,w),mode='bilinear',align_corners=False)[0]
                fade=(torch.minimum(torch.minimum(x,w-1-x),torch.minimum(y,h-1-y))/8.).clamp(0,1)
                b=F.interpolate(a.tensor(weight)[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0]*fade
                qx=(qx*(1-b)+(x-t[0])*b).clamp(0,w-1)
                qy=(qy*(1-b)+(y-t[1])*b).clamp(0,h-1)
            return grid_warp(a.tensor(eye).permute(2,0,1)[None],qx,qy,quantized=True)[0].permute(1,2,0).add(.5).floor().clamp(0,255).to(torch.uint8).contiguous().cpu().numpy()
        except Exception as exc:a.failed(exc)
    x,y=engine.disp.full_x,engine.disp.full_y
    dx=cv2.resize(new_field,(w,h))*engine.disp.edge_fade
    qx=np.clip(x-dx,0,w-1);qy=y
    if pair is not None:
        target,weight=pair
        t=cv2.resize(target,(w,h));b=cv2.resize(weight,(w,h))*engine.local.local_fade
        qx=np.clip(qx*(1-b)+(x-t[...,0])*b,0,w-1)
        qy=np.clip(qy*(1-b)+(y-t[...,1])*b,0,h-1)
    return cv2.remap(eye,qx,qy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
