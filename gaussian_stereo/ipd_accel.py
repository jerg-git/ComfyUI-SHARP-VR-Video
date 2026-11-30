"""Private optimization benchmark. No new runtime dependencies beyond Torch/OpenCV.
CUDA paths are optional and fail closed to the original CPU primitives. They
must be validated on real GPU hardware before promotion to production.
"""
import hashlib
import logging
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from .ipd_deformation_guard import limit_component as cpu_limit
from .ipd_surface import propagate as cpu_propagate

log=logging.getLogger(__name__)


def torch_limit(field, slope, sx=1., sy=1.):
    """Same separable signed Manhattan minorant as the original NumPy guard."""
    h,w=field.shape[-2:]; device=field.device
    x=torch.arange(w,device=device,dtype=field.dtype)*(slope*sx*.5)
    y=torch.arange(h,device=device,dtype=field.dtype)[:,None]*(slope*sy*.5)
    def envelope(a):
        a=torch.cummin(a-x,dim=-1).values+x
        a=torch.cummin((a+x).flip((-1,)),dim=-1).values.flip((-1,))-x
        # Contiguous scans: strided CUDA cummin can be particularly slow.
        a=a.transpose(-1,-2).contiguous(); z=y.transpose(0,1).contiguous().reshape(h)
        a=torch.cummin(a-z,dim=-1).values+z
        a=torch.cummin((a+z).flip((-1,)),dim=-1).values.flip((-1,))-z
        return a.transpose(-1,-2).clamp_min(0.)
    both=torch.stack((field.clamp_min(0),(-field).clamp_min(0)))
    p,n=envelope(both).unbind(0)
    return torch.where(field>=0,torch.minimum(p,field),-torch.minimum(n,-field))


def torch_propagate(field,seeds,domain,d,g,iterations=4):
    scalar=field.ndim==2; f=field[...,None] if scalar else field
    domain=domain.bool()&torch.isfinite(d); seeds=seeds.bool()&domain&torch.isfinite(f).all(-1)
    def weights(a,b):
        dd=(d[a]-d[b]).abs(); dg=(g[a]-g[b]).abs()
        ok=domain[a]&domain[b]&(dd<=2.5)&(dg<=55.)
        return torch.where(ok,torch.exp(-dd.clamp_max(50)/1.5-dg.clamp_max(255)/28),0.)
    wx=weights(np.s_[:,:-1],np.s_[:,1:]); wy=weights(np.s_[:-1,:],np.s_[1:,:])
    seed=seeds.float(); initial=torch.cat((torch.where(seeds[...,None],f,0.),seed[...,None]),dim=-1)
    degree=torch.ones_like(seed); degree[:,:-1]+=wx; degree[:,1:]+=wx; degree[:-1,:]+=wy; degree[1:,:]+=wy
    denom=(degree+2*seed)[...,None]; fixed=2*initial; v=initial.clone()
    for _ in range(iterations):
        a=v+fixed
        a[:,:-1]+=wx[...,None]*v[:,1:];a[:,1:]+=wx[...,None]*v[:,:-1]
        a[:-1,:]+=wy[...,None]*v[1:,:];a[1:,:]+=wy[...,None]*v[:-1,:]
        v=a/denom
    conf=v[...,-1]; out=v[...,:-1]/conf[...,None].clamp_min(1e-6)
    out=out*((conf-.08)/.32).clamp(0,1)[...,None]*domain[...,None]
    out=torch.where(torch.isfinite(out),out,0.)
    fractions=torch.stack((seed.mean(),((~seeds)&domain&(conf>.08)).float().mean(),(domain&(conf>.08)).float().mean()))
    return (out[...,0] if scalar else out),fractions


def pixel_grid(h,w,device):
    yy,xx=torch.meshgrid(torch.arange(h,device=device,dtype=torch.float32),torch.arange(w,device=device,dtype=torch.float32),indexing='ij')
    return xx,yy


def grid_warp(image,x,y,quantized=False):
    """Bilinear sampling in pixel coordinates. NCHW image, HxW maps."""
    h,w=image.shape[-2:]
    if quantized:
        # OpenCV INTER_LINEAR uses a 1/32-pixel interpolation table.
        x=torch.round(x*32)/32; y=torch.round(y*32)/32
    grid=torch.stack((2*x/max(1,w-1)-1,2*y/max(1,h-1)-1),dim=-1)[None]
    return F.grid_sample(image,grid,mode='bilinear',padding_mode='border',align_corners=True)


def refine_flow(a,b,initial,iterations=3):
    """GPU local LK refinement of a coarse CPU DIS seed, not a trained model.
    Regularized increments, bounded per iteration. Poor matches are rejected by
    the existing forward/backward and photometric tests, not forced into use.
    """
    h,w=a.shape[-2:]; x,y=pixel_grid(h,w,a.device)
    f=initial.clone(); base=initial
    # Scale to 0..1; central finite differences on the target.
    bpad=F.pad(b,(1,1,1,1),mode='replicate')
    gx=(bpad[:,:,1:-1,2:]-bpad[:,:,1:-1,:-2])*.5
    gy=(bpad[:,:,2:,1:-1]-bpad[:,:,:-2,1:-1])*.5
    stack=torch.cat((b,gx,gy),1)
    def avg(t):return F.avg_pool2d(t,7,1,3,count_include_pad=False)
    for _ in range(iterations):
        v=grid_warp(stack,x+f[0,0],y+f[0,1]); bw,ix,iy=v.split(1,1)
        e=a-bw; wt=(.06/e.abs().clamp_min(.06)).clamp_max(1.)
        A,B,C,U,V=avg(torch.cat((wt*ix*ix,wt*ix*iy,wt*iy*iy,wt*ix*e,wt*iy*e),1)).split(1,1)
        A=A+.00015; C=C+.00015; det=(A*C-B*B).clamp_min(1e-9)
        du=(C*U-B*V)/det; dv=(A*V-B*U)/det
        d=torch.cat((du,dv),1).clamp(-.75,.75)
        f=base+(f-base+d).clamp(-2.,2.)
    return f


class Acceleration:
    def __init__(self,requested='cpu',flow_mode='medium'):
        self.requested=requested;self.device='cpu';self.flow_mode=flow_mode
        self.errors=[];self.grid={};self.calls={};self.seconds={};self.cache_hits=0;self.saved_seconds=0.
        if requested=='cuda':
            try:
                if not torch.cuda.is_available():raise RuntimeError('Torch CUDA unavailable')
                # Fail at construction if the installed Torch wheel cannot run this GPU.
                a=torch.ones((8,8),device='cuda');torch_limit(a,.08).cpu()
                self.device='cuda'
            except Exception as e:self.errors.append(str(e))
        self.coarse=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.coarse.setUseSpatialPropagation(True)
    def tensor(self,v):
        a=np.ascontiguousarray(v)
        if not a.flags.writeable:a=a.copy()
        return torch.as_tensor(a,device=self.device,dtype=torch.float32)
    def failed(self,exc):
        self.errors.append(str(exc));log.warning('[SHARP IPD] CUDA acceleration disabled for branch: %s',exc)
        self.device='cpu';self.grid.clear()
    def timed(self,key,fn):
        t=time.perf_counter()
        try:return fn()
        finally:
            self.calls[key]=self.calls.get(key,0)+1;self.seconds[key]=self.seconds.get(key,0.)+time.perf_counter()-t
    def limit(self,f,slope,sx=1.,sy=1.):
        def run():
            if self.device=='cuda':
                try:return torch_limit(self.tensor(f),slope,sx,sy).cpu().numpy()
                except Exception as e:self.failed(e)
            return cpu_limit(f,slope,sx,sy)
        return self.timed('guard_analysis',run)
    def propagate(self,f,seeds,domain,d,g):
        def run():
            if self.device=='cuda' and not getattr(self,'surface_cpu',False):
                t=time.perf_counter()
                try:
                    out,stats=torch_propagate(self.tensor(f),self.tensor(seeds).bool(),self.tensor(domain).bool(),self.tensor(d),self.tensor(g))
                    v=out.cpu().numpy();s=stats.cpu().tolist()
                    return v,dict(seconds=time.perf_counter()-t,seed_fraction=s[0],propagated_fraction=s[1],supported_fraction=s[2])
                except Exception as e:self.failed(e)
            if getattr(self,"surface_planar",False):
                from .ipd_surface import propagate_scalar_planar
                return propagate_scalar_planar(f,seeds,domain,d,g)
            return cpu_propagate(f,seeds,domain,d,g)
        return self.timed('surface',run)
    def warp(self,image,dx,dy,slope,full_x,full_y):
        """One transfer of the proposed fields, guard and resample on GPU, then
        download output plus applied fields needed by causal history/diagnostics."""
        def run():
            if not np.any(dx) and (dy is None or not np.any(dy)):return image,dx,dy
            if self.device=='cuda':
                try:
                    h,w=dx.shape;key=(h,w)
                    if key not in self.grid:self.grid[key]=pixel_grid(h,w,self.device)
                    x,y=self.grid[key]
                    fields=self.tensor(dx)[None] if dy is None else self.tensor(np.stack((dx,dy)))
                    guarded=torch_limit(fields,slope)
                    qx=x-guarded[0];qy=y if dy is None else y-guarded[1]
                    src=self.tensor(image).permute(2,0,1)[None]
                    out=grid_warp(src,qx,qy,quantized=True)[0].permute(1,2,0).add(.5).floor().clamp(0,255).to(torch.uint8).cpu().numpy()
                    g=guarded.cpu().numpy()
                    return out,g[0],None if dy is None else g[1]
                except Exception as e:self.failed(e)
            a=cpu_limit(dx,slope); b=None if dy is None else cpu_limit(dy,slope)
            out=cv2.remap(image,full_x-a,full_y if b is None else full_y-b,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) if np.any(a) or (b is not None and np.any(b)) else image
            return out,a,b
        return self.timed('guard_and_warp',run)
    def warp_low(self,image,field,slope,full_x,full_y,fade_px,horizontal=False):
        """Guard the analysis-grid field in physical pixel units, then bilinearly
        upsample. Linear interpolation preserves the per-axis Lipschitz bound.
        Avoid full-resolution guard scans and field downloads. Keep low-grid
        history; measure the actual full-grid slope on device for this audit.
        """
        h,w=image.shape[:2]; ah,aw=field.shape[:2]; sx=w/aw; sy=h/ah
        scalar=field.ndim==2; f=field[...,None] if scalar else field
        # Fade before the final guard, at the sample locations. Force edge
        # samples to zero so the interpolation never exposes an unfilled strip.
        xx=np.minimum(np.arange(aw),np.arange(aw)[::-1])*sx
        fade=np.clip(xx/fade_px,0,1)[None,:]
        if not horizontal:
            yy=np.minimum(np.arange(ah),np.arange(ah)[::-1])*sy
            fade=np.minimum(fade,np.clip(yy/fade_px,0,1)[:,None])
        f=np.ascontiguousarray(f*fade[...,None],dtype=np.float32)
        def run():
            if not np.any(f):
                return image, (f[...,0] if scalar else f),dict(max_component_neighbor_delta_px=0.,applied_fraction=0.)
            if self.device=='cuda':
                try:
                    a=self.tensor(f).permute(2,0,1).contiguous()
                    g=torch_limit(a,slope,sx,sy)
                    full=F.interpolate(g[None],size=(h,w),mode='bilinear',align_corners=False)[0]
                    key=(h,w)
                    if key not in self.grid:self.grid[key]=pixel_grid(h,w,self.device)
                    x,y=self.grid[key]
                    src=torch.as_tensor(np.ascontiguousarray(image).copy() if not image.flags.writeable else np.ascontiguousarray(image),device=self.device).permute(2,0,1)[None].float()
                    out=grid_warp(src,x-full[0],y if scalar else y-full[1],quantized=True)[0].permute(1,2,0).add(.5).floor().clamp(0,255).to(torch.uint8)
                    # Audit full-grid bound (scalar download only).
                    peak=torch.maximum((full[:,:,1:]-full[:,:,:-1]).abs().amax(),(full[:,1:,:]-full[:,:-1,:]).abs().amax())
                    coverage=(torch.linalg.vector_norm(g,dim=0)>.05).float().mean()
                    info=torch.stack((peak,coverage)).cpu().tolist()
                    low=g.permute(1,2,0).cpu().numpy()
                    return out.contiguous().cpu().numpy(),low[...,0] if scalar else low,dict(max_component_neighbor_delta_px=info[0],applied_fraction=info[1])
                except Exception as e:self.failed(e)
            low=np.stack([cpu_limit(f[...,k],slope,sx,sy) for k in range(f.shape[-1])],axis=-1)
            full=cv2.resize(low,(w,h),interpolation=cv2.INTER_LINEAR)
            if scalar:full=full[...,None]
            out=cv2.remap(image,full_x-full[...,0],full_y if scalar else full_y-full[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            peak=max(float(np.max(np.abs(np.diff(full,axis=k)))) for k in (0,1))
            return out,low[...,0] if scalar else low,dict(max_component_neighbor_delta_px=peak,applied_fraction=float((np.linalg.norm(low,axis=-1)>.05).mean()))
        return self.timed('low_grid_guard_and_warp',run)
    def flow(self,dis,a,b,cache=None):
        mode=self.flow_mode if self.device=='cuda' else ('medium' if self.flow_mode=='gpu_refine' else self.flow_mode)
        key=None
        if cache is not None:
            def digest(x):return hashlib.blake2b(memoryview(np.ascontiguousarray(x)),digest_size=12).digest()
            key=(a.shape,mode,digest(a),digest(b))
            if key in cache:
                f,seconds=cache[key];self.cache_hits+=1;self.saved_seconds+=seconds;return f
        t=time.perf_counter()
        if mode=='gpu_refine':
            try:
                h,w=a.shape;size=(max(32,w//2),max(32,h//2))
                low=self.coarse.calc(cv2.resize(a,size,interpolation=cv2.INTER_AREA),cv2.resize(b,size,interpolation=cv2.INTER_AREA),None)
                init=cv2.resize(low,(w,h))*np.array([w/size[0],h/size[1]],np.float32)
                f=refine_flow(self.tensor(a)[None,None]/255.,self.tensor(b)[None,None]/255.,self.tensor(init).permute(2,0,1)[None])[0].permute(1,2,0).cpu().numpy()
            except Exception as e:
                self.failed(e);mode='medium';key=None;f=dis.calc(a,b,None)
        else:f=dis.calc(a,b,None)
        f=np.nan_to_num(f,nan=0.,posinf=0.,neginf=0.)
        elapsed=time.perf_counter()-t;self.calls['flow']=self.calls.get('flow',0)+1;self.seconds['flow']=self.seconds.get('flow',0.)+elapsed
        if key is not None:cache[key]=(f,elapsed)
        return f
    def report(self):
        return dict(requested=self.requested,actual_device=self.device,flow_mode=self.flow_mode if self.device=='cuda' or self.flow_mode!='gpu_refine' else 'medium_cpu_fallback',errors=self.errors.copy(),calls=self.calls.copy(),seconds=self.seconds.copy(),shared_flow_hits=self.cache_hits,shared_flow_seconds_saved=self.saved_seconds)

    def guard_low(self,field,slope,w,h,fade_px,horizontal=False):
        """Return guarded physical-pixel displacement; defer full-resolution sampling.
        The measured grid slopes divided by sample spacing bound the bilinear
        interpolant (including clamped image edges). No full-resolution scan.
        """
        ah,aw=field.shape[:2];sx=w/aw;sy=h/ah
        scalar=field.ndim==2;f=field[...,None] if scalar else field
        fade=np.clip(np.minimum(np.arange(aw),np.arange(aw)[::-1])*sx/fade_px,0,1)[None,:]
        if not horizontal:
            fade=np.minimum(fade,np.clip(np.minimum(np.arange(ah),np.arange(ah)[::-1])*sy/fade_px,0,1)[:,None])
        f=np.ascontiguousarray(f*fade[...,None],dtype=np.float32)
        def run():
            if not np.any(f):g=f
            elif self.device=='cuda':
                try:g=torch_limit(self.tensor(f).permute(2,0,1).contiguous(),slope,sx,sy).permute(1,2,0).cpu().numpy()
                except Exception as e:
                    self.failed(e);g=np.stack([cpu_limit(f[...,k],slope,sx,sy) for k in range(f.shape[-1])],axis=-1)
            else:g=np.stack([cpu_limit(f[...,k],slope,sx,sy) for k in range(f.shape[-1])],axis=-1)
            peak=max(float(np.abs(np.diff(g,axis=1)).max()/sx),float(np.abs(np.diff(g,axis=0)).max()/sy))
            return g[...,0] if scalar else g,dict(max_component_neighbor_delta_px=peak,applied_fraction=float((np.linalg.norm(g,axis=-1)>.05).mean()),bound_method='analysis_grid_bilinear')
        return self.timed('deferred_guard',run)

    def compose_low(self,image,d,r,shift,full_x,full_y):
        """Compose inverse maps in reverse order: residual, disparity, global.
        Preserve replicate-border behavior at each stage; one RGB resampling.
        Fields use output pixel units and align_corners=False upsampling.
        """
        h,w=image.shape[:2]
        def run():
            if not np.any(d) and not np.any(r):
                if abs(shift)<1e-6:return image
                return cv2.warpAffine(image,np.float32([[1,0,shift],[0,1,0]]),(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            if self.device=='cuda':
                try:
                    key=(h,w)
                    if key not in self.grid:self.grid[key]=pixel_grid(h,w,self.device)
                    x,y=self.grid[key]
                    low=self.tensor(np.concatenate((d[...,None],r),axis=-1)).permute(2,0,1)[None]
                    fields=F.interpolate(low,size=(h,w),mode='bilinear',align_corners=False)
                    rx=(x-fields[0,1]).clamp(0,w-1);ry=(y-fields[0,2]).clamp(0,h-1)
                    dd=grid_warp(fields[:,:1],rx,ry)[0,0]
                    qx=((rx-dd).clamp(0,w-1)-shift).clamp(0,w-1)
                    src=self.tensor(image).permute(2,0,1)[None]
                    return grid_warp(src,qx,ry,quantized=True)[0].permute(1,2,0).add(.5).floor().clamp(0,255).to(torch.uint8).contiguous().cpu().numpy()
                except Exception as e:self.failed(e)
            fields=cv2.resize(np.concatenate((d[...,None],r),axis=-1),(w,h),interpolation=cv2.INTER_LINEAR)
            rx=np.clip(full_x-fields[...,1],0,w-1);ry=np.clip(full_y-fields[...,2],0,h-1)
            dd=cv2.remap(fields[...,0],rx,ry,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            qx=np.clip(np.clip(rx-dd,0,w-1)-shift,0,w-1)
            return cv2.remap(image,qx,ry,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        return self.timed('composed_warp',run)
