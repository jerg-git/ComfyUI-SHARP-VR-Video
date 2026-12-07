"""Video-only factor SVD: never square the condition number before solving.
No new dependency. Optional CuPy is not required. Legacy control remains intact.
"""
import logging
import os
import time
from pathlib import Path
import torch

LOG = logging.getLogger(__name__)
_DECISIONS = {}
CHUNK = 131072

# Tests also load this module directly, outside the package.
try:
    from ..essentials_report import solver_frame
except ImportError:
    def solver_frame(*args): pass


def reference(m):
    u, s, _ = torch.linalg.svd(m, full_matrices=False)
    return u, s


def jacobi_block(m, sweeps=5):
    # Normalize before products; rotate columns, not the Gram matrix. The
    # small column is retained rather than recovered by subtracting eigenvalues.
    scale = m.abs().amax(dim=(-2, -1), keepdim=True)
    x = m / scale.clamp_min(torch.finfo(m.dtype).tiny)
    cols = list(x.unbind(-1))
    for _ in range(sweeps):
        for i, j in ((0, 1), (0, 2), (1, 2)):
            a, b = cols[i], cols[j]
            aa, bb, ab = (a*a).sum(-1), (b*b).sum(-1), (a*b).sum(-1)
            delta = bb-aa
            # Stable small root, including equal column norms.
            den = delta.abs() + torch.hypot(delta, 2*ab)
            t = torch.where(den > 0, 2*ab / den.clamp_min(torch.finfo(m.dtype).tiny), 0.)
            t = torch.where(delta < 0, -t, t)
            c = torch.rsqrt(1+t*t); sn = t*c
            cols[i] = c[:, None]*a-sn[:, None]*b
            cols[j] = sn[:, None]*a+c[:, None]*b
    b = torch.stack(cols, -1)
    norms = torch.linalg.vector_norm(b, dim=-2)
    s, order = norms.sort(dim=-1, descending=True)
    u = b.gather(-1, order[:, None, :].expand(-1,3,-1)) / s[:,None,:].clamp_min(torch.finfo(m.dtype).tiny)
    # Reject unresolved/degenerate columns. No aspect-ratio cutoff.
    a, b, c = u.unbind(-1)
    orth = torch.stack(((a*b).sum(-1), (a*c).sum(-1), (b*c).sum(-1)), -1).abs().amax(-1)
    bad = (orth > 2e-5) | (s[:, -1] <= torch.finfo(m.dtype).tiny) | (~torch.isfinite(u).all(dim=(-2,-1)))
    s = s * scale.reshape(-1,1)
    bad |= ~torch.isfinite(s).all(-1)
    return u, s, bad


def torch_candidate(m):
    flat = m.reshape(-1,3,3)
    u = torch.empty_like(flat); s = flat.new_empty((len(flat),3)); rejected = 0
    for i in range(0,len(flat),CHUNK):
        block = flat[i:i+CHUNK]
        a,b,bad = jacobi_block(block)
        ids = bad.nonzero().flatten(); rejected += ids.numel()
        if ids.numel():
            ru,rs = reference(block.index_select(0,ids))
            a.index_copy_(0,ids,ru); b.index_copy_(0,ids,rs)
        u[i:i+len(block)] = a; s[i:i+len(block)] = b
    return u.reshape(m.shape), s.reshape(m.shape[:-1]), rejected


_KERNEL=None
_NATIVE_UNAVAILABLE=set()

def native_candidate(m):
    global _KERNEL
    import cupy as cp
    import numpy as np
    flat=m.contiguous().reshape(-1,3,3); n=len(flat)
    u=torch.empty_like(flat); s=flat.new_empty((n,3)); bad=torch.empty(n,device=m.device,dtype=torch.uint8)
    with cp.cuda.Device(m.device.index), cp.cuda.ExternalStream(torch.cuda.current_stream(m.device).cuda_stream,device_id=m.device.index):
        if _KERNEL is None:
            _KERNEL=cp.RawKernel(Path(__file__).with_name('factor_jacobi.cu').read_text(), 'factor_jacobi', options=('--std=c++11','--fmad=false'))
        _KERNEL(((n+127)//128,),(128,),(*[cp.from_dlpack(x) for x in (flat,u,s,bad)],np.int32(n)))
    ids=bad.nonzero().flatten()
    if ids.numel():
        ru,rs=reference(flat.index_select(0,ids));u.index_copy_(0,ids,ru);s.index_copy_(0,ids,rs)
    return u.reshape(m.shape),s.reshape(m.shape[:-1]),ids.numel()


def candidate(m):
    if m.is_cuda and os.getenv('SHARP_VR_FACTOR_NATIVE','1')!='0' and str(m.device) not in _NATIVE_UNAVAILABLE:
        try: return native_candidate(m)
        except Exception as exc:
            _NATIVE_UNAVAILABLE.add(str(m.device))
            LOG.warning('[SHARP VR Video] Native factor solver unavailable; Torch Jacobi candidate: %s',exc)
    return torch_candidate(m)


def accuracy(m,u,s):
    # Independent FP64 SVD of the actual FP32 factor, not of its covariance.
    m,u,s = m.double(),u.double(),s.double()
    ref = torch.linalg.svdvals(m)
    mag = ref[..., :1].clamp_min(1e-100)
    x = m/mag[...,None]; y = u*(s/mag)[...,None,:]
    err = ((x@x.transpose(-1,-2))-(y@y.transpose(-1,-2))).abs().amax().item()
    # Use a relative error floor for effectively zero axes; gate covariance too.
    scale = ((s-ref).abs()/torch.maximum(ref,mag*1e-7)).amax().item()
    orth = (u.transpose(-1,-2)@u-torch.eye(3,device=u.device,dtype=u.dtype)).abs().amax().item()
    return err,scale,orth


def timed(fn,m):
    if m.is_cuda: torch.cuda.synchronize(m.device)
    t=time.perf_counter(); result=fn(m)
    if m.is_cuda: torch.cuda.synchronize(m.device)
    return result,time.perf_counter()-t


def solve(m):
    mode=os.getenv('SHARP_VR_FACTOR_SOLVER','auto')
    if mode=='reference' or not m.is_cuda:
        solver_frame('reference',0,m.numel()//9); return reference(m)
    if mode=='torch':
        u,s,n=torch_candidate(m); solver_frame('torch',n,m.numel()//9); return u,s
    key=(str(m.device),m.dtype,tuple(m.shape),torch.__version__,os.getenv('SHARP_VR_FACTOR_NATIVE','1'))
    if mode=='jacobi':
        u,s,n=candidate(m); solver_frame('jacobi_auto',n,m.numel()//9); return u,s
    choices={'torch':torch_candidate,'native':native_candidate}
    if key not in _DECISIONS:
        flat=m.reshape(-1,3,3)
        stride=max(1,len(flat)//8192); sample=flat[::stride][:8192].contiguous()
        reference(sample)
        (best_u,best_s),best_time=timed(reference,m)
        ref_time=best_time; best='reference'; best_rejected=0
        for name in ('native','torch'):
            if name=='native' and (os.getenv('SHARP_VR_FACTOR_NATIVE','1')=='0' or str(m.device) in _NATIVE_UNAVAILABLE):
                continue
            fn=choices[name]
            try:
                fn(sample)
                (u,s,_),_=timed(fn,sample)
                ec,es,eo=accuracy(sample,u,s)
                if not (ec<=2e-5 and es<=5e-3 and eo<=2e-5):
                    LOG.warning('[SHARP VR Video] Factor %s failed sample accuracy: covariance=%.3g scale=%.3g orth=%.3g',name,ec,es,eo)
                    continue
                del u,s
                (u,s,n),tc=timed(fn,m)
                LOG.info('[SHARP VR Video] Factor %s: reference=%.4fs candidate=%.4fs fallback=%d/%d covariance=%.3g scale=%.3g orth=%.3g',name,ref_time,tc,n,len(flat),ec,es,eo)
                if tc < .90*ref_time and tc < best_time:
                    best_u,best_s,best_time,best=u,s,tc,name
                    best_rejected=n
                del u,s
            except Exception as exc:
                if name=='native': _NATIVE_UNAVAILABLE.add(str(m.device))
                LOG.warning('[SHARP VR Video] Factor %s qualification unavailable: %s',name,exc)
        _DECISIONS[key]=best
        LOG.info('[SHARP VR Video] Factor qualification: %s; reference=%.4fs selected=%.4fs',best,ref_time,best_time)
        solver_frame(best,best_rejected,m.numel()//9)
        return best_u,best_s
    selected=_DECISIONS[key]
    if selected in choices:
        try:
            u,s,n=choices[selected](m)
            solver_frame(selected,n,m.numel()//9)
            if n: LOG.debug('[SHARP VR Video] Factor fallback %d/%d',n,m.numel()//9)
            return u,s
        except Exception as exc:
            LOG.warning('[SHARP VR Video] Factor frame fallback: %s',exc)
    solver_frame('reference_fallback' if selected in choices else 'reference',0,m.numel()//9)
    return reference(m)

# Experimental visual compatibility, separate from exact solver qualification.
def estimate_thickness(scales, legacy_cov):
    thin = scales[...,2] < scales[...,0]*1e-5
    count = int(thin.sum().item())
    if count < 50:
        return 1.5e-4, count
    old = torch.linalg.svdvals(legacy_cov[thin].float()).clamp_min(0).sqrt()
    ratios = old[...,2] / old[...,0].clamp_min(1e-30)
    k = float(ratios.median().item())
    if not (0 <= k <= .01): k = 1.5e-4
    return k, count

def apply_thickness(scales, k):
    return torch.hypot(scales, scales[..., :1]*k)
