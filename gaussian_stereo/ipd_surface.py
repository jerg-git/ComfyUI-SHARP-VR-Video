"""Experimental confidence-weighted correction propagation on the analysis grid.
No new optical flow, model, or 3-D geometry change. Hard depth/appearance
barriers and a short diffusion radius; the original full-resolution guard
still runs afterwards. This is not segmentation or an occlusion solver.
"""
import time
import numpy as np


def propagate(field, seeds, domain, disparity_px, gray, iterations=4):
    start = time.perf_counter()
    field = np.asarray(field, np.float32)
    scalar = field.ndim == 2
    f = field[..., None] if scalar else field
    domain = np.asarray(domain, bool) & np.isfinite(disparity_px)
    seeds = np.asarray(seeds, bool) & domain & np.isfinite(f).all(axis=2)
    if not seeds.any():
        return np.zeros_like(field), dict(seconds=time.perf_counter()-start, seed_fraction=0., propagated_fraction=0.)
    d = np.asarray(disparity_px, np.float32)
    g = np.asarray(gray, np.float32)
    def weights(a,b):
        dd=np.abs(d[a]-d[b]); dg=np.abs(g[a]-g[b])
        ok=domain[a]&domain[b]&(dd<=2.5)&(dg<=55.)
        return np.where(ok,np.exp(-np.minimum(dd,50.)/1.5-np.minimum(dg,255.)/28.),0.).astype(np.float32)
    wx=weights(np.s_[:,:-1],np.s_[:,1:]); wy=weights(np.s_[:-1,:],np.s_[1:,:])
    # Transport confidence and its weighted displacement together. A seed
    # keeps contributing at each step; unknown pixels are not zero-valued data.
    seed=seeds.astype(np.float32)
    initial=np.concatenate((np.where(seeds[...,None],f,0.),seed[...,None]),axis=2)
    degree=np.ones_like(seed)
    degree[:,:-1]+=wx; degree[:,1:]+=wx; degree[:-1,:]+=wy; degree[1:,:]+=wy
    v=initial.copy(); fidelity=2.*seed
    denom=(degree+fidelity)[...,None]
    fixed=2.*initial
    for _ in range(iterations):
        accum=v+fixed
        accum[:,:-1]+=wx[...,None]*v[:,1:]
        accum[:,1:]+=wx[...,None]*v[:,:-1]
        accum[:-1,:]+=wy[...,None]*v[1:,:]
        accum[1:,:]+=wy[...,None]*v[:-1,:]
        v=accum/denom
    conf=v[...,-1]
    # Low-support proposals fade out instead of extrapolating unboundedly.
    out=v[...,:-1]/np.maximum(conf[...,None],1e-6)
    out*=np.clip((conf-.08)/.32,0.,1.)[...,None]*domain[...,None]
    out=np.where(np.isfinite(out),out,0.).astype(np.float32)
    info=dict(seconds=time.perf_counter()-start, seed_fraction=float(seeds.mean()),
              propagated_fraction=float(((~seeds)&domain&(conf>.08)).mean()),
              supported_fraction=float((domain&(conf>.08)).mean()))
    return (out[...,0] if scalar else out),info


def propagate_scalar_planar(field,seeds,domain,disparity_px,gray,iterations=4):
    """Same scalar stencil and operation order, contiguous confidence/value planes.
    Avoid interleaved two-channel broadcast temporaries. Vector inputs use the
    original implementation. No change to gates, weights or iteration count.
    """
    if field.ndim!=2:return propagate(field,seeds,domain,disparity_px,gray,iterations)
    start=time.perf_counter();f=np.asarray(field,np.float32)
    domain=np.asarray(domain,bool)&np.isfinite(disparity_px)
    seeds=np.asarray(seeds,bool)&domain&np.isfinite(f)
    if not seeds.any():return np.zeros_like(f),dict(seconds=time.perf_counter()-start,seed_fraction=0.,propagated_fraction=0.)
    d=np.asarray(disparity_px,np.float32);g=np.asarray(gray,np.float32)
    def weights(a,b):
        dd=np.abs(d[a]-d[b]);dg=np.abs(g[a]-g[b]);ok=domain[a]&domain[b]&(dd<=2.5)&(dg<=55.)
        return np.where(ok,np.exp(-np.minimum(dd,50.)/1.5-np.minimum(dg,255.)/28.),0.).astype(np.float32)
    wx=weights(np.s_[:,:-1],np.s_[:,1:]);wy=weights(np.s_[:-1,:],np.s_[1:,:])
    seed=seeds.astype(np.float32);initial=np.stack((np.where(seeds,f,0.),seed))
    degree=np.ones_like(seed);degree[:,:-1]+=wx;degree[:,1:]+=wx;degree[:-1,:]+=wy;degree[1:,:]+=wy
    denom=degree+2.*seed;fixed=2.*initial;v=initial.copy();accum=np.empty_like(v)
    for _ in range(iterations):
        np.add(v,fixed,out=accum)
        accum[:,:,:-1]+=wx*v[:,:,1:];accum[:,:,1:]+=wx*v[:,:,:-1]
        accum[:,:-1,:]+=wy*v[:,1:,:];accum[:,1:,:]+=wy*v[:,:-1,:]
        np.divide(accum,denom,out=v)
    conf=v[1];out=v[0]/np.maximum(conf,1e-6)
    out*=np.clip((conf-.08)/.32,0.,1.)*domain
    out=np.where(np.isfinite(out),out,0.).astype(np.float32)
    return out,dict(seconds=time.perf_counter()-start,seed_fraction=float(seeds.mean()),propagated_fraction=float(((~seeds)&domain&(conf>.08)).mean()),supported_fraction=float((domain&(conf>.08)).mean()))
