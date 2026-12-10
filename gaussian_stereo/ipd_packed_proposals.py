"""v0.3.25 packed narrow-strip proposal rasterization.
Only pixels within the finite line ROI and a conservative transverse envelope
are visited. Robust medians and depth/conflict gates retain the reference math.
The dense propagation/envelope and final RGB composition use existing CUDA.
"""
import time
import os
import cv2
import numpy as np
from .ipd_surface import propagate
from .ipd_deformation_guard import limit_component
from .ipd_width_coherence import detect_lines, _polarity
from .ipd_stabilizer import sample


def strip_indices(a,b,c,d,x0,y0,ux,uy,radius):
    """Unique integer coordinates in a conservative oriented strip. No clamping duplicates."""
    if abs(uy)>=abs(ux):
        yy=np.arange(c,d,dtype=np.intp)[:,None]
        center=x0+(yy-y0)*ux/uy
        extent=int(np.ceil(radius/abs(uy)))+2
        xx=np.floor(center).astype(np.intp)+np.arange(-extent,extent+1,dtype=np.intp)[None,:]
        yy=np.broadcast_to(yy,xx.shape)
    else:
        xx=np.arange(a,b,dtype=np.intp)[None,:]
        center=y0+(xx-x0)*uy/ux
        extent=int(np.ceil(radius/abs(ux)))+2
        yy=np.floor(center).astype(np.intp)+np.arange(-extent,extent+1,dtype=np.intp)[:,None]
        xx=np.broadcast_to(xx,yy.shape)
    valid=(xx>=a)&(xx<b)&(yy>=c)&(yy<d)
    return yy[valid],xx[valid]

def redistribute_packed(field, known, gray, depth, depth_valid, sx, sy, detector=None, lines=None, acceleration=None):
    """Horizontal field in output-eye px, analysis-grid guidance.

    Generic short-range filling with depth/appearance barriers plus robust
    consensus along long image edges. Soft transverse taper, no extrapolation
    past line endpoints. Conflicting evidence vetoes an extension. Apply only
    a loose safety envelope to the *added* field, not the Hybrid estimate.
    """
    start=time.perf_counter();f=np.asarray(field,np.float32);known=np.asarray(known,bool)
    h,w=f.shape;depth=np.asarray(depth,np.float32);dv=np.asarray(depth_valid,bool)&np.isfinite(depth)
    active=known&(np.abs(f)>.12)
    empty=dict(seconds=0.,lines_detected=0,lines_accepted=0,extended_fraction=0.,changed_fraction=0.,mean_abs_ratio=1.,max_added_px=0.,max_added_neighbor_delta_px=0.)
    if not active.any():return f.copy(),empty
    # Short-range generic proposal; keep measured seeds rather than diffusing
    # them toward zero. Use only trustworthy geometry for this fallback.
    p,_=(acceleration.propagate(f,known&dv,dv,depth,gray) if acceleration is not None else propagate(f,known&dv,dv,depth,gray,iterations=4))
    base=np.where((~known)&dv&(np.abs(p)>.05),p,f).astype(np.float32)
    if lines is None:lines=detect_lines(gray,detector)
    lengths=np.linalg.norm(lines[:,2:]-lines[:,:2],axis=1)
    # Prefer long structures; bounded work and no orientation preference.
    order=np.argsort(-lengths)[:256];acc=np.zeros_like(f);weight=np.zeros_like(f);sq=np.zeros_like(f)
    accepted=0
    # Exact upper bound: the active core is a subset of this bounding box.
    # Skip only lines that cannot possibly meet the original support threshold.
    optimized=os.environ.get('SHARP_VR_STAB_LEGACY','0')!='1'
    integral=cv2.integral(active.astype(np.uint8),sdepth=cv2.CV_32S) if optimized and len(order)>=32 else None
    rejected_bounds=0; considered=0
    for j in order:
        length=float(lengths[j]);min_len=max(16.,min(w,h)*.045)
        if length<min_len:break
        x0,y0,x1,y1=map(float,lines[j]);ux=(x1-x0)/length;uy=(y1-y0)/length
        radius=4.5 # analysis pixels, roughly 9 at 1080p
        a=max(0,int(np.floor(min(x0,x1)-radius-1)));b=min(w,int(np.ceil(max(x0,x1)+radius+1))+1)
        c=max(0,int(np.floor(min(y0,y1)-radius-1)));d=min(h,int(np.ceil(max(y0,y1)+radius+1))+1)
        if b<=a or d<=c:continue
        considered+=1
        if integral is not None and int(integral[d,b])-int(integral[c,b])-int(integral[d,a])+int(integral[c,a])<max(8,int(length*.14)):
            rejected_bounds+=1;continue
        yy,xx=strip_indices(a,b,c,d,x0,y0,ux,uy,radius+1);dx=xx-x0;dy=yy-y0
        if not len(xx):continue
        t=dx*ux+dy*uy;normal=-dx*uy+dy*ux
        corridor=(t>=0)&(t<=length)&(np.abs(normal)<=radius)
        core=corridor&(np.abs(normal)<=2.5)
        loc=f[yy,xx];kn=known[yy,xx];act=active[yy,xx]&core
        n=int(act.sum());nknown=int((kn&core).sum())
        if n<max(8,int(length*.14)) or n/max(1,nknown)<.14:continue
        ts=t[act];span=np.ptp(ts)
        if span<max(6.,.12*length):continue
        vals=loc[act];med=float(np.median(vals));sign=np.sign(med)
        if abs(med)<.15 or np.mean(vals*sign>0)<.88:continue
        mad=float(np.median(np.abs(vals-med)))
        if mad>max(.45,.45*abs(med)):continue
        # Robust consensus on measured nonzero support. The target cannot
        # exceed the existing Hybrid80 disparity cap or rely on any extrapolated amplitude.
        target=float(np.clip(med,-6.,6.))
        # Avoid overriding a line where strong contrary evidence is present.
        conflict=kn&core&(loc*sign<-.20)
        if conflict.sum()>max(3,.10*nknown):continue
        ld=depth[yy,xx];lv=dv[yy,xx];z=ld[act&lv]
        gate=np.ones(loc.shape,bool)
        if len(z)>=8:
            if not optimized:
                zm=float(np.median(z));spread=float(np.percentile(z,75)-np.percentile(z,25))
            # A slanted surface can have a depth gradient; compare against a
            # robust linear along-line depth prediction, not one global depth.
            zt=t[act&lv];bins=np.floor(zt/max(8.,length/8)).astype(int)
            bt=[];bz=[]
            for k in np.unique(bins):
                take=bins==k
                if take.sum()>=3:bt.append(float(np.median(zt[take])));bz.append(float(np.median(z[take])))
            if len(bt)>=2:
                slopes=[(bz[v]-bz[u])/(bt[v]-bt[u]) for u in range(len(bt)) for v in range(u+1,len(bt)) if bt[v]-bt[u]>4]
                slope=float(np.median(slopes)) if slopes else 0.
                offset=float(np.median(z-slope*zt));err=np.abs(ld-(offset+slope*t))
                err_seed=np.abs(z-(offset+slope*zt));tol=max(2.5,min(5.,2.5+float(np.median(err_seed))))
            else:
                if optimized:
                    zm=float(np.median(z));quartiles=np.percentile(z,[25,75]);spread=float(quartiles[1]-quartiles[0])
                err=np.abs(ld-zm);tol=max(2.5,min(5.,2.5+spread))
            # Shift the immediate edge footprint coherently. Farther from the
            # edge, require compatibility with the observed surface depth.
            gate=(~lv)|(err<=tol)|(np.abs(normal)<=1.0)
        # Avoid overwriting trusted contrary local motion or strong same-sign
        # values far from the consensus. They are not confidence holes.
        contrary=kn&((loc*sign<-.20)|(np.abs(loc-target)>max(1.5,abs(target)*.8))&(np.abs(loc)>.25))
        taper=np.clip((radius-np.abs(normal))/(radius-1.4),0,1)*np.clip(np.minimum(t,length-t)/5.,0,1)
        # Coherent interior shift; smooth transition at endpoints and sides.
        # Use partial support when a line is mostly unobserved, but do not
        # attenuate the center of a well-supported line.
        confidence=min(1.,n/max(1.,length*.30))*min(1.,span/max(1.,length*.22))
        ww=(taper*confidence*corridor*gate*(~contrary)).astype(np.float32)
        if not np.any(ww>.1):continue
        acc[yy,xx]+=ww*target;weight[yy,xx]+=ww;sq[yy,xx]+=ww*target*target;accepted+=1
    mean=acc/np.maximum(weight,1e-6);var=np.maximum(0,sq/np.maximum(weight,1e-6)-mean*mean)
    blend=np.clip(weight,0,1)*np.clip(1-var/.8,0,1)
    proposed=base+(mean-base)*blend
    # Loose bound on added displacement slopes only. Unlike the old guard,
    # it can increase a missing correction and doesn't shrink Hybrid80 itself.
    extra=np.clip(proposed-f,-6.,6.).astype(np.float32)
    extra=acceleration.limit(extra,.65,sx,sy) if acceleration is not None else limit_component(extra,.65,sx,sy)
    out=np.clip(f+extra,-6.,6.).astype(np.float32)
    dif=np.abs(out-f);neighbor=max(float(np.max(np.abs(np.diff(extra,axis=k))))/spacing for k,spacing in ((0,sy),(1,sx)) if f.shape[k]>1)
    return out,dict(seconds=time.perf_counter()-start,lines_detected=int(len(lines)),lines_accepted=accepted,lines_considered=considered,lines_bound_rejected=rejected_bounds,
        extended_fraction=float(((~known)&(np.abs(out)>.12)).mean()),changed_fraction=float((dif>.05).mean()),
        mean_abs_ratio=float(np.abs(out).sum()/max(1e-6,np.abs(f).sum())),max_added_px=float(dif.max()),max_added_neighbor_delta_px=neighbor)


def paired_edges_packed(gray, lines):
    """Nearest opposite-polarity parallel edge, with substantial overlap.
    Match in analysis pixels; no global orientation assumption. Mutual nearest
    choices reduce joining neighboring rods across repetitive background gaps.
    """
    h,w=gray.shape; lines=np.asarray(lines,np.float32).reshape(-1,4)
    length=np.linalg.norm(lines[:,2:]-lines[:,:2],axis=1)
    idx=np.argsort(-length)[:256]; idx=idx[length[idx]>=max(18.,min(w,h)*.045)]
    p=lines[idx,:2].copy();q=lines[idx,2:].copy();l=length[idx]
    if len(p)<2:return []
    u=(q-p)/l[:,None]
    flip=(u[:,1]<0)|((np.abs(u[:,1])<.001)&(u[:,0]<0))
    p[flip],q[flip]=q[flip].copy(),p[flip].copy();u[flip]*=-1
    n=np.stack((-u[:,1],u[:,0]),axis=1)
    if True:
        t=np.linspace(.12,.88,12,dtype=np.float32)[None,:,None]
        xy=p[:,None,:]+(q-p)[:,None,:]*t
        a=xy+n[:,None,:]*1.35;b=xy-n[:,None,:]*1.35
        diff=sample(gray,a[...,0],a[...,1]).astype(np.float32)-sample(gray,b[...,0],b[...,1]).astype(np.float32)
        med=np.median(diff,axis=1)
        pol=np.where((np.abs(med)>=8)&(np.mean(diff*np.sign(med[:,None])>4,axis=1)>=.66),med,0.)
    else:pol=np.array([_polarity(gray,a,b,c) for a,b,c in zip(p,q,n)])
    # All candidate comparisons in one compact N x N matrix. At most 256 lines.
    pp=p[None,:,:]-p[:,None,:]; qp=q[None,:,:]-p[:,None,:]
    d0=(pp*n[:,None,:]).sum(-1);d1=(qp*n[:,None,:]).sum(-1)
    t0=(pp*u[:,None,:]).sum(-1);t1=(qp*u[:,None,:]).sum(-1)
    lo=np.maximum(0,np.minimum(t0,t1));hi=np.minimum(l[:,None],np.maximum(t0,t1))
    overlap=hi-lo;denom=np.where(np.abs(t1-t0)>1e-4,t1-t0,1.)
    dlo=d0+(d1-d0)*(lo-t0)/denom;dhi=d0+(d1-d0)*(hi-t0)/denom
    width=(np.abs(dlo)+np.abs(dhi))*.5
    good=((u@u.T)>.985)&(pol[:,None]*pol[None,:]<0)&(overlap>=np.maximum(16.,.5*np.minimum(l[:,None],l[None,:])))&(dlo*dhi>0)&(width>=2.)&(width<=14.)&(np.abs(dlo-dhi)<=np.maximum(1.5,.22*width))
    score=np.where(good,width+.2*np.abs(dlo-dhi),np.inf)
    best=np.argmin(score,axis=1);valid=good.any(axis=1)
    return [(p[i],u[i],n[i],float(lo[i,j]),float(hi[i,j]),float(dlo[i,j]),float(dhi[i,j])) for i,j in enumerate(best) if valid[i] and i<j and valid[j] and best[j]==i]


def width_constraints_packed(total,raw,known,gray,depth,depth_valid,lines,sx,sy,batched=False):
    """Build shared translation targets and soft weights in OUTPUT coordinates.
    Seeds derive from the existing Hybrid field, never from zero confidence holes.
    The whole width plus small sampling margin receives one translation. Target
    is a robust consensus of the already redistributed composed field; the
    vertical component is included to avoid apparent width changes on slants.
    """
    start=time.perf_counter();h,w=raw.shape
    acc=np.zeros((h,w,2),np.float32);sq=np.zeros_like(acc);weight=np.zeros((h,w),np.float32)
    pairs=paired_edges_packed(gray,lines);accepted=0;before=[];after=[]
    for p,u,n,lo,hi,dlo,dhi in pairs:
        # Bounded ROI around paired overlap, plus motion and transition margin.
        pts=np.array([p+u*lo,p+u*hi,p+u*lo+n*dlo,p+u*hi+n*dhi]);margin=10
        a=max(0,int(np.floor(pts[:,0].min()-margin)));b=min(w,int(np.ceil(pts[:,0].max()+margin))+1)
        c=max(0,int(np.floor(pts[:,1].min()-margin)));d=min(h,int(np.ceil(pts[:,1].max()+margin))+1)
        if b<=a or d<=c:continue
        yy,xx=strip_indices(a,b,c,d,float(p[0]),float(p[1]),float(u[0]),float(u[1]),max(abs(dlo),abs(dhi))+16)
        if not len(xx):continue
        t=(xx-p[0])*u[0]+(yy-p[1])*u[1];v=(xx-p[0])*n[0]+(yy-p[1])*n[1]
        edge=dlo+(dhi-dlo)*np.clip((t-lo)/(hi-lo),0,1)
        low=np.minimum(0,edge);high=np.maximum(0,edge)
        inside=(t>=lo)&(t<=hi)&(v>=low-1)&(v<=high+1)
        f=raw[yy,xx];kn=known[yy,xx];active=inside&kn&(np.abs(f)>.12)
        if active.sum()<max(10,(hi-lo)*.18):continue
        seed=f[active];med=float(np.median(seed));sign=np.sign(med)
        if abs(med)<.15 or np.mean(seed*sign>0)<.9:continue
        if np.median(np.abs(seed-med))>max(.45,.45*abs(med)):continue
        if np.ptp(t[active])<max(6.,.15*(hi-lo)):continue
        if np.sum(inside&kn&(f*sign<-.2))>max(3,.07*active.sum()):continue
        # Sample total near output positions of the original strip. The seed
        # offset is only a first approximation; widen plateau by 1.5 grid px.
        ys=yy[active].astype(np.float32);xs=xx[active].astype(np.float32)
        vals=sample(total,(xs+med/sx)[:,None],ys[:,None]).reshape(-1,2)
        useful=(vals[:,0]*sign>.12)&(np.abs(vals[:,0]-med)<=max(2.5,abs(med)))
        if useful.sum()<max(6,.25*len(vals)):continue
        target=np.median(vals[useful],axis=0).astype(np.float32)
        if abs(target[0])<.15:continue
        target=np.clip(target,[-8.,-.75],[8.,.75]).astype(np.float32)
        # Pair width in output coordinates: translate entire strip, not each edge.
        shift=np.array([target[0]/sx,target[1]/sy],np.float32)
        ot=t-float(shift@u);ov=v-float(shift@n)
        oe=dlo+(dhi-dlo)*np.clip((ot-lo)/(hi-lo),0,1)
        dist=np.maximum(np.minimum(0,oe)-ov,ov-np.maximum(0,oe))
        longitudinal=np.clip(np.minimum(ot-lo,hi-ot)/5.,0,1)
        taper=np.clip((4.-dist)/2.5,0,1)*longitudinal
        # Outside the paired footprint require consistent depth where available;
        # never propagate over explicitly opposing trusted motion in raw coords.
        z=depth[yy,xx];dv=depth_valid[yy,xx];zs=z[active&dv]
        if len(zs)>=8:
            z0=float(np.median(zs));tol=max(3.,min(6.,3.+float(np.median(np.abs(zs-z0)))))
            taper*=((dist<=1.5)|(~dv)|(np.abs(z-z0)<=tol))
        taper*=~(kn&(f*sign<-.2))
        ww=taper.astype(np.float32)
        if not np.any(ww>.5):continue
        acc[yy,xx]+=ww[...,None]*target;sq[yy,xx]+=ww[...,None]*target**2;weight[yy,xx]+=ww;accepted+=1
        local=total[yy,xx,0];core=ww>.98
        if core.sum()>4:before.append(float(np.percentile(local[core],95)-np.percentile(local[core],5)));after.append(0.)
    target=acc/np.maximum(weight[...,None],1e-6)
    var=np.maximum(0,sq/np.maximum(weight[...,None],1e-6)-target**2)
    blend=np.clip(weight,0,1)*np.clip(1-var[...,0]/.8,0,1)*np.clip(1-var[...,1]/.12,0,1)
    return target.astype(np.float32),blend.astype(np.float32),dict(seconds=time.perf_counter()-start,pairs_detected=len(pairs),pairs_accepted=accepted,paired_fraction=float((blend>.5).mean()),mean_proposed_core_horizontal_span_px=float(np.mean(before)) if before else 0.)

