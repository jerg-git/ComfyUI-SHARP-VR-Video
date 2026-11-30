"""Experimental paired-edge coherence of the *composed* inverse warp.
No new motion estimation. Constant translations over a narrow strip enclosed
by two compatible edges; taper outside, reject competing evidence. This is a
2D approximation; it cannot repair width variation already present in raw.
"""
import time
import cv2
import numpy as np
from .ipd_stabilizer import sample


def detect_lines(gray, detector=None):
    if detector is None:
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = detector.detect(np.ascontiguousarray(gray, dtype=np.uint8))[0]
    return np.empty((0,4), np.float32) if lines is None else lines.reshape(-1,4)


def _polarity(gray, p, q, n):
    t = np.linspace(.12,.88,12,dtype=np.float32)[:,None]
    xy = p+(q-p)*t
    a = xy+n*1.35; b=xy-n*1.35
    diff=sample(gray,a[:,0,None],a[:,1,None]).astype(np.float32)-sample(gray,b[:,0,None],b[:,1,None]).astype(np.float32)
    m=float(np.median(diff))
    return m if abs(m)>=8 and np.mean(diff*np.sign(m)>4)>=.66 else 0.


def paired_edges(gray, lines, batched=False):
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
    if batched:
        t=np.linspace(.12,.88,12,dtype=np.float32)[None,:,None]
        xy=p[:,None,:]+(q-p)[:,None,:]*t
        a=xy+n[:,None,:]*1.35;b=xy-n[:,None,:]*1.35
        diff=sample(gray,a[...,0],a[...,1]).astype(np.float32)-sample(gray,b[...,0],b[...,1]).astype(np.float32)
        med=np.median(diff,axis=1)
        pol=np.where((np.abs(med)>=8)&(np.mean(diff*np.sign(med[:,None])>4,axis=1)>=.66),med,0.)
    else:pol=np.array([_polarity(gray,a,b,c) for a,b,c in zip(p,q,n)])
    nearest={}; candidates={}
    for i in range(len(p)):
        if pol[i]==0:continue
        d0=(p-p[i])@n[i];d1=(q-p[i])@n[i]
        t0=(p-p[i])@u[i];t1=(q-p[i])@u[i]
        lo=np.maximum(0,np.minimum(t0,t1));hi=np.minimum(l[i],np.maximum(t0,t1))
        overlap=hi-lo
        # Compare separation over the *overlap*, not distant endpoints.
        denom=np.where(np.abs(t1-t0)>1e-4,t1-t0,1.)
        dlo=d0+(d1-d0)*(lo-t0)/denom; dhi=d0+(d1-d0)*(hi-t0)/denom
        width=(np.abs(dlo)+np.abs(dhi))*.5
        good=(u@u[i]>.985)&(pol*pol[i]<0)&(overlap>=np.maximum(16.,.5*np.minimum(l,l[i])))&(dlo*dhi>0)&(width>=2.)&(width<=14.)&(np.abs(dlo-dhi)<=np.maximum(1.5,.22*width))
        js=np.flatnonzero(good)
        if not len(js):continue
        j=int(js[np.argmin(width[js]+.2*np.abs(dlo[js]-dhi[js]))]);nearest[i]=j
        candidates[i]=(p[i],u[i],n[i],float(lo[j]),float(hi[j]),float(dlo[j]),float(dhi[j]))
    return [candidates[i] for i,j in nearest.items() if i<j and nearest.get(j)==i]


def low_composed(old,new,residual,w,h):
    """Approximate the exact full-resolution composition on the disparity grid.
    Values in full-resolution eye pixels, maps in analysis-grid pixels.
    """
    ah,aw=old.shape;sx=w/aw;sy=h/ah
    x,y=np.meshgrid(np.arange(aw,dtype=np.float32),np.arange(ah,dtype=np.float32))
    xx=(x+.5)*sx-.5;yy=(y+.5)*sy-.5
    fade=np.clip(np.minimum(xx,w-1-xx)/10.,0,1)
    f0=old*fade;f1=new*fade
    r=cv2.resize(residual,(aw,ah),interpolation=cv2.INTER_LINEAR)
    r*=np.clip(np.minimum(np.minimum(xx,w-1-xx),np.minimum(yy,h-1-yy))/8.,0,1)[...,None]
    tx=np.clip(x-(f1-f0)/sx,0,aw-1)
    r=sample(r,tx,y)
    qx=np.clip(x-r[...,0]/sx,0,aw-1);qy=np.clip(y-r[...,1]/sy,0,ah-1)
    dx=sample(f1,qx,qy)
    return np.stack((r[...,0]+dx,r[...,1]),axis=-1).astype(np.float32)


def width_constraints(total,raw,known,gray,depth,depth_valid,lines,sx,sy,batched=False):
    """Build shared translation targets and soft weights in OUTPUT coordinates.
    Seeds derive from the existing Hybrid field, never from zero confidence holes.
    The whole width plus small sampling margin receives one translation. Target
    is a robust consensus of the already redistributed composed field; the
    vertical component is included to avoid apparent width changes on slants.
    """
    start=time.perf_counter();h,w=raw.shape
    acc=np.zeros((h,w,2),np.float32);sq=np.zeros_like(acc);weight=np.zeros((h,w),np.float32)
    pairs=paired_edges(gray,lines,batched=batched);accepted=0;before=[];after=[]
    for p,u,n,lo,hi,dlo,dhi in pairs:
        # Bounded ROI around paired overlap, plus motion and transition margin.
        pts=np.array([p+u*lo,p+u*hi,p+u*lo+n*dlo,p+u*hi+n*dhi]);margin=10
        a=max(0,int(np.floor(pts[:,0].min()-margin)));b=min(w,int(np.ceil(pts[:,0].max()+margin))+1)
        c=max(0,int(np.floor(pts[:,1].min()-margin)));d=min(h,int(np.ceil(pts[:,1].max()+margin))+1)
        if b<=a or d<=c:continue
        yy,xx=np.ogrid[c:d,a:b];t=(xx-p[0])*u[0]+(yy-p[1])*u[1];v=(xx-p[0])*n[0]+(yy-p[1])*n[1]
        edge=dlo+(dhi-dlo)*np.clip((t-lo)/(hi-lo),0,1)
        low=np.minimum(0,edge);high=np.maximum(0,edge)
        inside=(t>=lo)&(t<=hi)&(v>=low-1)&(v<=high+1)
        f=raw[c:d,a:b];kn=known[c:d,a:b];active=inside&kn&(np.abs(f)>.12)
        if active.sum()<max(10,(hi-lo)*.18):continue
        seed=f[active];med=float(np.median(seed));sign=np.sign(med)
        if abs(med)<.15 or np.mean(seed*sign>0)<.9:continue
        if np.median(np.abs(seed-med))>max(.45,.45*abs(med)):continue
        if np.ptp(t[active])<max(6.,.15*(hi-lo)):continue
        if np.sum(inside&kn&(f*sign<-.2))>max(3,.07*active.sum()):continue
        # Sample total near output positions of the original strip. The seed
        # offset is only a first approximation; widen plateau by 1.5 grid px.
        ys,xs=np.nonzero(active);xs=xs.astype(np.float32)+a;ys=ys.astype(np.float32)+c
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
        z=depth[c:d,a:b];dv=depth_valid[c:d,a:b];zs=z[active&dv]
        if len(zs)>=8:
            z0=float(np.median(zs));tol=max(3.,min(6.,3.+float(np.median(np.abs(zs-z0)))))
            taper*=((dist<=1.5)|(~dv)|(np.abs(z-z0)<=tol))
        taper*=~(kn&(f*sign<-.2))
        ww=taper.astype(np.float32)
        if not np.any(ww>.5):continue
        acc[c:d,a:b]+=ww[...,None]*target;sq[c:d,a:b]+=ww[...,None]*target**2;weight[c:d,a:b]+=ww;accepted+=1
        local=total[c:d,a:b,0];core=ww>.98
        if core.sum()>4:before.append(float(np.percentile(local[core],95)-np.percentile(local[core],5)));after.append(0.)
    target=acc/np.maximum(weight[...,None],1e-6)
    var=np.maximum(0,sq/np.maximum(weight[...,None],1e-6)-target**2)
    blend=np.clip(weight,0,1)*np.clip(1-var[...,0]/.8,0,1)*np.clip(1-var[...,1]/.12,0,1)
    return target.astype(np.float32),blend.astype(np.float32),dict(seconds=time.perf_counter()-start,pairs_detected=len(pairs),pairs_accepted=accepted,paired_fraction=float((blend>.5).mean()),mean_proposed_core_horizontal_span_px=float(np.mean(before)) if before else 0.)


def stabilize_weights(weight,target,prev,flow,valid,old,prev_old,sx,sy):
    """Transport only the confidence envelope, not displacement amplitude.
    Current raw -> current disparity-corrected -> previous corrected -> previous
    raw -> previous output approximation. Only current/previous agreeing support
    participates. New or lost pairs never survive solely through stale history.
    """
    if prev is None or flow is None or valid is None:return weight
    h,w=weight.shape;fh,fw=flow.shape[:2]
    x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    # Current output to raw using pair translation, then to Hybrid mid image.
    rx=x-target[...,0]/sx;ry=y-target[...,1]/sy
    mx=rx+sample(old,rx,ry)/sx;my=ry
    fx=(mx+.5)*fw/w-.5;fy=(my+.5)*fh/h-.5
    ef=sample(flow,fx,fy);ok=sample(valid.astype(np.float32),fx,fy)>.95
    px=mx+ef[...,0]*w/fw;py=my+ef[...,1]*h/fh
    prx=px-sample(prev_old,px,py)/sx
    pw,pt=prev
    # Previous paired map is in output coordinates, not raw coordinates.
    pp=sample(pt,prx,py);ox=prx+pp[...,0]/sx;oy=py+pp[...,1]/sy
    past=sample(pw,ox,oy);past_t=sample(pt,ox,oy)
    use=ok&(weight>.12)&(past>.12)&(past_t[...,0]*target[...,0]>0)&(np.abs(past_t[...,0]-target[...,0])<2.)
    # Never dilute the fully constrained interior: stabilize tapered weights only.
    use&=(weight<.98)
    return np.where(use,.75*weight+.25*past,weight).astype(np.float32)
