"""Shot-wise global disparity stabilization from persistent stereo feature IDs.
Only baseline changes and whole-eye translations; no per-pixel geometry edits.
"""
import numpy as np
import cv2


def robust_pair(x,y):
    """Estimate y = a*x+b, robustly. Return None slope if poorly identifiable."""
    if len(x)<16:return None
    m=np.median(x); spread=np.percentile(x,90)-np.percentile(x,10)
    shift=float(np.median(y-x)); a=None;b=None
    if spread>=4:
        A=np.column_stack((np.ones(len(x)),(x-m)/spread)); weights=np.ones(len(x))
        for _ in range(4):
            q=np.sqrt(weights); beta=np.linalg.lstsq(A*q[:,None],(y-x)*q,rcond=None)[0]
            err=y-x-A@beta; sig=max(.15,1.4826*np.median(abs(err-np.median(err))))
            weights=np.minimum(1,1.5*sig/np.maximum(abs(err),1e-6))
        a=1+float(beta[1]/spread);b=float(beta[0]-(a-1)*m)
        if not .5<=a<=2 or np.median(abs(y-a*x-b))>max(2.,.15*spread):a=b=None
    return shift,a,b


def graph(n,edges):
    """Solve differences on largest connected component. NaN outside support."""
    adj=[set() for _ in range(n)]
    for i,j,_,_ in edges:adj[i].add(j);adj[j].add(i)
    seen=set();groups=[]
    for i in range(n):
        if i in seen:continue
        g={i};queue=[i];seen.add(i)
        while queue:
            for j in adj[queue.pop()]-seen:seen.add(j);g.add(j);queue.append(j)
        groups.append(g)
    g=sorted(max(groups,key=len));result=np.full(n,np.nan)
    if len(g)<max(4,n//3):return result
    index={v:k for k,v in enumerate(g)};rows=[];vals=[];weights=[]
    for i,j,d,w in edges:
        if i not in index or j not in index:continue
        row=np.zeros(len(g));row[index[i]]=-1;row[index[j]]=1
        rows.append(row);vals.append(d);weights.append(w)
    rows.append(np.ones(len(g))/len(g));vals.append(0.);weights.append(100.)
    A=np.array(rows);v=np.array(vals);base=np.array(weights);q=base.copy()
    for _ in range(4):
        root=np.sqrt(q);sol=np.linalg.lstsq(A*root[:,None],v*root,rcond=None)[0]
        err=A@sol-v;sig=max(1e-4,1.4826*np.median(abs(err[:-1]-np.median(err[:-1]))));q=base*np.minimum(1,1.5*sig/np.maximum(abs(err),1e-8));q[-1]=100.
    result[g]=sol;return result


def trend(v,radius,anchor):
    out=np.full_like(v,np.nan);ids=np.flatnonzero(np.isfinite(v))
    if len(ids)<4:return out
    if anchor:out[ids]=np.median(v[ids]);return out
    for i in ids:
        k=ids[abs(ids-i)<=radius];x=k-i
        if len(k)<3:continue
        q=np.exp(-.5*(x/max(1,radius*.55))**2)**.5
        A=np.column_stack((np.ones(len(k)),x));out[i]=np.linalg.lstsq(A*q[:,None],v[k]*q,rcond=None)[0][0]
    return out


def bridge(v,identity):
    """Bridge short holes; fade to identity around longer unsupported intervals."""
    v=v.copy();ids=np.flatnonzero(np.isfinite(v));valid=np.isfinite(v)
    for a,b in zip(ids[:-1],ids[1:]):
        if 1<b-a<=3:v[a:b+1]=np.linspace(v[a],v[b],b-a+1)
    valid=np.isfinite(v);out=np.where(valid,v,identity)
    missing=np.flatnonzero(~valid)
    if len(missing):
        for i in np.flatnonzero(valid):
            distance=np.min(abs(missing-i));out[i]=identity+(out[i]-identity)*min(1.,distance/3.)
    return out


def fit_shot(D,fps,anchor=False,interrupt=lambda:None):
    D=np.asarray(D,float);n=len(D);radius=max(3,min(16,round(fps*.3)))
    center=float(np.nanmedian(D)) if np.isfinite(D).any() else 0.
    edges=[];scale_edges=[];pairs=[]
    for j in range(n):
        interrupt()
        for lag in (1,2,4,8,16,32):
            i=j-lag
            if i<0:continue
            ok=np.isfinite(D[i])&np.isfinite(D[j]);count=int(ok.sum())
            if count<16:continue
            result=robust_pair(D[i,ok]-center,D[j,ok]-center)
            if result is None:continue
            d,a,b=result;weight=min(count,200)/200/np.sqrt(lag)
            edges.append((i,j,d,weight))
            if a is not None:scale_edges.append((i,j,np.log(a),weight));pairs.append((i,j,a,b,weight))
    offset=graph(n,edges);logscale=graph(n,scale_edges)
    s=np.exp(logscale);offset_edges=[(i,j,b/s[j],w) for i,j,a,b,w in pairs if np.isfinite(s[i]) and np.isfinite(s[j])]
    canon=graph(n,offset_edges);o=canon*s
    target_offset=trend(offset,radius,anchor);target_s=trend(logscale,radius,anchor);target_o=trend(o,radius,anchor)
    ds=.9*(target_offset-offset)
    # Keep the baseline centered on the requested nominal value, and limit variation.
    k=np.exp(.9*(target_s-logscale)); k=np.clip(k,.8,1.2)
    if np.isfinite(k).any():k=np.clip(k/np.mean(k[np.isfinite(k)]),.8,1.2)
    # target D = k*D + delta; account for actual bounded/normalized k.
    dc=.9*target_o+.1*o-k*o+(1-k)*center
    dc[~np.isfinite(k)]=np.nan
    # When scale is unsupported, combined falls back to the shift-only estimate.
    dc=np.where(np.isfinite(dc),dc,ds)
    shifts=bridge(np.clip(ds,-64,64),0.);scales=bridge(k,1.);combined=bridge(np.clip(dc,-64,64),0.)
    rows=[]
    for i in range(n):
        rows.append(dict(shift_px=float(shifts[i]),scale_factor=float(scales[i]),combined_shift_px=float(combined[i]),shift_supported=bool(np.isfinite(ds[i])),scale_supported=bool(np.isfinite(k[i])),observations=int(np.isfinite(D[i]).sum())))
    return rows,dict(shift_edges=len(edges),scale_edges=len(scale_edges),reference_half_disparity_px=center,shift_supported_frames=int(np.isfinite(ds).sum()),scale_supported_frames=int(np.isfinite(k).sum()),radius_frames=radius,stationary_anchor=anchor)


def fit_plan(plan,fps,anchor,interrupt):
    rows=[dict(shift_px=0.,scale_factor=1.,combined_shift_px=0.,shift_supported=False,scale_supported=False,observations=0) for _ in plan.source];shots=[]
    for s in plan.tracks:
        D=(s['l'][:,:,0]-s['r'][:,:,0])*.5*plan.scale[0]
        fit,diag=fit_shot(D,fps,anchor,interrupt);rows[s['start']:s['end']]=fit;shots.append(dict(start=s['start'],end=s['end'],**diag))
    return rows,shots


def shift_eyes(rgb,eye_width,delta):
    if abs(delta)<1e-6:return rgb
    h=rgb.shape[0]; out=[]
    for e,sign in enumerate((1,-1)):
        out.append(cv2.warpAffine(rgb[:,e*eye_width:(e+1)*eye_width],np.float32([[1,0,sign*delta],[0,1,0]]),(eye_width,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
    return np.concatenate(out,axis=1)


def observed_global_motion(metrics,names,interrupt=lambda:None):
    """Re-measure full shot global half-disparity motion from actual output matches.
    Shared IDs across the four target-IPD variants; no stationarity filter.
    Not a ground truth drift metric for moving shots.
    """
    shots=[]
    for s,data in zip(metrics.plan.tracks,metrics.data):
        disparities={n:(data[n][0,:,:,0]-data[n][1,:,:,0])*.5*metrics.plan.scale[0] for n in names}
        common=np.logical_and.reduce([np.isfinite(d) for d in disparities.values()]);T=len(common)
        shot=dict(start=s['start'],end=s['end'],common_observations=int(common.sum()),variants={})
        for n,d in disparities.items():
            edges=[]
            for j in range(T):
                interrupt()
                for lag in (1,2,4,8,16,32):
                    i=j-lag
                    if i<0:continue
                    ok=common[i]&common[j];count=int(ok.sum())
                    if count>=16:edges.append((i,j,float(np.median(d[j,ok]-d[i,ok])),min(count,200)/200/np.sqrt(lag)))
            offset=graph(T,edges);v=offset[np.isfinite(offset)];a=np.diff(offset,n=2);a=a[np.isfinite(a)]
            shot['variants'][n]=dict(supported_frames=len(v),edges=len(edges),global_half_disparity_span_px=float(np.ptp(np.percentile(v,[5,95]))) if len(v) else None,global_half_disparity_acceleration_rms_px=float(np.sqrt(np.mean(a*a))) if len(a) else None,per_frame_offset_px=[float(x) if np.isfinite(x) else None for x in offset])
        shots.append(shot)
    return dict(shots=shots,note='Actual rematched stereo images; common target-IPD feature IDs, no stationarity requirement. Global disparity span is a drift proxy only for stationary shots. Moving scenes may have legitimate disparity changes.')
