"""Private Hybrid80 correction redistribution experiment.

Original estimators and their histories are shared exactly with the control.
Long, oriented image edges supply additional spatial constraints, not motion
estimates. Low-confidence holes are not treated as measured zero motion.
This is a 2D approximation, not segmentation or an occlusion solver.
"""
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from .ipd_surface import propagate
from .ipd_deformation_guard import limit_component
from .ipd_stabilizer import DisparityStabilizer
from .ipd_local_stabilizer import LocalResidualStabilizer
from .ipd_accel import Acceleration, pixel_grid, grid_warp
import torch
import torch.nn.functional as F
from .ipd_width_coherence import detect_lines, low_composed, width_constraints, stabilize_weights
from .ipd_parallel import ParallelCorrespondence


def redistribute(field, known, gray, depth, depth_valid, sx, sy, detector=None, lines=None, acceleration=None):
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
    for j in order:
        length=float(lengths[j]);min_len=max(16.,min(w,h)*.045)
        if length<min_len:break
        x0,y0,x1,y1=map(float,lines[j]);ux=(x1-x0)/length;uy=(y1-y0)/length
        radius=4.5 # analysis pixels, roughly 9 at 1080p
        a=max(0,int(np.floor(min(x0,x1)-radius-1)));b=min(w,int(np.ceil(max(x0,x1)+radius+1))+1)
        c=max(0,int(np.floor(min(y0,y1)-radius-1)));d=min(h,int(np.ceil(max(y0,y1)+radius+1))+1)
        if b<=a or d<=c:continue
        yy,xx=np.ogrid[c:d,a:b];dx=xx-x0;dy=yy-y0
        t=dx*ux+dy*uy;normal=-dx*uy+dy*ux
        corridor=(t>=0)&(t<=length)&(np.abs(normal)<=radius)
        core=corridor&(np.abs(normal)<=2.5)
        loc=f[c:d,a:b];kn=known[c:d,a:b];act=active[c:d,a:b]&core
        n=int(act.sum());nknown=int((kn&core).sum())
        if n<max(8,int(length*.14)) or n/max(1,nknown)<.14:continue
        ts=t[act]
        if np.ptp(ts)<max(6.,.12*length):continue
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
        ld=depth[c:d,a:b];lv=dv[c:d,a:b];z=ld[act&lv]
        gate=np.ones(loc.shape,bool)
        if len(z)>=8:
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
            else:err=np.abs(ld-zm);tol=max(2.5,min(5.,2.5+spread))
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
        confidence=min(1.,n/max(1.,length*.30))*min(1.,np.ptp(ts)/max(1.,length*.22))
        ww=(taper*confidence*corridor*gate*(~contrary)).astype(np.float32)
        if not np.any(ww>.1):continue
        acc[c:d,a:b]+=ww*target;weight[c:d,a:b]+=ww;sq[c:d,a:b]+=ww*target*target;accepted+=1
    mean=acc/np.maximum(weight,1e-6);var=np.maximum(0,sq/np.maximum(weight,1e-6)-mean*mean)
    blend=np.clip(weight,0,1)*np.clip(1-var/.8,0,1)
    proposed=base+(mean-base)*blend
    # Loose bound on added displacement slopes only. Unlike the old guard,
    # it can increase a missing correction and doesn't shrink Hybrid80 itself.
    extra=np.clip(proposed-f,-6.,6.).astype(np.float32)
    extra=acceleration.limit(extra,.65,sx,sy) if acceleration is not None else limit_component(extra,.65,sx,sy)
    out=np.clip(f+extra,-6.,6.).astype(np.float32)
    dif=np.abs(out-f);neighbor=max(float(np.max(np.abs(np.diff(extra,axis=k))))/spacing for k,spacing in ((0,sy),(1,sx)) if f.shape[k]>1)
    return out,dict(seconds=time.perf_counter()-start,lines_detected=int(len(lines)),lines_accepted=accepted,
        extended_fraction=float(((~known)&(np.abs(out)>.12)).mean()),changed_fraction=float((dif>.05).mean()),
        mean_abs_ratio=float(np.abs(out).sum()/max(1e-6,np.abs(f).sum())),max_added_px=float(dif.max()),max_added_neighbor_delta_px=neighbor)


class RedistributionComparison:
    suffixes=('hybrid80','redistribute80','coherent80')
    history_weights=(.8,.8,.8)
    def __init__(self,w,h,size,parallel=True,device="cuda"):
        self.w,self.h,self.size=w,h,size;self.accel=Acceleration(device)
        self.detectors=[cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD) for _ in range(2)]
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='sharp-ipd') if parallel else None
        self.reset()
    def close(self):
        if self.pool is not None:self.pool.shutdown(wait=True);self.pool=None
    def reset(self):
        self.disp=DisparityStabilizer(self.w,self.h,self.size);self.disp.strengths=(.8,);self.disp.capture_redistribution=True
        self.local=LocalResidualStabilizer(self.w,self.h);self.local.capture_redistribution=True
        self.parallel_flows=[]
        if self.pool is not None:
            for est in (self.disp,self.local):
                worker=ParallelCorrespondence(est,self.pool);est.correspondence=worker;self.parallel_flows.append(worker)
        self.previous=[None,None];self.proposal_mode='calibrating' if self.pool is not None else 'serial';self.proposal_samples=[];self.proposal_errors=[]
    def _lines(self,i,g):
        return detect_lines(g,self.detectors[i])
    def _proposal(self,i):
        f,known,g,z,zv=self.disp.redistribution_fields[i];sx=self.disp.scale;sy=self.h/self.disp.ah
        t=time.perf_counter()
        if not np.any(known & (np.abs(f)>.12)):
            new,s=redistribute(f,known,g,z,zv,sx,sy,lines=np.empty((0,4),np.float32))
            return new,s,None,dict(pairs_detected=0,pairs_accepted=0,paired_fraction=0.,seconds=0.),None
        lines=self._lines(i,g)
        line_seconds=time.perf_counter()-t
        if getattr(self,"packed_proposals",False):
            from .ipd_packed_proposals import redistribute_packed,width_constraints_packed
            redistribute_fn,width_fn=redistribute_packed,width_constraints_packed
        else:redistribute_fn,width_fn=redistribute,width_constraints
        if getattr(self,'tensor_proposals',False) and self.accel.device=='cuda':
            from .ipd_tensor_proposals import redistribute_tensor,width_tensor
            def tensor_red(*args,**kwargs):
                try:return redistribute_tensor(*args,**kwargs)
                except Exception as exc:
                    self.accel.failed(exc);return redistribute_packed(*args,**kwargs)
            def tensor_width(*args,**kwargs):
                if self.accel.device=='cuda':
                    try:return width_tensor(*args,**kwargs,device=self.accel.device)
                    except Exception as exc:self.accel.failed(exc)
                return width_constraints_packed(*args,**kwargs)
            redistribute_fn,width_fn=tensor_red,tensor_width
        acceleration=getattr(self,"proposal_acceleration",None)
        if getattr(self,"eye_accelerators",None) is not None:acceleration=self.eye_accelerators[i]
        before=dict(acceleration.seconds) if acceleration is not None else {}
        new,s=redistribute_fn(f,known,g,z,zv,sx,sy,lines=lines,acceleration=acceleration)
        s["line_detection_seconds"]=line_seconds
        for k in ("surface","guard_analysis"):
            s[k+"_seconds"]=acceleration.seconds.get(k,0.)-before.get(k,0.) if acceleration is not None else 0.
        s['line_detection_and_propagation_seconds']=time.perf_counter()-t
        r=self.local.redistribution_fields[i]
        if not np.any(np.abs(f)>.12):
            return new,s,None,dict(pairs_detected=0,pairs_accepted=0,paired_fraction=0.,seconds=0.),None
        total=low_composed(f,new,r,self.w,self.h)
        target,weight,ws=width_fn(total,f,known,g,z,zv,lines,sx,sy,batched=getattr(self,"batched_pairs",False))
        prev=self.previous[i];flow,valid=self.local.redistribution_temporal[i]
        if prev is not None and np.any(weight>.12) and np.any(prev[0]>.12):
            weight=stabilize_weights(weight,target,prev[:2],flow,valid,f,prev[2],sx,sy)
        ws['total_width_seconds']=time.perf_counter()-t-s['line_detection_and_propagation_seconds']
        return new,s,(target,weight),ws,(weight,target,f)
    def _proposals(self):
        def serial():return [self._proposal(0),self._proposal(1)]
        def parallel():
            future=self.pool.submit(self._proposal,1)
            try:a=self._proposal(0)
            finally:b=future.result()
            return [a,b]
        if self.proposal_mode=='calibrating':
            t=time.perf_counter();a=serial();s=time.perf_counter()-t
            t=time.perf_counter()
            try:b=parallel()
            except Exception as exc:
                self.proposal_errors.append(str(exc));self.proposal_mode='serial_parallel_error';return a,time.perf_counter()-t
            p=time.perf_counter()-t
            equal=all(np.array_equal(x[0],y[0]) and ((x[2] is None and y[2] is None) or (x[2] is not None and y[2] is not None and all(np.array_equal(m,n) for m,n in zip(x[2],y[2])))) for x,y in zip(a,b))
            self.proposal_samples.append(dict(serial=s,parallel=p,exact=equal))
            if not equal:self.proposal_mode='serial_parity_failed'
            elif len(self.proposal_samples)>=3:
                self.proposal_mode='parallel' if sum(v['parallel'] for v in self.proposal_samples)<.95*sum(v['serial'] for v in self.proposal_samples) else 'serial'
            return a,p
        if self.proposal_mode=='parallel':
            try:return parallel(),0.
            except Exception as exc:
                self.proposal_errors.append(str(exc));self.proposal_mode='serial_parallel_error'
        return serial(),0.
    def apply(self,source,center,raw,shift_px=0.,shot_start=False):
        start=time.perf_counter();flow_extra_before=sum(x.calibration_extra_seconds for x in self.parallel_flows);a=time.perf_counter();mid,dd=self.disp.apply(source,center,raw);dt=time.perf_counter()-a
        a=time.perf_counter();hybrid,rr=self.local.apply(source,center,mid[.8]);rt=time.perf_counter()-a;ref=time.perf_counter()-start
        if shot_start or dd['reset'] or rr['reset']:self.previous=[None,None]
        red=[];coherent=[];stats=[];width_stats=[];prop_time=0.;red_comp=0.;coh_comp=0.;calibration=0.
        if not self.disp.redistribution_fields:
            self.previous=[None,None]
            red=[hybrid[:,:self.w],hybrid[:,self.w:]];coherent=list(red)
            stats=[dict(lines_accepted=0,changed_fraction=0.,seconds=0.) for _ in range(2)]
            width_stats=[dict(pairs_detected=0,pairs_accepted=0,paired_fraction=0.,seconds=0.) for _ in range(2)]
        else:
            a=time.perf_counter();props,calibration=self._proposals();prop_time=time.perf_counter()-a
            for i,(new,s,pair,ws,history) in enumerate(props):
                eye=raw[:,i*self.w:(i+1)*self.w];f=self.disp.redistribution_fields[i][0];r=self.local.redistribution_fields[i]
                stats.append(s);width_stats.append(ws);self.previous[i]=history
                a=time.perf_counter()
                baseline=hybrid[:,i*self.w:(i+1)*self.w] if s['changed_fraction']==0. else self.compose(eye,f,new,r)
                red.append(baseline);red_comp+=time.perf_counter()-a
                a=time.perf_counter()
                coherent.append(self.compose(eye,f,new,r,pair) if pair is not None and np.any(pair[1]>.01) else baseline)
                coh_comp+=time.perf_counter()-a
        # Report measured shared stages separately; candidate standalone is an
        # estimate excluding the extra comparison RGB warp and calibration.
        # Width proposal work is included in redistribution timing conservatively.
        proposal_effective=max(0.,prop_time-calibration)
        red_cost=ref+proposal_effective+red_comp;coh_cost=ref+proposal_effective+coh_comp
        base=dict(disparity=dd,local_residual=rr,seconds=ref,disparity_seconds=dt,residual_seconds=rt,estimated_standalone_seconds=ref,shared_flow_seconds_saved=0.,stage_seconds={})
        red_info=dict(**{**base,'seconds':red_cost,'estimated_standalone_seconds':red_cost,'stage_seconds':{'shared_cpu_proposals':proposal_effective,'composition':red_comp}},redistribution=stats,incremental_seconds=proposal_effective+red_comp)
        coh_info=dict(**{**base,'seconds':coh_cost,'estimated_standalone_seconds':coh_cost,'stage_seconds':{'shared_cpu_proposals':proposal_effective,'composition':coh_comp}},redistribution=stats,width_coherence=width_stats,incremental_seconds=proposal_effective+coh_comp)
        flow_calibration=max(0.,sum(x.calibration_extra_seconds for x in self.parallel_flows)-flow_extra_before)
        return [hybrid,np.concatenate(red,axis=1),np.concatenate(coherent,axis=1)],dict(hybrid80=base,redistribute80=red_info,coherent80=coh_info,shift_px=0.,shot_start=bool(shot_start),shift_seconds=0.,comparison_wall_seconds=time.perf_counter()-start,proposal_calibration_seconds=calibration,flow_calibration_seconds=flow_calibration)
    def compose(self,eye,old_field,new_field,residual,pair=None):
        if self.accel.device=='cuda':
            try:
                h,w=self.h,self.w;key=(h,w)
                if key not in self.accel.grid:self.accel.grid[key]=pixel_grid(h,w,self.accel.device)
                x,y=self.accel.grid[key]
                disp=F.interpolate(self.accel.tensor(np.stack((old_field,new_field)))[None],size=(h,w),mode='bilinear',align_corners=False)[0]
                fade=(torch.minimum(x,w-1-x)/10.).clamp(0,1)
                old,dx=(disp*fade).unbind(0);delta=dx-old
                r=F.interpolate(self.accel.tensor(residual).permute(2,0,1)[None],size=(h,w),mode='bilinear',align_corners=False)
                fade_local=(torch.minimum(torch.minimum(x,w-1-x),torch.minimum(y,h-1-y))/8.).clamp(0,1)
                r=r*fade_local
                tx=(x-delta).clamp(0,w-1);rx,ry=grid_warp(r,tx,y)[0].unbind(0)
                qx=(x-rx).clamp(0,w-1);qy=(y-ry).clamp(0,h-1)
                qx=(qx-grid_warp(dx[None,None],qx,qy)[0,0]).clamp(0,w-1)
                if pair is not None:
                    target,weight=pair
                    t=F.interpolate(self.accel.tensor(target).permute(2,0,1)[None],size=(h,w),mode='bilinear',align_corners=False)[0]
                    b=F.interpolate(self.accel.tensor(weight)[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0]*fade_local
                    # Keep both sides of a paired structure under the same
                    # composed translation, with a soft exterior transition.
                    qx=(qx*(1-b)+(x-t[0])*b).clamp(0,w-1)
                    qy=(qy*(1-b)+(y-t[1])*b).clamp(0,h-1)
                return grid_warp(self.accel.tensor(eye).permute(2,0,1)[None],qx,qy,quantized=True)[0].permute(1,2,0).add(.5).floor().clamp(0,255).to(torch.uint8).contiguous().cpu().numpy()
            except Exception as exc:self.accel.failed(exc)
        dx=cv2.resize(new_field,(self.w,self.h))*self.disp.edge_fade
        old=cv2.resize(old_field,(self.w,self.h))*self.disp.edge_fade
        delta=dx-old
        rx=cv2.resize(residual[...,0],(self.w,self.h))*self.local.local_fade
        ry=cv2.resize(residual[...,1],(self.w,self.h))*self.local.local_fade
        x,y=self.disp.full_x,self.disp.full_y
        tx=np.clip(x-delta,0,self.w-1)
        rx=cv2.remap(rx,tx,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        ry=cv2.remap(ry,tx,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        qx=np.clip(x-rx,0,self.w-1);qy=np.clip(y-ry,0,self.h-1)
        qx=np.clip(qx-cv2.remap(dx,qx,qy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),0,self.w-1)
        if pair is not None:
            target,weight=pair
            t=cv2.resize(target,(self.w,self.h));b=cv2.resize(weight,(self.w,self.h))*self.local.local_fade
            qx=np.clip(qx*(1-b)+(x-t[...,0])*b,0,self.w-1)
            qy=np.clip(qy*(1-b)+(y-t[...,1])*b,0,self.h-1)
        return cv2.remap(eye,qx,qy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    def report(self):
        return dict(cuda_probe=self.accel.report(),parallelization=dict(flow=[x.report() for x in self.parallel_flows],cpu_proposals_mode=self.proposal_mode,cpu_proposals_errors=self.proposal_errors,cpu_proposals_calibration=self.proposal_samples,opencv_threads=cv2.getNumThreads()),branches={k:dict(strength=.8,actual_device='cpu',composition_device=self.accel.device if k!='hybrid80' else 'cpu',disparity_size=list(self.size),residual_size=[self.local.aw,self.local.ah],original_hybrid_history=True,redistribution=k!='hybrid80',paired_width=k=='coherent80') for k in self.suffixes})


def rank(report,target,suffixes):
    """All variants always encoded; comparisons are against the same run."""
    ret=report['disparity_retention']; rows=[]
    for suffix in suffixes:
        n=target+'_'+suffix
        v=report['variants'][n]['both_eyes']['static_common'];t=report['trajectory_metrics']['variants'][n]
        depth=ret['frame_disparity_contrast']['variants'][n]['median_frame_spread_ratio']
        vertical=ret['vertical_alignment']['variants'][n]['change_from_raw_px']['p95_px']
        sharp=report['optimization']['sharpness_ratio'].get(n)
        flags=[]
        if depth is None or not .99<=depth<=1.01:flags.append('relative_depth_outside_1_percent')
        if vertical is None or vertical>.25:flags.append('vertical_disparity')
        if sharp is None or sharp<.95:flags.append('sharpness_proxy')
        samples=[r[suffix].get('incremental_seconds',0.) for r in report['stabilization']['per_frame']]
        rows.append(dict(variant=n,static=v['p95_px'],moving=t['moving_acceleration_residual_px']['p95_px'],depth=depth,vertical=vertical,coverage=t['match_coverage'],sharpness_ratio=sharp,direct_branch_seconds=report['stabilization']['mean_branch_seconds'][suffix],incremental_redistribution_seconds=float(np.mean(samples)),passes_numeric_gate=not flags,flags=flags))
    return dict(rows=rows,shortlist=[r['variant'] for r in rows],note='All encoded regardless of metrics. Inspect rail shape and motion directly; no structural integrity guarantee.')
