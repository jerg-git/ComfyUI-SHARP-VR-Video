"""Private v0.3.27 Pareto experiment. No production node changes.
Keep ordered temporal estimates; avoid carrying old displacement/width targets.
"""
import time
import os
import cv2
import numpy as np
from .ipd_tournament import FastCoherence
from .ipd_redistribute import rank as base_rank
from .ipd_width_coherence import detect_lines
from .ipd_stabilizer import sample
from .ipd_global import shift_eyes


def transport_lines(previous, current, lines):
    """Track three points per line; require reciprocal LK and current edge support.
    No temporal target or width reuse; uncertain structures cause fresh detection.
    """
    if not len(lines):return np.empty((0,4),np.float32)
    lines=np.asarray(lines,np.float32).reshape(-1,4)
    p,q=lines[:,:2],lines[:,2:];pts=np.stack((p*.9+q*.1,(p+q)*.5,p*.1+q*.9),1)
    a=pts.reshape(-1,1,2).astype(np.float32)
    opts=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,15,.03))
    b,s,_=cv2.calcOpticalFlowPyrLK(previous,current,a,None,**opts)
    if b is None:return np.empty((0,4),np.float32)
    c,t,_=cv2.calcOpticalFlowPyrLK(current,previous,b,None,**opts)
    if c is None:return np.empty((0,4),np.float32)
    valid=(s.ravel()>0)&(t.ravel()>0)&np.isfinite(b.reshape(-1,2)).all(1)&(np.linalg.norm((a-c).reshape(-1,2),axis=1)<.8)
    b=b.reshape(-1,3,2);ok=valid.reshape(-1,3).all(1)
    b=b[ok];old=lines[ok]
    if not len(b):return np.empty((0,4),np.float32)
    d=b[:,2]-b[:,0];length=np.linalg.norm(d,axis=1);old_length=np.linalg.norm(old[:,2:]-old[:,:2],axis=1)
    linear=np.linalg.norm(b[:,1]-(b[:,0]+b[:,2])*.5,axis=1)<1.2
    good=linear&(length>12)&(length/np.maximum(old_length*.8,1)>.7)&(length/np.maximum(old_length*.8,1)<1.4)
    b=b[good];d=d[good];length=length[good]
    if not len(b):return np.empty((0,4),np.float32)
    p=b[:,0]-d*.125;q=b[:,2]+d*.125;n=np.stack((-d[:,1],d[:,0]),1)/length[:,None]
    xy=p[:,None]+(q-p)[:,None]*np.linspace(.1,.9,9,dtype=np.float32)[None,:,None]
    aa=xy+n[:,None]*1.5;bb=xy-n[:,None]*1.5
    diff=sample(current,aa[...,0],aa[...,1]).astype(np.float32)-sample(current,bb[...,0],bb[...,1]).astype(np.float32)
    med=np.median(diff,axis=1);h,w=current.shape
    good=(np.abs(med)>=8)&(np.mean(diff*np.sign(med[:,None])>4,axis=1)>=.65)&(p[:,0]>=2)&(p[:,0]<w-2)&(q[:,0]>=2)&(q[:,0]<w-2)&(p[:,1]>=2)&(p[:,1]<h-2)&(q[:,1]>=2)&(q[:,1]<h-2)
    return np.concatenate((p[good],q[good]),axis=1).astype(np.float32)


class LiteCoherence(FastCoherence):
    def __init__(self,w,h,size,kind,exact_size=False,device="cuda"):
        self.kind=kind
        aw=size[0] if exact_size else min(size[0],480 if kind=='disparity_lite' else 640)
        size=(aw,max(32,round(h*aw/w)))
        super().__init__(w,h,size,'packed',device=device)
        self.lines_state=[None,None];self.low_activity=[0,0];self.actions=['none','none'];self.frame_no=0
        self.local.skip_empty_static=kind=='adaptive_lite'
        if kind=='disparity_lite':
            # Keep the parent composition and structural constraints but replace
            # independent monocular temporal motion estimation with zero residual.
            self.skip_residual=True
            self.local.apply=self._zero_residual
    def _zero_residual(self,source,center,mid,**kw):
        shape=(self.disp.ah,self.disp.aw,2)
        self.local.redistribution_fields=[np.zeros(shape,np.float32) for _ in range(2)]
        self.local.redistribution_temporal=[(None,None),(None,None)]
        # No historical paired confidence is used without eye-specific tracking.
        self.previous=[None,None]
        return mid,dict(reset=False,eyes=[],disabled=True)
    def _lines(self,i,g):
        if self.kind!='adaptive_lite':return detect_lines(g,self.detectors[i])
        prev=self.lines_state[i]
        if prev is not None and prev[2]<2 and len(prev[1])>=4:
            lines=transport_lines(prev[0],g,prev[1])
            if len(lines)>=max(4,.75*len(prev[1])):
                self.lines_state[i]=(g.copy(),lines,prev[2]+1);self.actions[i]='tracked';return lines
        lines=detect_lines(g,self.detectors[i]);length=np.linalg.norm(lines[:,2:]-lines[:,:2],axis=1)
        order=np.argsort(-length)[:256];lines=lines[order[length[order]>=max(16.,min(g.shape)*.045)]]
        self.lines_state[i]=(g.copy(),lines,0);self.actions[i]='detected';return lines
    def _proposal(self,i):
        f,known,g,z,zv=self.disp.redistribution_fields[i]
        if self.kind=='adaptive_lite':
            # Only skip expensive proposals when *all* corrections are tiny.
            # Hysteresis avoids oscillation; raw temporal estimates always update.
            r=self.local.redistribution_fields[i];m=float(np.max(np.abs(f)))+float(np.max(np.linalg.norm(r,axis=-1)))
            self.low_activity[i]=self.low_activity[i]+1 if m<.16 else 0
            if self.low_activity[i]>=2:
                self.lines_state[i]=None;self.actions[i]='tiny_bypass'
                return f,dict(changed_fraction=0.,lines_accepted=0,seconds=0.),None,dict(pairs_accepted=0,paired_fraction=0.,seconds=0.),None
        return super()._proposal(i)
    def single(self,source,center,raw,shot_start=False,precomputed=None):
        source_gray=self.disp.gray(source) if os.environ.get('SHARP_VR_STAB_LEGACY','0')!='1' else None
        if shot_start or (self.disp.prev_source is not None and cv2.absdiff(self.disp.gray(source) if source_gray is None else source_gray,self.disp.prev_source).mean()>45):
            self.lines_state=[None,None];self.low_activity=[0,0]
        self.actions=['none','none']
        out,d=super().single(source,center,raw,shot_start,precomputed=None,source_gray=source_gray)
        if d['disparity']['reset'] and self.kind=='adaptive_lite':self.lines_state=[None,None];self.low_activity=[0,0]
        d['structure_actions']=list(self.actions);d['independent_residual']=self.kind!='disparity_lite';d['analysis_size']=list(self.size)
        return out,d


def make_candidate(w,h,size,kind):
    if kind in ('coherent_lite','disparity_lite','adaptive_lite'):return LiteCoherence(w,h,size,kind)
    return FastCoherence(w,h,size,kind)


class Tournament:
    suffixes=('packed_coherent80','coherent_lite','disparity_lite','adaptive_lite','global_only')
    history_weights=(.8,.8,.8,.8,0.)
    modes=('packed','coherent_lite','disparity_lite','adaptive_lite','global_only')
    def __init__(self,w,h,size):
        self.w,self.h,self.size=w,h,size
        self.local_candidates={k:make_candidate(w,h,size,k) for k in self.modes[:-1]}
    def close(self):
        for c in self.local_candidates.values():c.close()
    def apply(self,source,center,raw,shift_px=0.,shot_start=False):
        start=time.perf_counter();vs=[];diags={}
        for suffix,(kind,c) in zip(self.suffixes,self.local_candidates.items()):
            v,d=c.single(source,center,raw,shot_start);vs.append(v);diags[suffix]=d
        t=time.perf_counter();vs.append(shift_eyes(raw,self.w,shift_px));dt=time.perf_counter()-t
        diags['global_only']=dict(seconds=dt,estimated_standalone_seconds=dt,disparity_seconds=0.,residual_seconds=0.,stage_seconds={'rigid_translation':dt},incremental_seconds=dt,shift_px=float(shift_px))
        return vs,dict(**diags,comparison_wall_seconds=time.perf_counter()-start,shift_seconds=0.,proposal_calibration_seconds=0.,flow_calibration_seconds=0.)
    def report(self):
        return dict(reference='PackedCoherent80; compare historical Coherent80 separately',candidates={k:dict(analysis_size=list(c.size),residual_size=[c.local.aw,c.local.ah],cuda=c.accel.report(),independent_residual=k!='disparity_lite',adaptive_structure=k=='adaptive_lite') for k,c in self.local_candidates.items()},note='GlobalOnly is separate offline rigid translation. No local candidate uses it.')


def rank(report,target,suffixes):
    r=base_rank(report,target,suffixes);rows=r['rows'];ref=rows[0]
    raw=report['variants'][target]['both_eyes']['static_common']['p95_px'];moving=report['trajectory_metrics']['variants'][target]['moving_acceleration_residual_px']['p95_px']
    for row in rows:
        flags=[];ret={}
        for key,b in [('static',raw),('moving',moving)]:
            v=row[key];v0=ref[key]
            if b is None or v is None or v0 is None:flags.append(key+'_unmeasured');ret[key]=None
            elif b>v0+.015:
                ret[key]=float((b-v)/(b-v0))
                if v>v0+.20*(b-v0)+.015:flags.append(key+'_benefit_below_80_percent')
            else:
                ret[key]=None
                if v>max(b,v0)+.03:flags.append(key+'_regression')
        for key,tol,lower in [('vertical',.025,True),('sharpness_ratio',.01,False),('coverage',.03,False)]:
            v=row.get(key);v0=ref.get(key)
            if v is None or v0 is None or (v>v0+tol if lower else v<v0-tol):flags.append(key+'_regression')
        if row['depth'] is None or not .99<=row['depth']<=1.01:flags.append('depth')
        row.update(benefit_retention=ret,relative_gate_flags=flags,relative_gate_pass=not flags,cost_fraction=float(row['direct_branch_seconds']/max(ref['direct_branch_seconds'],1e-9)))
        if row['variant'].endswith('_global_only'):
            row['global_fit_amortized_seconds']=report['optimization']['direct_timing']['global_only']['global_fit_amortized_seconds']
            row['direct_branch_seconds']+=row['global_fit_amortized_seconds'];row['cost_fraction']=row['direct_branch_seconds']/max(ref['direct_branch_seconds'],1e-9)
    candidates=rows[1:-1];passing=[x for x in candidates if x['relative_gate_pass']];fastest=min(candidates,key=lambda x:x['direct_branch_seconds']);winner=min(passing,key=lambda x:x['direct_branch_seconds']) if passing else ref
    preview=winner if winner is not ref else fastest
    r.update(shortlist=list(dict.fromkeys([ref['variant'],preview['variant'],rows[-1]['variant']])),relative_winner=winner['variant'],fastest=fastest['variant'],passing_candidates=[x['variant'] for x in passing],note='80% raw-to-Packed benefit target, 0.015 px slack; absolute depth +/-1%, relative vertical/sharpness/coverage. GlobalOnly always previewed separately (offline plan cost included); not eligible for live local scheduler. Visual gate remains essential.')
    return r
