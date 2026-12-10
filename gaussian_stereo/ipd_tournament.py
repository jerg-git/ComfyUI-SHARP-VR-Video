"""Private v0.3.26 compute tournament; production pipeline untouched."""
import time
import cv2
import numpy as np
from .ipd_redistribute import RedistributionComparison,rank as base_rank
from .ipd_local_stabilizer import LocalResidualStabilizer
from .ipd_shared import transport

class FastCoherence(RedistributionComparison):
    def __init__(self,w,h,size,mode='balanced',device='cuda'):
        self.mode=mode
        super().__init__(w,h,size,parallel=False,device=device)
        self.proposal_acceleration=self.accel
        self.batched_pairs=True
        self.local=LocalResidualStabilizer(w,h,analysis_width=size[0] if mode in ('shared','packed','source','tensor') else min(w,1440 if mode=='full' else 1152))
        self.local.capture_redistribution=True
        self.local.capture_only=mode!='full'
        self.disp.capture_shared=mode in ('shared','packed','source','tensor')
        self.packed_proposals=mode in ('packed','source','tensor')
        self.disp.proxy_only=self.packed_proposals
        self.tensor_proposals=mode=='tensor'
        self.precomputer=None
        if self.tensor_proposals:
            from .ipd_precompute import StereoPrecompute
            self.precomputer=StereoPrecompute(w,size,gpu=True)

    def single(self,source,center,raw,shot_start=False,precomputed=None,source_gray=None):
        start=time.perf_counter()
        if shot_start:
            # Preserve the original history policy; reset only paired confidence.
            self.previous=[None,None]
        a=time.perf_counter()
        if self.mode=='source':center=source
        if self.packed_proposals:
            if precomputed is None and self.precomputer is not None:
                precomputed=self.precomputer(source,center,raw)
            if precomputed is None:
                src=self.disp.gray(source) if source_gray is None else source_gray;c=src if self.mode=='source' else self.disp.gray(center[:,:self.w]);rawgray=[self.disp.gray(raw[:,i*self.w:(i+1)*self.w]) for i in range(2)]
                stereo=None
            else:(src,c,rawgray),stereo=precomputed
            mid,dd=self.disp.apply(source,center,raw,prepared=(src,c,rawgray),precomputed_stereo=stereo)
        else:mid,dd=self.disp.apply(source,center,raw)
        dt=time.perf_counter()-a
        a=time.perf_counter()
        if getattr(self,'skip_residual',False):
            _,rr=self.local.apply(source,center,mid[.8])
        elif self.mode in ('shared','packed','source','tensor'):
            if not self.packed_proposals:
                c=self.local.gray(center[:,:self.w]);src=self.local.gray(source)
            eyes=rawgray if self.packed_proposals else [self.local.gray(mid[.8][:,i*self.w:(i+1)*self.w]) for i in range(2)]
            if self.disp.redistribution_fields and self.disp.shared_stereo is not None:
                rawgray=[v[2] for v in self.disp.redistribution_fields]
                fields=[v[0] for v in self.disp.redistribution_fields]
                proxies,matches=transport(self.disp,c,rawgray,fields,self.disp.shared_stereo,fade=self.packed_proposals)
                if self.packed_proposals:eyes=proxies
            else:matches=None
            _,rr=self.local.apply(source,center,mid[.8],prepared=(src,c,eyes),shared_motion=self.disp.shared_motion,shared_stereo=matches)
        else:hybrid,rr=self.local.apply(source,center,mid[.8])
        rt=time.perf_counter()-a
        if dd['reset'] or rr['reset']:self.previous=[None,None]
        a=time.perf_counter();out=[];stats=[];width=[];compose=0.
        if not self.disp.redistribution_fields:
            # Residual can still be nonzero when disparity delta is zero.
            for i in range(2):
                f=np.zeros((self.disp.ah,self.disp.aw),np.float32)
                out.append(hybrid[:,i*self.w:(i+1)*self.w] if self.mode=='full' else self.compose(raw[:,i*self.w:(i+1)*self.w],f,f,self.local.redistribution_fields[i]))
            self.previous=[None,None]
        else:
            # Each eye has its own detector and, in CPU-parallel mode, its own
            # accelerator/counters. Temporal state is read-only until both finish.
            proposals=None
            if getattr(self,'eye_pool',None) is not None and not getattr(self,'serial_eyes',False):
                future=self.eye_pool.submit(self._proposal,1)
                try:left=self._proposal(0)
                finally:right=future.result()
                proposals=(left,right)
            elif getattr(self,'eye_pool',None) is not None:
                # Same per-eye accelerators, same history and proposal/compose order.
                proposals=(self._proposal(0),self._proposal(1))
            for i in range(2):
                f=self.disp.redistribution_fields[i][0];r=self.local.redistribution_fields[i]
                new,s,pair,ws,hist=proposals[i] if proposals is not None else self._proposal(i);self.previous[i]=hist;stats.append(s);width.append(ws)
                t=time.perf_counter()
                has_pair=pair is not None and np.any(pair[1]>.01)
                if self.mode=='full' and not has_pair and s['changed_fraction']==0.:
                    out.append(hybrid[:,i*self.w:(i+1)*self.w])
                else:out.append(self.compose(raw[:,i*self.w:(i+1)*self.w],f,new,r,pair if has_pair else None))
                compose+=time.perf_counter()-t
        elapsed=time.perf_counter()-start;proposal=max(0.,time.perf_counter()-a-compose)
        # Per-eye work sums can exceed proposal wall time when eyes overlap.
        detail={k:sum(float(s.get(k,0.)) for s in stats) for k in ('line_detection_seconds','surface_seconds','guard_analysis_seconds','line_detection_and_propagation_seconds')}
        detail['width_work_seconds']=sum(float(s.get('total_width_seconds',0.)) for s in width)
        return np.concatenate(out,axis=1),dict(seconds=elapsed,estimated_standalone_seconds=elapsed,disparity_seconds=dt,residual_seconds=rt,stage_seconds={'proposal_and_other':proposal,'composition':compose,**detail},redistribution=stats,width_coherence=width,local_residual=rr,disparity=dd,incremental_seconds=proposal+compose)

class Tournament:
    suffixes=('coherent80','shared_coherent80','packed_coherent80','tensor_coherent80')
    history_weights=(.8,.8,.8,.8)
    def __init__(self,w,h,size):
        self.w,self.h,self.size=w,h,size
        self.ref=RedistributionComparison(w,h,size)
        self.shared=FastCoherence(w,h,size,'shared')
        self.packed=FastCoherence(w,h,size,'packed')
        self.tensor=FastCoherence(w,h,size,'tensor')
    def close(self):
        for c in (self.ref,self.shared,self.packed,self.tensor):c.close()
    def apply(self,source,center,raw,shift_px=0.,shot_start=False):
        t=time.perf_counter();vs,d=self.ref.apply(source,center,raw,0.,shot_start)
        f,df=self.shared.single(source,center,raw,shot_start)
        a,da=self.packed.single(source,center,raw,shot_start);b,db=self.tensor.single(source,center,raw,shot_start)
        return [vs[2],f,a,b],dict(coherent80=d['coherent80'],shared_coherent80=df,packed_coherent80=da,tensor_coherent80=db,comparison_wall_seconds=time.perf_counter()-t,shift_seconds=0.,proposal_calibration_seconds=d.get('proposal_calibration_seconds',0.),flow_calibration_seconds=d.get('flow_calibration_seconds',0.))
    def report(self):
        return dict(reference=self.ref.report(),candidates={n:dict(residual_size=[c.local.aw,c.local.ah],cuda=c.accel.report(),shared_correspondence=True,packed_proposals=c.packed_proposals,source_proxy=False,tensor_proposals=c.tensor_proposals,batched_stereo_masks_cuda=(c.precomputer.gpu if c.precomputer else False),precompute_errors=(c.precomputer.errors if c.precomputer else [])) for n,c in [('shared_coherent80',self.shared),('packed_coherent80',self.packed),('tensor_coherent80',self.tensor)]},note='Tensor candidate batches robust line and width fitting on CUDA; CPU LSD and strip indexing retained. No new model.')


def rank(report,target,suffixes):
    r=base_rank(report,target,suffixes);rows=r['rows'];ref=rows[0];raw=report['variants'][target]['both_eyes']['static_common']['p95_px'];moving=report['trajectory_metrics']['variants'][target]['moving_acceleration_residual_px']['p95_px']
    for row in rows:
        regress=[]
        for key,base in [('static',raw),('moving',moving)]:
            if base is None or row[key] is None or ref[key] is None:regress.append(key+'_unmeasured')
            elif row[key]>ref[key]+.05*max(0.,base-ref[key])+.015:regress.append(key+'_improvement_loss')
        for key,tol,lower in [('vertical',.025,True),('sharpness_ratio',.01,False),('coverage',.03,False)]:
            v=row.get(key);v0=ref.get(key)
            if v is None or v0 is None or (v>v0+tol if lower else v<v0-tol):regress.append(key+'_regression')
        if row['depth'] is None or not .99<=row['depth']<=1.01:regress.append('depth')
        if row['variant'].endswith('_tensor_coherent80'):
            cfg=report['optimization']['candidates']['tensor_coherent80']
            if cfg['cuda']['actual_device']!='cuda' or not cfg['batched_stereo_masks_cuda']:regress.append('tensor_backend_fell_back')
        row['relative_gate_flags']=regress;row['relative_gate_pass']=not regress
    candidates=rows[1:];passing=[x for x in candidates if x['relative_gate_pass']]
    fastest=min(candidates,key=lambda x:x['direct_branch_seconds']);winner=min(passing,key=lambda x:x['direct_branch_seconds']) if passing else ref
    source=next((x for x in passing if x['variant'].endswith('_tensor_coherent80')),None)
    second=source if source is not None and source is not winner else fastest
    r.update(shortlist=list(dict.fromkeys([ref['variant'],winner['variant'],second['variant']])),relative_winner=winner['variant'],fastest=fastest['variant'],passing_candidates=[x['variant'] for x in passing],note='Relative quality gate retains 95% of measured improvement (with 0.015 px tolerance), depth within 1%, vertical/sharpness/coverage no material regression. Absolute warnings remain. Visual inspection required.')
    return r
