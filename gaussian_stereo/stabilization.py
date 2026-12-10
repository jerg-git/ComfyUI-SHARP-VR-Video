"""Production adapter for the validated v0.3.31 DisparityLite pipeline.
No global anchor, geometry editing, frame lookahead, or new model.
"""
import io
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def eligible(stereo):
    return (stereo.get('mode') == 'fixed' and stereo.get('projection') == 'Parallel off-axis'
            and stereo.get('depth_scale') == 1 and stereo.get('splat_scale') == 1
            and all(stereo.get(k, 0) == 0 for k in ('dolly_m','orbit_yaw_deg','orbit_pitch_deg')))


# Match the validated 1920x1080 -> 480x270 analysis grid. Keep the
# existing 480px width ceiling so wide landscape clips are not upscaled.
REFERENCE_PIXELS = 480 * 270


def dimensions(w,h):
    if min(w,h)<32:
        raise ValueError('Stereo stabilization requires at least 32 pixels in each eye dimension')
    aw=min(480,w); ah=max(32,round(h*aw/w))
    if aw*ah > REFERENCE_PIXELS:
        aw=min(aw, math.isqrt(REFERENCE_PIXELS*w//h))
        # Rounding height to the nearest pixel must not exceed the budget.
        ah=max(32,round(h*aw/w))
        while aw>=32 and aw*ah>REFERENCE_PIXELS:
            aw-=1
            ah=max(32,round(h*aw/w))
    if aw < 32 or ah > h:
        raise ValueError('Stereo stabilization aspect ratio exceeds the reference pixel budget; disable stabilization or use a less extreme aspect ratio')
    return aw,ah


def rgb_atlas(capture,w,h,cw,ch):
    from PIL import Image
    if isinstance(capture,tuple):
        raw,rw,rh=capture
        if (rw,rh)!=(2*w,h+ch) or len(raw)!=rw*rh*4:
            raise ValueError('Unexpected stereo stabilization atlas dimensions')
        arr=np.frombuffer(raw,np.uint8).reshape(rh,rw,4)[...,:3]
    else:
        with Image.open(io.BytesIO(capture)) as im:
            if im.size!=(2*w,h+ch):raise ValueError('Unexpected stereo stabilization PNG dimensions')
            arr=np.asarray(im.convert('RGB'))
    return np.ascontiguousarray(arr[h:h+ch,:cw]),np.ascontiguousarray(arr[:h])


def candidate(w,h,strength=100,size=None,mode="reference"):
    try:
        from .ipd_pareto import LiteCoherence
    except ImportError as exc:
        raise RuntimeError('Stereo stabilization needs OpenCV (cv2) in the ComfyUI Python environment') from exc
    class StrengthCoherence(LiteCoherence):
        def close(self):
            pool=getattr(self,'eye_pool',None)
            if pool is not None:pool.shutdown(wait=True,cancel_futures=True);self.eye_pool=None
            super().close()
        def compose(self,eye,old_field,new_field,residual,pair=None):
            if getattr(self,'audit_fields',None) is not None:
                # Capture low-grid correction inputs, never full-res maps.
                self.audit_fields.append((new_field.copy(),None if pair is None else (pair[0].copy(),pair[1].copy())))
            # Scale the spatial correction, not RGB pixels: no double-image blend.
            # At 100 the identical validated path runs without extra math.
            if strength != 100:
                s=strength/100.
                old_field=old_field*s;new_field=new_field*s;residual=residual*s
                if pair is not None:pair=(pair[0]*s,pair[1])
            if mode in ("hybrid_fast","cpu_fast","cpu_full_parallel") and not np.any(residual):
                from .stabilization_compose import compose_zero
                return compose_zero(self,eye,new_field,pair)
            return super().compose(eye,old_field,new_field,residual,pair)
    size=dimensions(w,h) if size is None else tuple(size)
    if mode not in ('reference','hybrid_fast','cpu_fast','cpu_surface','cpu_proposals','cpu_parallel','cpu_full_parallel'):raise ValueError('Unknown stabilization backend')
    engine=StrengthCoherence(w,h,size,'disparity_lite',exact_size=True,device='cpu' if mode in ('cpu_fast','cpu_full_parallel') else 'cuda')
    engine.execution_mode=mode
    if mode=='cpu_surface':engine.accel.surface_cpu=True;engine.accel.surface_planar=True
    if mode in ('cpu_proposals','cpu_parallel','cpu_full_parallel'):
        from .ipd_accel import Acceleration
        # Separate per-eye CPU proposal state; composition stays on the selected device.
        engine.eye_accelerators=[Acceleration('cpu'),Acceleration('cpu')]
        for a in engine.eye_accelerators:a.surface_planar=True
        if mode in ('cpu_parallel','cpu_full_parallel'):
            engine.eye_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='sharp-eye')
            from .stabilization_schedule import EyeSchedule
            engine.eye_schedule=EyeSchedule()
    return engine


class OrderedProcessor:
    """One temporal owner, at most two outstanding frames, ordered writes."""
    def __init__(self,engine,write,interrupt,depth=2,telemetry=False):
        self.engine=engine;self.write=write;self.interrupt=interrupt
        self.depth=depth;self.pending=deque();self.seconds=0.;self.completed=0;self.stages={};self.accel_start=dict(getattr(getattr(engine,"accel",None),"seconds",{}))
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='sharp-stabilize') if depth else None
        self.telemetry=telemetry;self.queue_wait=0.;self.drain_wait=0.;self.write_seconds=0.;self.line_counts={};self.worker_times=[];self.peak_pending=0
        self.schedule=getattr(engine,'eye_schedule',None)
        self.eye_mode,self.eye_reason=self.schedule.begin() if self.schedule is not None else ('not_applicable','fixed_backend')
        if self.schedule is not None:engine.serial_eyes=self.eye_mode=='serial' 
    def _process(self,source,center,raw):
        import torch
        self.interrupt()
        t=time.perf_counter()
        with torch.no_grad():out,detail=self.engine.single(source,center,raw)
        if isinstance(detail,dict):
            for name,value in {"disparity":detail.get("disparity_seconds",0.),"residual":detail.get("residual_seconds",0.),**detail.get("stage_seconds",{})}.items():
                self.stages[name]=self.stages.get(name,0.)+float(value)
            for row in detail.get('redistribution',[]):
                for name in ('lines_detected','lines_considered','lines_bound_rejected','lines_accepted'):
                    self.line_counts[name]=self.line_counts.get(name,0)+int(row.get(name,0))
            for row in detail.get('width_coherence',[]):
                for name in ('pairs_detected','pairs_accepted'):
                    self.line_counts[name]=self.line_counts.get(name,0)+int(row.get(name,0))
        elapsed=time.perf_counter()-t
        self.seconds+=elapsed;self.completed+=1
        if self.telemetry:self.worker_times.append(elapsed)
        return out
    def submit(self,i,source,center,raw):
        self.interrupt()
        if self.pool is None:
            self.write(i,self._process(source,center,raw));return
        if len(self.pending)>=self.depth:self.collect()
        self.pending.append((i,self.pool.submit(self._process,source,center,raw)))
        self.peak_pending=max(self.peak_pending,len(self.pending))
    def collect(self,draining=False):
        i,f=self.pending.popleft();self.interrupt();t=time.perf_counter();result=f.result();wait=time.perf_counter()-t
        if draining:self.drain_wait+=wait
        else:self.queue_wait+=wait
        t=time.perf_counter();self.write(i,result);self.write_seconds+=time.perf_counter()-t
    def drain(self):
        while self.pending:self.collect(draining=True)
    def finish_metrics(self,completion,reconstruct,browser):
        n=max(1,self.completed)
        metrics=dict(frames=self.completed,completion=completion,worker=self.seconds/n,queue_wait=self.queue_wait/n,lines=self.line_counts.get('lines_detected',0)/n,reconstruct=reconstruct,browser=browser)
        if self.schedule is not None:self.schedule.finish(metrics)
        return metrics
    def diagnostics(self):
        n=max(1,self.completed)
        accel=getattr(self.engine,'accel',None)
        return dict(exact_proposal_optimizations=os.environ.get('SHARP_VR_STAB_LEGACY')!='1',backend=getattr(self.engine,'execution_mode','unknown'),composition_device=getattr(accel,'device','unknown'),analysis_size=list(getattr(self.engine,'size',())),eye_schedule=self.eye_mode,eye_schedule_reason=self.eye_reason,
                    next_eye_schedule=self.schedule.begin()[0] if self.schedule else None,next_eye_schedule_reason=self.schedule.begin()[1] if self.schedule else None,
                    completed=self.completed,queue_wait_seconds_per_frame=self.queue_wait/n,drain_wait_seconds_per_frame=self.drain_wait/n,output_write_seconds_per_frame=self.write_seconds/n,peak_pending=self.peak_pending,
                    stage_seconds_per_frame={k:v/n for k,v in self.stages.items()},line_pair_totals=self.line_counts,
                    worker_seconds_quantiles=dict(zip(('p50','p95','max'),map(float,np.percentile(self.worker_times,[50,95,100])))) if self.worker_times else {},
                    proposal_devices=[a.device for a in getattr(self.engine,'eye_accelerators',[])])
    def close(self):
        if self.pool:self.pool.shutdown(wait=True,cancel_futures=True);self.pool=None
        self.pending.clear()


def take_state(manager,node_id,offset,signature,factory):
    """Remove ownership from manager while processing; fail closed on gaps."""
    states=getattr(manager,'_sharp_vr_stabilization',None) if manager is not None else None
    old=states.pop(str(node_id),None) if states is not None else None
    if offset:
        if old is None or old[:2]!=(offset,signature):
            if old:old[2].close()
            raise RuntimeError('Missing or changed stereo stabilization history; restart the video queue')
        return old[2]
    if old:old[2].close()
    return factory()


def put_state(manager,node_id,offset,signature,engine):
    states=getattr(manager,'_sharp_vr_stabilization',None)
    if states is None:states={};manager._sharp_vr_stabilization=states
    old=states.pop(str(node_id),None)
    if old:old[2].close()
    states[str(node_id)]=(offset,signature,engine)


def discard_state(manager,node_id):
    states=getattr(manager,'_sharp_vr_stabilization',None)
    if states is not None:
        old=states.pop(str(node_id),None)
        if old:old[2].close()
