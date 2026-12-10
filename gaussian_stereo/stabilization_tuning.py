"""Bounded one-time sizing and backend probe, with actual upstream replay.
Three sample frames, isolated history, no global thread changes. Timing is a
short proxy, not a long-run performance guarantee. Capture replay is discarded.
"""
import math
import os
import time
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import NamedTuple
import numpy as np
from . import stabilization as stab

log=logging.getLogger(__name__)
TARGET_SECONDS=9.0
CUTOFF_SECONDS=20.0
BUDGETS=(162000,194400,259200)
SAFETY=.85
GRID_SLACK=.05
MIN_INFERENCE_OVERLAP=.15

class Plan(NamedTuple):
    size:tuple
    mode:str='cpu_parallel'


def budget_size(w,h,pixels):
    aw=min(w,math.isqrt(pixels*w//h));ah=max(32,round(h*aw/w))
    while aw>=32 and aw*ah>pixels:
        aw-=1;ah=max(32,round(h*aw/w))
    if aw<32 or ah>h:return None
    return aw,ah


def sizes(w,h,raw_limit):
    # Preserve the rc.2 quality floor, including wide/small source exceptions.
    base=stab.dimensions(w,h)
    valid=lambda s:s is not None and 2*w*(h+s[1])*4<=raw_limit
    if not valid(base):raise ValueError('Stereo stabilization atlas exceeds the capture limit; reduce output resolution or disable stabilization')
    return base,sorted({base}|{s for p in BUDGETS if valid(s:=budget_size(w,h,p)) and s[0]*s[1]>=base[0]*base[1]},key=lambda s:s[0]*s[1])


def choose(base,measured,target):
    passing=[s for s,v in measured.items() if s[0]*s[1]>=base[0]*base[1] and v<=target]
    return max(passing,key=lambda s:s[0]*s[1]) if passing else base


def middle_indices(n):
    start=max(0,(n-3)//2);return tuple(range(start,min(n,start+3)))


def difference_audit(reference,alt):
    """Diagnostic only: RGB error and low-grid displacement differences.
    Temporal error is consecutive *difference images*, not a motion/jitter metric.
    Bound scratch memory to one image row block at a time.
    """
    exact=True;total=0;count=0;gt1=0;peak=0;temporal=0;tn=0
    for i,(a,b) in enumerate(zip(reference['outputs'],alt['outputs'])):
        for y in range(0,a.shape[0],64):
            sl=slice(y,y+64);d=b[sl].astype(np.int16)-a[sl].astype(np.int16);ad=np.abs(d)
            peak=max(peak,int(ad.max()));total+=int(ad.sum());count+=ad.size;gt1+=int(np.count_nonzero(ad>1))
            if i:
                prev=alt['outputs'][i-1][sl].astype(np.int16)-reference['outputs'][i-1][sl].astype(np.int16)
                temporal+=int(np.abs(d-prev).sum());tn+=d.size
    exact=peak==0 and count>0 and len(reference['outputs'])==len(alt['outputs'])
    field_peak=0.;field_sum=0.;field_n=0;pair_peak=0.;weight_peak=0.;pair_mismatch=0
    complete=(len(reference['outputs'])==len(alt['outputs'])==len(reference.get('fields',[]))==len(alt.get('fields',[])) and count>0)
    for ra,rb in zip(reference.get('fields',[]),alt.get('fields',[])):
        complete &= len(ra)==len(rb)==2
        for (fa,pa),(fb,pb) in zip(ra,rb):
            complete &= fa.shape==fb.shape and bool(np.isfinite(fa).all() and np.isfinite(fb).all())
            if fa.shape!=fb.shape:continue
            d=np.abs(fa-fb);field_peak=max(field_peak,float(d.max()));field_sum+=float(d.sum(dtype=np.float64));field_n+=d.size
            if (pa is None)!=(pb is None):pair_mismatch+=1
            elif pa is not None:
                complete &= all(x.shape==y.shape and bool(np.isfinite(x).all() and np.isfinite(y).all()) for x,y in zip(pa,pb))
                if not complete:continue
                pair_peak=max(pair_peak,float(np.max(np.abs(pa[0]-pb[0]))));weight_peak=max(weight_peak,float(np.max(np.abs(pa[1]-pb[1]))))
    return dict(complete=bool(complete),exact=exact,rgb_mae=round(total/max(1,count),6),rgb_max=peak,rgb_gt1_pct=round(100*gt1/max(1,count),6),temporal_rgb_error_mae=round(temporal/max(1,tn),6),field_mae_px=round(field_sum/max(1,field_n),7),field_max_px=round(field_peak,7),pair_target_max_px=round(pair_peak,7),pair_weight_max=round(weight_peak,7),pair_presence_mismatch=pair_mismatch)


def numerical_ok(audit):
    """Very narrow CPU-vs-CUDA rounding envelope; no general perceptual gate."""
    return (audit['complete'] and audit['rgb_max']<=1 and audit['rgb_mae']<=.01
            and audit['temporal_rgb_error_mae']<=.02 and audit['field_max_px']<=.0001
            and audit['pair_target_max_px']<=.0001 and audit['pair_weight_max']<=.000001
            and audit['pair_presence_mismatch']==0)


def preferred_ok(audit,reference,alt,changed):
    # Correctness and device are sufficient to retain rc.5's proven default.
    # A noisy replay must not veto a validated hybrid optimization.
    return bool(changed and audit['exact'] and numerical_ok(audit) and alt['device']==reference['device'])


def comparable(a,b):
    return all(v['inference_overlap_fraction']>=MIN_INFERENCE_OVERLAP for v in (a,b))


def faster(a,b):
    return (comparable(a,b) and b['worker']<=a['worker']*.95
            and b['wall']<=a['wall']*(1+GRID_SLACK))


def grid_fits(base,candidate,target):
    # Short concurrent replay is only a proxy; compare to fixed FLOOR rather
    # than successively slower grids. Do not use invalid overlap measurements.
    return (comparable(base,candidate) and candidate['worker']<=max(base['worker'],target)*(1+GRID_SLACK)
            and candidate['wall']<=base['wall']*(1+GRID_SLACK))


def tune(image,w,h,capacity,raw_limit,infer,submit,finish,cancel,interrupt,clock=time.perf_counter):
    base,options=sizes(w,h,raw_limit);selected=Plan(base)
    if len(image)<3 or len(options)==1:
        from .essentials_report import record as report_record
        report_record(stabilization_calibration=dict(selected_size=list(base),selected_mode=selected.mode,reason='short_clip_or_one_grid',gpu_proposal_probe='not_run_short_clip_or_one_grid',trials={}))
        log.info('[SHARP VR Video] Calibration skipped: short clip or one feasible grid; preferred=%s/%s',base,selected.mode)
        return selected
    import cv2,torch
    indices=middle_indices(len(image));clip=image[indices[0]:indices[-1]+1]
    # Lazy TensorRT initialization, first covariance validation and packed export
    # validation happen inside next(), not resolve_batch_backend(). Prime the
    # same generator outside the budget and reuse its first geometry, rather
    # than reconstructing the warm-up frame twice.
    warm_start=clock();interrupt();primed=infer(clip)
    try:
        first_geometry=next(primed)
        interrupt()
    except BaseException:
        primed.close();raise
    warm_elapsed=clock()-warm_start
    log.info('[SHARP VR Video] Calibration warmup (excluded): %.2fs',warm_elapsed)
    start=clock();target_end=start+TARGET_SECONDS;cutoff=start+CUTOFF_SECONDS
    sample_size=base;samples=[];pending=deque();stats_log={};reason='completed';target=0.
    def check(reserve=.25):
        interrupt()
        if cutoff-clock()<reserve:raise TimeoutError('calibration time budget')
    def can_launch(estimate):
        # Aim for the short target; an already-started trial may finish within
        # the 20s cooperative budget. Don't launch a new optional trial after 9s.
        return clock()<target_end and clock()+estimate<cutoff
    def upstream(size,keep=False,inference_intervals=None):
        nonlocal primed,first_geometry
        timing=[];render=[];decode=[];workers=set();frames=None
        def collect():
            i,ticket=pending.popleft();stats={}
            try:captured=finish(ticket,stats)
            finally:cancel(ticket)
            t=clock();center,raw=stab.rgb_atlas(captured,w,h,*size)
            source=(np.clip(np.nan_to_num(image[i].detach().cpu().numpy(),nan=0,posinf=1,neginf=0),0,1)*255).astype(np.uint8)
            scratch=np.empty(raw.shape,np.float32);np.divide(raw,np.float32(255),out=scratch,dtype=np.float32);del scratch
            decode.append(clock()-t);render.append(float(stats.get('roundtrip',0)))
            if stats.get('worker'):workers.add(stats['worker'])
            if keep:samples.append((source,center,raw))
        try:
            use_primed=primed is not None
            frames=primed if use_primed else infer(clip)
            primed=None
            for j,i in enumerate(indices):
                check(1.);t=clock()
                if use_primed and j==0:
                    geometry=first_geometry;first_geometry=None
                else:geometry=next(frames)
                end=clock();timing.append(end-t)
                if inference_intervals is not None:inference_intervals.append((t,end))
                check(1.)
                if len(pending)>=capacity:collect()
                check(.5);pending.append((i,submit(geometry,size,max(.001,cutoff-clock()))))
                del geometry
            while pending:collect()
        finally:
            while pending:cancel(pending.popleft()[1])
            if frames is not None:frames.close()
        return timing,render,decode,workers
    def trial(size,mode,replay=True):
        # Real reconstruction/capture replay on main thread while the independent
        # temporal worker processes the cached same three frames. No concurrent
        # TensorRT ownership, no real video state, no extra output frames.
        check(1.);begin=clock();stop=Event();ready=Event();release=Event();warmed=Event()
        def stabilize():
            engine=None;dur=[];outputs=[];intervals=[];fields=[];stage_work={}
            try:
                engine=stab.candidate(w,h,100,size=size,mode=mode)
                with torch.no_grad():
                    for j,(source,center,raw) in enumerate(samples):
                        if stop.is_set() or clock()>=cutoff:break
                        ref=center if size==sample_size else cv2.resize(center,size,interpolation=cv2.INTER_AREA)
                        engine.audit_fields=[]
                        t=clock();out,detail=engine.single(source,ref,raw);end=clock();dur.append(end-t);intervals.append((t,end));outputs.append(out);fields.append(engine.audit_fields)
                        if j==0 and replay:
                            # First frame initializes temporal history and lazy
                            # backend resources. Do not let the measured frames
                            # race ahead of the actual reconstruction replay.
                            warmed.set();ready.set()
                            if not release.wait(timeout=max(0.,cutoff-clock())) or stop.is_set():break
                        if len(dur)>1 and isinstance(detail,dict):
                            for k,v in detail.get('stage_seconds',{}).items():stage_work[k]=stage_work.get(k,0.)+float(v)
                return dur,outputs,engine.accel.device,intervals,fields,stage_work
            finally:
                try:
                    if engine is not None:engine.close()
                finally:ready.set()
        inference_intervals=[]
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='sharp-calibrate') as pool:
            future=pool.submit(stabilize)
            try:
                if replay:
                    # Use the shared deadline, not a separate one-second limit.
                    # Poll for interruption while initialization/warmup proceeds.
                    while not ready.is_set():
                        check(.01)
                        ready.wait(timeout=min(.1,max(0.,cutoff-clock())))
                    if not warmed.is_set():
                        future.result()  # propagate constructor/worker errors
                        raise TimeoutError('calibration incomplete during worker warmup')
                    check(.5)
                    upstream_start=clock();release.set()
                    upstream(size,inference_intervals=inference_intervals)
                    upstream_end=clock()
                else:
                    # The correctness oracle does not need a readiness handshake.
                    upstream_start=upstream_end=clock()
                dur,outputs,actual,intervals,fields,stage_work=future.result()
            finally:
                stop.set();release.set()
        if len(dur)!=3:raise TimeoutError('incomplete concurrent trial')
        elapsed=clock()-begin
        warmup=max(0.,intervals[0][1]-begin)
        overlap=sum(max(0.,min(b,upstream_end)-max(a,upstream_start)) for a,b in intervals[1:])
        inference_overlap=sum(max(0.,min(b,d)-max(a,c)) for a,b in intervals[1:] for c,d in inference_intervals)
        return dict(warmup=warmup,inference_overlap=inference_overlap,inference_overlap_fraction=inference_overlap/max(sum(dur[1:]),1e-9),worker=max(dur[1:]),wall=elapsed,outputs=outputs,fields=fields,stage_work={k:round(v/2,4) for k,v in stage_work.items()},device=actual,overlap=overlap,overlap_fraction=overlap/max(sum(dur[1:]),1e-9))
    def record(size,mode,v,parity=None,audit=None):
        stats_log[f'{size[0]}x{size[1]}:{mode}']={'worker':round(v['worker'],3),'worker_warmup':round(v['warmup'],3),'replay_wall':round(v['wall'],3),'device':v['device'],'exact':parity,'overlap':round(v['overlap'],3),'overlap_fraction':round(v['overlap_fraction'],2),'stage_work':v['stage_work'],'inference_overlap':round(v['inference_overlap'],3),'inference_overlap_fraction':round(v['inference_overlap_fraction'],3)}
        if audit is not None:stats_log[f'{size[0]}x{size[1]}:{mode}']['difference']=audit
    try:
        timing,render,decode,workers=upstream(sample_size,keep=True)
        if len(samples)!=3:raise RuntimeError('Calibration sample count mismatch')
        usable=max(1,min(capacity,len(workers)))
        target=SAFETY*max(float(np.mean(timing[1:]))+float(np.mean(decode[1:])),float(np.mean(render[1:]))/usable)
        # Reference is a correctness oracle, not a timing competitor. Avoid
        # spending a full upstream replay on its known slower backend.
        baseline=trial(base,'reference',replay=False);record(base,'reference',baseline,True)
        # CPU-parallel is the production default; only a completed incompatible
        # audit can veto it. A timeout or lack of useful timing cannot do so.
        check(1.)
        alt=trial(base,'cpu_parallel');audit=difference_audit(baseline,alt)
        record(base,'cpu_parallel',alt,audit['exact'],audit)
        accepted=bool(audit['exact'] and numerical_ok(audit) and alt['device']==baseline['device'])
        stats_log[f'{base[0]}x{base[1]}:cpu_parallel']['accepted']=accepted
        if not accepted:
            selected=Plan(base,'reference');reason='completed preferred backend parity/device failure'
            floor=None
        else:floor=alt
        mode=selected.mode
        # Preserve the accepted floor's samples/reference for an optional CPU
        # composition probe; larger native grids get first priority.
        selected_trial=alt if accepted else None
        selected_reference=baseline
        # Larger grids: only test when the floor has a representative replay.
        # Render native center at each grid. Compare identical backend and
        # actual overlap to floor; parity against reference at that grid.
        if floor is not None and floor['inference_overlap_fraction']>=MIN_INFERENCE_OVERLAP:
            for size in options:
                if size==base:continue
                # Do not start a new grid without room for native capture,
                # concurrent replay and, if needed, isolated correctness audit.
                estimate=max(1.5,floor['wall']*2.2)
                if not can_launch(estimate):reason='remaining launch budget';break
                check(estimate)
                sample_size=size;samples.clear();upstream(size,keep=True)
                if len(samples)!=3:raise RuntimeError('Calibration sample count mismatch')
                v=trial(size,mode);record(size,mode,v,None)
                if v['device']!=floor['device'] or not grid_fits(floor,v,target):reason='higher grid timing/device gate';break
                if mode!='reference':
                    ref=trial(size,'reference',replay=False)
                    audit=difference_audit(ref,v);record(size,mode,v,audit['exact'],audit)
                    changed=any(not np.array_equal(o,s[2]) for o,s in zip(ref['outputs'],samples))
                    good=(changed and (numerical_ok(audit) if mode=='cpu_full_parallel' else preferred_ok(audit,ref,v,changed)))
                    if not good:reason='higher grid parity gate';break
                stats_log[f'{size[0]}x{size[1]}:{mode}']['accepted']=True
                selected=Plan(size,mode);selected_trial=v;selected_reference=ref
        elif floor is not None:reason='insufficient inference overlap for timing-based tuning'
        # Only compare full CPU if the current cached samples match the chosen
        # grid, with enough time and actual overlap. No extra capture of a rejected grid.
        if (selected.mode=='cpu_parallel' and selected_trial is not None
                and sample_size==selected.size and selected_reference['device']=='cuda'
                and selected_trial['inference_overlap_fraction']>=MIN_INFERENCE_OVERLAP
                and can_launch(max(1.,selected_trial['wall']))):
            full=trial(selected.size,'cpu_full_parallel');audit=difference_audit(selected_reference,full)
            record(selected.size,'cpu_full_parallel',full,audit['exact'],audit)
            good=full['device']=='cpu' and numerical_ok(audit) and faster(selected_trial,full)
            stats_log[f'{selected.size[0]}x{selected.size[1]}:cpu_full_parallel']['accepted']=good
            if good:selected=Plan(selected.size,'cpu_full_parallel')
        # Only within the existing calibration budget: assess existing GPU
        # proposal path at the already selected grid, not a new quality setting.
        if (os.environ.get('SHARP_VR_STAB_LEGACY')!='1' and torch.cuda.is_available()
                and selected.mode=='cpu_parallel' and selected_trial is not None
                and sample_size==selected.size and selected_reference['device']=='cuda'
                and can_launch(max(1.5,selected_trial['wall']*1.5))):
            try:
                gpu=trial(selected.size,'reference');audit=difference_audit(selected_trial,gpu)
                good=(gpu['device']=='cuda' and audit['exact'] and numerical_ok(audit)
                      and comparable(selected_trial,gpu) and gpu['worker']<=selected_trial['worker']*.95
                      and gpu['wall']<=selected_trial['wall']*.95)
                record(selected.size,'reference_concurrent',gpu,audit['exact'],audit)
                stats_log[f'{selected.size[0]}x{selected.size[1]}:reference_concurrent']['accepted']=good
                if good:selected=Plan(selected.size,'reference')
            except TimeoutError:
                raise
            except Exception as exc:
                interrupt()
                stats_log[f'{selected.size[0]}x{selected.size[1]}:reference_concurrent']={'accepted':False,'error_type':type(exc).__name__}
    except TimeoutError as exc:reason=str(exc)
    finally:
        while pending:cancel(pending.popleft()[1])
        if primed is not None:primed.close()
        first_geometry=None
    interrupt()
    from .essentials_report import record as report_record
    gpu_trials=[v for k,v in stats_log.items() if k.endswith(':reference_concurrent')]
    gpu_status=('accepted' if gpu_trials[-1].get('accepted') else 'not_accepted') if gpu_trials else ('disabled_legacy' if os.environ.get('SHARP_VR_STAB_LEGACY')=='1' else 'not_run_budget_device_or_selected_backend')
    report_record(stabilization_calibration=dict(seconds=clock()-start, selected_size=list(selected.size),selected_mode=selected.mode,reason=reason,gpu_proposal_probe=gpu_status,trials=stats_log))
    log.info('[SHARP VR Video] Calibration: %.2fs, frames=%s, target=%.3fs/frame, concurrent trials=%s, selected=%dx%d/%s, reason=%s',clock()-start,[i+1 for i in indices],target,stats_log,*selected.size,selected.mode,reason)
    return selected
