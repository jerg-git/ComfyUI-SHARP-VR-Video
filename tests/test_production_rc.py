"""CPU integration regression for the actual production node; renderer/inference mocked."""
import sys,types,pathlib,contextlib,unittest,os,importlib.util
import numpy as np,cv2,torch
root=pathlib.Path(__file__).resolve().parents[1]
def mod(n,**kwargs):
    m=types.ModuleType(n);m.__dict__.update(kwargs);sys.modules[n]=m;return m
pkg=mod('gaussian_stereo',__path__=[str(root/'gaussian_stereo')]);mod('folder_paths')
class Progress:
    def __init__(self,n):self.n=n;self.i=0
    def update(self,n):self.i+=n;assert self.i<=self.n
comfy=mod('comfy');comfy.model_management=mod('comfy.model_management',throw_exception_if_processing_interrupted=lambda:None);mod('comfy.utils',ProgressBar=Progress)
mod('gaussian_stereo.sharp_model',SharpVRVideoLoadModel=object)
mod('gaussian_stereo.display_awake',display_awake=contextlib.nullcontext)
backend=mod('gaussian_stereo.sharp_rtx_test',resolve_batch_backend=lambda *a:{},finish_batch_backend=lambda *a:None)
# Use the actual bridge's validation rather than a permissive fake for node jobs.
mod('server',PromptServer=object)
spec=importlib.util.spec_from_file_location('gaussian_stereo._real_batch_bridge',root/'gaussian_stereo'/'batch_bridge.py')
real_bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(real_bridge)
def frames(model,image,focal_length_mm,packed_video=False):
    h,w=image.shape[1:3]
    for i in range(len(image)):
        yield (b'SVRPACK1' if packed_video else b'ply\n')+(image[i].numpy()*255).astype(np.uint8).tobytes(),np.eye(4),np.array([[w,0,w/2],[0,w,h/2],[0,0,1]]),dict(reconstruct=0.,export=0.)
mod('gaussian_stereo.sharp_inference',video_inference_frames=frames,clear_video_batch_cache=lambda:None)
jobs=[];live=set();counter=0
def submit(payload,ext,intr,**kw):
    global counter
    if isinstance(payload,bytes):
        actual=real_bridge.submit_capture(payload,ext,intr,**kw)
        real_bridge.cancel_capture(actual)
        w,h=round(intr[0][2]*2),round(intr[1][2]*2)
        payload=np.frombuffer(payload[8 if payload.startswith(b'SVRPACK1') else 4:],np.uint8).reshape(h,w,3)
    h,w=payload.shape[:2];d=3+int(payload[0,0,0])%3
    raw=np.concatenate([np.roll(payload,d,1),np.roll(payload,-d,1)],axis=1)
    if 'center_size' in kw:
        cw,ch=kw['center_size'];atlas=np.zeros((h+ch,2*w,3),np.uint8);atlas[:h]=raw;atlas[h:,:cw]=cv2.resize(payload,(cw,ch),interpolation=cv2.INTER_AREA);raw=atlas
    counter+=1;live.add(counter);jobs.append(kw);assert len(live)<=2
    return counter, (cv2.cvtColor(raw,cv2.COLOR_RGB2RGBA).tobytes(),raw.shape[1],raw.shape[0]),kw

def cancel(t):live.discard(t[0])
def finish(t,stats):
    cancel(t);stats.update(roundtrip=.001,single_context=int(t[2].get('render_experiment')=='single'));return t[1]
bridge=mod('gaussian_stereo.batch_bridge',submit_capture=submit,finish_capture=finish,cancel_capture=cancel,packed_browser_available=lambda:True,multiview_browser_available=lambda:True,benchmark_worker_pool=lambda *a:('worker1','worker2'),RAW_LIMIT_BYTES=256*1024**2)
from gaussian_stereo.nodes import SharpVRVideoBatch,NODE_CLASS_MAPPINGS
from gaussian_stereo import stabilization as stab,video_audio,stabilization_tuning as tuning
from unittest.mock import patch
class Manager:
    unique_id='m';frames_per_batch=3;has_closed_inputs=False
    def __init__(self):self.outputs={}

def prompt(requeue):
    return {'m':{'class_type':'VHS_BatchManager','inputs':{'requeue':requeue}},'load':{'class_type':'VHS_LoadVideo','inputs':{'meta_batch':['m',0],'format':'None'}},'n':{'class_type':'SharpVRVideoBatch','inputs':{'meta_batch':['m',0],'video_info':['load',3],'image':['load',0]}},'out':{'class_type':'VHS_VideoCombine','inputs':{'images':['n',0],'meta_batch':['m',0]}}}
def info(n):return dict(loaded_frame_count=n,loaded_fps=24,source_fps=24,source_frame_count=5)
class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2);torch.set_num_threads(2)
        im=cv2.GaussianBlur(np.random.default_rng(8).integers(0,256,(96,160,3),np.uint8),(5,5),0)
        cls.image=torch.from_numpy(np.stack([np.roll(im,i,axis=1) for i in range(5)])).float()/255
    def setUp(self):
        jobs.clear();live.clear();bridge.benchmark_worker_pool=lambda *a:('worker1','worker2');bridge.packed_browser_available=lambda:True;bridge.multiview_browser_available=lambda:True;bridge.finish_capture=finish
    def run_node(self,img=None,**kw):return SharpVRVideoBatch().run_batch(model={},image=self.image if img is None else img,unique_id='n',**kw)
    def test_raw_legacy_workflow_and_fallback(self):
        a,_,_=self.run_node();self.assertTrue(all(x.get('render_experiment')=='single' and 'center_size' not in x for x in jobs));self.assertEqual(len(jobs),5)
        jobs.clear();bridge.benchmark_worker_pool=lambda *a:();b,_,_=self.run_node();self.assertTrue(all('render_experiment' not in x for x in jobs));torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(SharpVRVideoBatch.INPUT_TYPES()['optional']['stabilization_strength'], ('BOOLEAN', {'default':True,'display_name':'Temporal Detail Stabilization','label_on':'On','label_off':'Off','tooltip':'Reduces fine-detail stereoscopic jitter. Automatically calibrates once per video. Turn Off for faster conversion or non-neutral camera settings.'}));self.assertEqual(len(NODE_CLASS_MAPPINGS),3)
    def test_ply_fallback_both_presets_and_stabilization(self):
        # Browser reports packed capability but optional exporter returns PLY.
        def fallback(model,image,focal_length_mm,packed_video=False):
            yield from frames(model,image,focal_length_mm,packed_video=False)
        from gaussian_stereo import sharp_inference
        for preset,baseline,convergence in [('VR Life-size / Mixed Shots',60,2.5),('VR 3D Cinema / Comfortable',35,3)]:
            for enabled in (False,True):
                with self.subTest(preset=preset,enabled=enabled):
                    jobs.clear()
                    settings=dict(stereo_preset=preset,custom_baseline_mm=baseline,custom_convergence_m=convergence,stabilization_strength=enabled)
                    packed,_,_=self.run_node(**settings)
                    jobs.clear()
                    with patch.object(sharp_inference,'video_inference_frames',fallback):
                        ply,_,_=self.run_node(**settings)
                    self.assertEqual(len(jobs),5)
                    self.assertTrue(all('render_experiment' not in j and ('center_size' in j)==enabled for j in jobs))
                    torch.testing.assert_close(ply,packed,rtol=0,atol=0)
                    self.assertFalse(live);self.assertFalse(real_bridge._pending)
    def test_ply_fallback_midstream_and_explicit_packed_disable(self):
        from gaussian_stereo import sharp_inference
        def mixed(model,image,focal_length_mm,packed_video=False):
            for i,(payload,ext,intr,times) in enumerate(frames(model,image,focal_length_mm,packed_video=packed_video)):
                if i>=2 and payload.startswith(b'SVRPACK1'):payload=b'ply\n'+payload[8:]
                yield payload,ext,intr,times
        for enabled in (False,True):
            jobs.clear()
            with patch.object(sharp_inference,'video_inference_frames',mixed):
                a,_,_=self.run_node(stabilization_strength=enabled)
            self.assertEqual([j.get('render_experiment') for j in jobs],['single','single',None,None,None])
            jobs.clear()
            with patch.dict(os.environ,{'SHARP_VR_PACKED':'0'}),patch.object(bridge,'packed_browser_available',lambda:False):
                b,_,_=self.run_node(stabilization_strength=enabled)
            self.assertTrue(all('render_experiment' not in j for j in jobs))
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertFalse(live);self.assertFalse(real_bridge._pending)
    def test_ply_calibration_and_meta_batch(self):
        from gaussian_stereo import sharp_inference
        def fallback(model,image,focal_length_mm,packed_video=False):
            yield from frames(model,image,focal_length_mm,packed_video=False)
        clip=torch.nn.functional.interpolate(self.image.permute(0,3,1,2),size=(640,360),mode='bilinear',align_corners=False).permute(0,2,3,1).contiguous()
        m=Manager()
        with patch.object(sharp_inference,'video_inference_frames',fallback),patch.object(tuning,'tune',wraps=tuning.tune) as tuner:
            a,_,_=self.run_node(clip[:3],stabilization_strength=True,meta_batch=m,prompt=prompt(0),video_info=info(3))
            first_jobs=len(jobs);self.assertGreaterEqual(first_jobs,6)
            m.outputs={'out':object()};m.has_closed_inputs=True
            b,_,_=self.run_node(clip[3:],stabilization_strength=True,meta_batch=m,prompt=prompt(1),video_info=info(2))
            self.assertEqual(tuner.call_count,1)
        self.assertEqual(len(jobs),first_jobs+2)
        self.assertTrue(all('center_size' in j and 'render_experiment' not in j for j in jobs))
        self.assertEqual(torch.cat([a,b]).shape,(5,640,720,3));self.assertFalse(live);self.assertFalse(m._sharp_vr_stabilization)
    def test_bridge_keeps_invalid_modes_strict(self):
        stereo=dict(mode='fixed',projection='Parallel off-axis',depth_scale=1,splat_scale=1)
        intr=[[160,0,80],[0,160,48],[0,0,1]]
        with self.assertRaisesRegex(ValueError,'Invalid browser experiment'):
            real_bridge.submit_capture(b'ply\n',None,intr,'n',stereo=stereo,render_experiment='single')
        with self.assertRaisesRegex(ValueError,'Multi-view capture'):
            real_bridge.submit_capture(b'ply\n',None,intr,'n',stereo=dict(stereo,dolly_m=.01),center_size=(80,48),expected_size=(320,144))
        with patch.dict(os.environ,{'SHARP_VR_BROWSER_LEGACY':'1'}):
            with self.assertRaisesRegex(ValueError,'Multi-view capture'):
                real_bridge.submit_capture(b'ply\n',None,intr,'n',stereo=stereo,center_size=(80,48),expected_size=(320,144))
        self.assertFalse(real_bridge._pending)
    def test_reference_and_chunks(self):
        a,_,_=self.run_node(stabilization_strength=100);self.assertEqual(len(jobs),5);self.assertTrue(all('center_size' in x for x in jobs));self.assertFalse(live)
        # Compare to original v0.3.31 algorithm directly, not just wrapper against itself.
        from gaussian_stereo.ipd_pareto import LiteCoherence
        ref=LiteCoherence(160,96,(160,96),'disparity_lite');outputs=[]
        try:
            for frame in self.image:
                src=(frame.numpy()*255).astype(np.uint8);t=submit(src,None,None,stereo={},center_size=(160,96));cen,raw=stab.rgb_atlas(t[1],160,96,160,96);cancel(t);outputs.append(ref.single(src,cen,raw)[0])
        finally:ref.close()
        np.testing.assert_array_equal(np.rint(a.numpy()*255).astype(np.uint8),np.stack(outputs))
        m=Manager();audio={'waveform':torch.zeros((1,1,200)), 'sample_rate':48000}
        b,au,fps=self.run_node(self.image[:3],stabilization_strength=100,meta_batch=m,prompt=prompt(0),video_info=info(3),audio=audio)
        self.assertIsNone(au);self.assertEqual(fps,24);self.assertIn('n',m._sharp_vr_stabilization)
        m.outputs={'out':object()};m.has_closed_inputs=True
        c,au,fps=self.run_node(self.image[3:],stabilization_strength=100,meta_batch=m,prompt=prompt(1),video_info=info(2),audio=audio)
        torch.testing.assert_close(a,torch.cat([b,c]),rtol=0,atol=0);self.assertEqual(au['sample_rate'],48000);self.assertFalse(m._sharp_vr_stabilization);self.assertFalse(live)
    def test_reference_pixel_budget(self):
        for w,h,expected in [(1920,1080,(480,270)),(2024,1080,(480,256)),(810,1440,(270,480)),(720,1280,(270,480)),(1080,1080,(360,360)),(160,96,(160,96)),(320,180,(320,180)),(1920,800,(480,200))]:
            with self.subTest(w=w,h=h):
                self.assertEqual(stab.dimensions(w,h),expected)
                engine=stab.candidate(w,h,100)
                try:
                    self.assertEqual(engine.size,expected)
                    self.assertEqual((engine.disp.aw,engine.disp.ah),expected)
                    self.assertEqual((engine.local.aw,engine.local.ah),expected)
                finally:engine.close()
        for w,h in [(481,271),(901,1601),(1152,1920),(512,512),(64,2048),(8000,32)]:
            aw,ah=stab.dimensions(w,h)
            self.assertLessEqual(aw*ah,stab.REFERENCE_PIXELS)
            self.assertTrue(32<=aw<=min(w,480) and 32<=ah<=h)
        with self.assertRaises(ValueError):stab.dimensions(31,100)
        with self.assertRaises(ValueError):stab.dimensions(32,10000)
    @patch.object(tuning, "tune", side_effect=lambda image,w,h,*args:tuning.Plan(stab.dimensions(w,h)))
    def test_portrait_chunks(self, mock_tune):
        portrait=torch.nn.functional.interpolate(self.image.permute(0,3,1,2),size=(640,360),mode='bilinear',align_corners=False).permute(0,2,3,1).contiguous()
        a,_,_=self.run_node(portrait,stabilization_strength=100)
        self.assertEqual(a.shape,(5,640,720,3));self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(all(x['center_size']==(270,480) for x in jobs))
        m=Manager()
        b,_,_=self.run_node(portrait[:3],stabilization_strength=100,meta_batch=m,prompt=prompt(0),video_info=info(3))
        m.outputs={'out':object()};m.has_closed_inputs=True
        c,_,_=self.run_node(portrait[3:],stabilization_strength=100,meta_batch=m,prompt=prompt(1),video_info=info(2))
        torch.testing.assert_close(a,torch.cat([b,c]),rtol=0,atol=0)
        self.assertFalse(m._sharp_vr_stabilization);self.assertFalse(live)
        self.assertEqual(mock_tune.call_count,2)  # single batch and first chunk only
    def test_incompatible_and_zero_baseline(self):
        with self.assertRaises(ValueError):self.run_node(stabilization_strength=100,camera_dolly_m=.01)
        self.run_node(stabilization_strength=100,custom_baseline_mm=0);self.assertTrue(all('center_size' not in x for x in jobs))
        bridge.multiview_browser_available=lambda:False
        with self.assertRaisesRegex(RuntimeError,'multi-view'):self.run_node(stabilization_strength=100)
        self.assertFalse(live)
    def test_capture_failure_cleanup(self):
        def bad(t,stats):cancel(t);raise RuntimeError('mock capture failed')
        bridge.finish_capture=bad;m=Manager()
        with self.assertRaisesRegex(RuntimeError,'mock capture failed'):self.run_node(self.image[:3],stabilization_strength=100,meta_batch=m,prompt=prompt(0),video_info=info(3))
        self.assertFalse(live);self.assertFalse(getattr(m,'_sharp_vr_stabilization',{}))
    def test_legacy_strength_migrates(self):
        a,_,_=self.run_node(stabilization_strength=50);b,_,_=self.run_node(stabilization_strength=True);torch.testing.assert_close(a,b,rtol=0,atol=0);self.assertFalse(live)
    def test_tuner_selects_and_bounds(self):
        self.assertEqual(tuning.middle_indices(50),(23,24,25))
        self.assertEqual(tuning.middle_indices(5),(1,2,3))
        base,options=tuning.sizes(810,1440,bridge.RAW_LIMIT_BYTES)
        self.assertEqual(base,(270,480));self.assertGreater(options[-1][0]*options[-1][1],129600)
        self.assertTrue(all(s[0]*s[1]<=259200 for s in options))
        wide=tuning.budget_size(1920,1080,194400)
        self.assertGreater(wide[0],480)
        e=stab.candidate(1920,1080,size=wide)
        try:self.assertEqual(e.size,wide);self.assertEqual((e.disp.aw,e.disp.ah),wide);self.assertEqual((e.local.aw,e.local.ah),wide)
        finally:e.close()
        self.assertEqual(tuning.choose(base,{base:.3,options[-1]:.25},.27),options[-1])
        self.assertEqual(tuning.choose(base,{},.27),base)
        self.assertEqual(tuning.choose(base,{base:.3,(220,391):.10},.27),base)
    def test_probe_selection_deadline_and_cleanup(self):
        clip=torch.zeros((7,640,360,3));clip[:,0,0,0]=torch.arange(7)/10
        class Clock:
            now=0.
            def __call__(self):return self.now
        clock=Clock();seen=[];closed=[];trial_sizes=[]
        def infer(sample):
            for frame in sample:
                seen.append(round(float(frame[0,0,0])*10));clock.now+=.24
                yield (frame.numpy()*255).astype(np.uint8)
        def probe_submit(geometry,size,timeout):
            self.assertGreater(timeout,0);self.assertLessEqual(timeout,20)
            return submit(geometry,None,None,center_size=size)
        def probe_finish(ticket,stats):
            clock.now+=.10;result=finish(ticket,stats);stats.update(roundtrip=.50,worker=str(ticket[0]%2));return result
        class Engine:
            def __init__(self,size):self.size=size;trial_sizes.append(size);self.accel=types.SimpleNamespace(device="cpu")
            def single(self,source,center,raw):
                self.assert_shape=center.shape[:2]==self.size[::-1]
                if not self.assert_shape:raise AssertionError('wrong trial grid')
                clock.now+=.10 if self.size[0]*self.size[1]<=129600 else .28
                return raw,None
            def close(self):closed.append(self.size)
        with patch.object(stab,'candidate',side_effect=lambda w,h,strength,size,mode:Engine(size)):
            selected=tuning.tune(clip,360,640,2,bridge.RAW_LIMIT_BYTES,infer,probe_submit,probe_finish,cancel,lambda:None,clock=clock)
        self.assertEqual(seen,[2,3,4]*(len(seen)//3));self.assertGreaterEqual(len(jobs),6);self.assertEqual(selected.size,(270,480));self.assertEqual(closed,trial_sizes);self.assertFalse(live);self.assertLess(clock.now,10)
        # Reproduce rc.7's cold-start timeout, followed by an actual timed-out
        # inference. The first geometry is consumed only once, startup excluded,
        # and the preferred backend remains locked even without a completed audit.
        warm_calls=[]
        def slow(sample):
            for j,frame in enumerate(sample):
                clock.now+=16.72 if j==0 else 20.1
                warm_calls.append(j)
                yield (frame.numpy()*255).astype(np.uint8)
        clock.now=0; jobs.clear()
        with self.assertLogs(tuning.log,level='INFO') as logged:
            self.assertEqual(tuning.tune(clip,360,640,2,bridge.RAW_LIMIT_BYTES,slow,probe_submit,probe_finish,cancel,lambda:None,clock=clock),tuning.Plan((270,480),'cpu_parallel'))
        self.assertEqual(warm_calls,[0,1]);self.assertEqual(len(jobs),1);self.assertFalse(live)
        self.assertTrue(any('warmup (excluded): 16.72s' in line for line in logged.output))
        self.assertTrue(any('Calibration: 20.10s' in line and 'selected=270x480/cpu_parallel' in line for line in logged.output))
        # A timed out browser probe must cancel all outstanding tickets and fall back.
        def fail(ticket,stats):raise TimeoutError('fake timeout')
        clock.now=0; jobs.clear()
        self.assertEqual(tuning.tune(clip,360,640,2,bridge.RAW_LIMIT_BYTES,infer,probe_submit,fail,cancel,lambda:None,clock=clock),tuning.Plan((270,480)))
        self.assertFalse(live)
    def test_live_tuner_mocked_render_production_count(self):
        clip=torch.nn.functional.interpolate(self.image.permute(0,3,1,2),size=(640,360),mode='bilinear',align_corners=False).permute(0,2,3,1).contiguous()
        m=Manager()
        with patch.object(tuning,'tune',wraps=tuning.tune) as tuner:
            a,_,_=self.run_node(clip[:3],stabilization_strength=True,meta_batch=m,prompt=prompt(0),video_info=info(3))
            locked=m._sharp_vr_stabilization['n'][2].size
            self.assertGreaterEqual(len(jobs),6);first_jobs=len(jobs);self.assertTrue(all(j['center_size']==locked for j in jobs[-3:]))
            m.outputs={'out':object()};m.has_closed_inputs=True
            b,_,_=self.run_node(clip[3:],stabilization_strength=True,meta_batch=m,prompt=prompt(1),video_info=info(2))
            self.assertEqual(tuner.call_count,1);self.assertEqual(len(jobs),first_jobs+2);self.assertTrue(all(j['center_size']==locked for j in jobs[-2:]))
        self.assertEqual(torch.cat([a,b]).shape,(5,640,720,3));self.assertFalse(live);self.assertFalse(m._sharp_vr_stabilization)
    def test_zero_residual_compositor_exact(self):
        from gaussian_stereo.ipd_redistribute import RedistributionComparison
        rng=np.random.default_rng(42)
        for w,h,size in [(810,1440,(270,480)),(320,180,(160,90))]:
            e=stab.candidate(w,h,size=size,mode='cpu_fast')
            try:
                eye=rng.integers(0,256,(h,w,3),dtype=np.uint8)
                shape=size[::-1];old=rng.normal(0,1,shape).astype(np.float32)
                field=rng.normal(0,1,shape).astype(np.float32)
                zero=np.zeros((*shape,2),np.float32)
                pair=(rng.normal(0,1,zero.shape).astype(np.float32),rng.random(shape,dtype=np.float32))
                for p in (None,pair):
                    expected=RedistributionComparison.compose(e,eye,old,field,zero,p)
                    np.testing.assert_array_equal(e.compose(eye,old,field,zero,p),expected)
                # A future non-zero residual must fall back to the reference.
                zero[shape[0]//2,shape[1]//2,0]=1.
                np.testing.assert_array_equal(e.compose(eye,old,field,zero,pair),RedistributionComparison.compose(e,eye,old,field,zero,pair))
            finally:e.close()
    def test_fast_engine_sequence_exact_cpu(self):
        rng=np.random.default_rng(85);w,h=240,144
        image=cv2.GaussianBlur(rng.integers(0,256,(h,w,3),dtype=np.uint8),(5,5),0)
        a=stab.candidate(w,h,mode='reference');b=stab.candidate(w,h,mode='cpu_fast')
        if a.accel.device!='cpu':a.close();b.close();self.skipTest('CPU-only equivalence test')
        try:
            for i in range(5):
                src=np.roll(image,i,axis=1);raw=np.concatenate((np.roll(src,2+i%3,axis=1),np.roll(src,-2-i%3,axis=1)),axis=1)
                np.testing.assert_array_equal(a.single(src,src,raw)[0],b.single(src,src,raw)[0])
        finally:a.close();b.close()
    def test_cpu_proposal_modes_ordered_parity(self):
        rng=np.random.default_rng(191);w,h=320,180
        im=cv2.GaussianBlur(rng.integers(0,256,(h,w,3),dtype=np.uint8),(5,5),0)
        for x in range(20,w-10,32):cv2.line(im,(x,10),(x+8,h-10),(220,220,220),3)
        modes=['reference','cpu_surface','cpu_proposals','cpu_parallel','cpu_full_parallel']
        engines=[stab.candidate(w,h,mode=m) for m in modes]
        if engines[0].accel.device!='cpu':
            for e in engines:e.close()
            self.skipTest('CPU parity regression')
        changed=False;active=False
        try:
            for i in range(6):
                src=np.roll(im,i,axis=1);raw=np.concatenate((np.roll(src,2+i%3,axis=1),np.roll(src,-2-i%3,axis=1)),axis=1)
                for e in engines:e.audit_fields=[]
                results=[e.single(src,src,raw) for e in engines]
                changed|=not np.array_equal(results[0][0],raw)
                active|=results[0][1]['stage_seconds']['surface_seconds']>0
                for j in range(1,len(engines)):
                    np.testing.assert_array_equal(results[0][0],results[j][0])
                    for (f,p),(g,q) in zip(engines[0].audit_fields,engines[j].audit_fields):
                        np.testing.assert_array_equal(f,g)
                        self.assertEqual(p is None,q is None)
                        if p is not None:
                            for a,b in zip(p,q):np.testing.assert_array_equal(a,b)
            self.assertTrue(changed);self.assertTrue(active)
        finally:
            for e in engines:e.close()
        self.assertIsNone(engines[-1].eye_pool)
    def test_planar_surface_exact(self):
        from gaussian_stereo.ipd_surface import propagate,propagate_scalar_planar
        rng=np.random.default_rng(523)
        for shape in ((33,49),(480,270),(270,480)):
            f=rng.normal(0,1,shape).astype(np.float32);d=rng.normal(0,1,shape).astype(np.float32);g=rng.integers(0,255,shape,dtype=np.uint8)
            domain=rng.random(shape)>.1;seeds=rng.random(shape)>.6
            for mask in (seeds,np.zeros_like(seeds)):
                a,sa=propagate(f,mask,domain,d,g);b,sb=propagate_scalar_planar(f,mask,domain,d,g)
                np.testing.assert_array_equal(a,b)
                self.assertEqual({k:v for k,v in sa.items() if k!='seconds'},{k:v for k,v in sb.items() if k!='seconds'})
    def test_difference_audit(self):
        a=np.zeros((4,6,3),np.uint8);b=a.copy();b[0,0,0]=2
        f=np.zeros((2,3),np.float32);g=f.copy();g[0,0]=.25
        ref={'outputs':[a,a],'fields':[[(f,None)],[(f,None)]]}
        alt={'outputs':[a,b],'fields':[[(f,None)],[(g,None)]]}
        d=tuning.difference_audit(ref,alt)
        self.assertFalse(d['exact']);self.assertEqual(d['rgb_max'],2);self.assertAlmostEqual(d['rgb_mae'],2/144,places=6);self.assertAlmostEqual(d['temporal_rgb_error_mae'],2/72,places=6);self.assertEqual(d['field_max_px'],.25)
        self.assertTrue(tuning.difference_audit(ref,ref)['exact'])
    def test_bounded_cpu_rounding_gate(self):
        a=np.zeros((32,64,3),np.uint8);b=a.copy();b[0,0,0]=1
        f=np.zeros((8,8),np.float32);g=f.copy();g[0,0]=.0000231
        ref={'outputs':[a,a], 'fields':[[(f,None),(f,None)]]*2}
        alt={'outputs':[a,b], 'fields':[[(g,None),(f,None)]]*2}
        audit=tuning.difference_audit(ref,alt)
        self.assertTrue(tuning.numerical_ok(audit));self.assertFalse(audit['exact'])
        for key,val in [('rgb_max',2),('rgb_mae',.011),('temporal_rgb_error_mae',.021),('field_max_px',.00011),('pair_target_max_px',.00011),('pair_weight_max',.000002),('pair_presence_mismatch',1),('complete',False)]:
            self.assertFalse(tuning.numerical_ok({**audit,key:val}),key)
        self.assertFalse(tuning.numerical_ok(tuning.difference_audit(ref,{'outputs':[a,b],'fields':[]})))
        g[0,0]=np.nan
        self.assertFalse(tuning.numerical_ok(tuning.difference_audit(ref,alt)))
    def test_preferred_backend_not_vetoed_by_invalid_timing(self):
        audit=dict(complete=True,exact=True,rgb_max=0,rgb_mae=0.,temporal_rgb_error_mae=0.,field_max_px=.00003,pair_target_max_px=0.,pair_weight_max=0.,pair_presence_mismatch=0)
        ref=dict(device='cuda',worker=.1964,wall=3.9789,inference_overlap_fraction=0.)
        preferred=dict(device='cuda',worker=.1978,wall=2.1749,inference_overlap_fraction=0.)
        self.assertTrue(tuning.preferred_ok(audit,ref,preferred,True))
        self.assertFalse(tuning.preferred_ok({**audit,'exact':False},ref,preferred,True))
        self.assertFalse(tuning.preferred_ok({**audit,'field_max_px':.001},ref,preferred,True))
        self.assertFalse(tuning.preferred_ok(audit,ref,{**preferred,'device':'cpu'},True))
        self.assertFalse(tuning.preferred_ok(audit,ref,preferred,False))
        self.assertFalse(tuning.faster(ref,preferred))
        self.assertFalse(tuning.grid_fits(ref,preferred,.22))
    def test_real_overlap_required_for_optional_speed_decisions(self):
        floor=dict(worker=.30,wall=1.2,inference_overlap_fraction=.6)
        faster=dict(worker=.27,wall=1.18,inference_overlap_fraction=.6)
        self.assertTrue(tuning.faster(floor,faster))
        self.assertFalse(tuning.faster(floor,{**faster,'inference_overlap_fraction':0.}))
        self.assertFalse(tuning.faster(floor,{**faster,'wall':1.3}))
        self.assertTrue(tuning.grid_fits(floor,{**floor,'worker':.31,'wall':1.22},.22))
        self.assertFalse(tuning.grid_fits(floor,{**floor,'worker':.34},.22))
        self.assertFalse(tuning.grid_fits(floor,{**floor,'wall':1.35},.22))
        self.assertFalse(tuning.grid_fits(floor,{**floor,'inference_overlap_fraction':0.},.22))
    def test_tuner_retains_preferred_when_overlap_unusable(self):
        clip=torch.zeros((7,640,360,3));clip[:,0,0,0]=torch.arange(7)/10
        modes=[]
        def infer(sample):
            for frame in sample:yield (frame.numpy()*255).astype(np.uint8)
        def probe_submit(geometry,size,timeout):return submit(geometry,None,None,center_size=size)
        class Engine:
            def __init__(self,size,mode):
                self.size=size;self.mode=mode;self.accel=types.SimpleNamespace(device='cuda');modes.append(mode)
            def single(self,source,center,raw):
                self.audit_fields=[(np.zeros(self.size[::-1],np.float32),None)]*2
                out=raw.copy();out[0,0,0]^=1;return out,None
            def close(self):pass
        with patch.object(stab,'candidate',side_effect=lambda w,h,strength,size,mode:Engine(size,mode)),patch.object(tuning,'MIN_INFERENCE_OVERLAP',1.1):
            plan=tuning.tune(clip,360,640,2,bridge.RAW_LIMIT_BYTES,infer,probe_submit,finish,cancel,lambda:None)
        self.assertEqual(plan,tuning.Plan((270,480),'cpu_parallel'))
        self.assertEqual(modes,['reference','cpu_parallel']);self.assertFalse(live)
    def test_preferred_default_and_cold_start_parity(self):
        clip=torch.zeros((3,640,360,3));calls=[];modes=[]
        class Clock:
            now=0.
            def __call__(self):return self.now
        clock=Clock()
        def infer(sample):
            for frame in sample:
                clock.now+=16.72 if not calls else .24;calls.append(1)
                yield (frame.numpy()*255).astype(np.uint8)
        def probe_submit(geometry,size,timeout):return submit(geometry,None,None,center_size=size)
        class Engine:
            def __init__(self,size,mode):
                self.size=size;self.mode=mode;self.accel=types.SimpleNamespace(device='cuda');modes.append(mode)
            def single(self,source,center,raw):
                self.audit_fields=[(np.zeros(self.size[::-1],np.float32),None)]*2
                clock.now+=.1
                out=raw.copy();out[0,0,0]=1 if self.mode=='reference' else 2 if mismatch else 1
                return out,None
            def close(self):pass
        for mismatch in (False,True):
            calls.clear();modes.clear();clock.now=0
            with patch.object(stab,'candidate',side_effect=lambda w,h,strength,size,mode:Engine(size,mode)),patch.object(tuning,'MIN_INFERENCE_OVERLAP',1.1):
                plan=tuning.tune(clip,360,640,2,bridge.RAW_LIMIT_BYTES,infer,probe_submit,finish,cancel,lambda:None,clock=clock)
            self.assertEqual(plan,tuning.Plan((270,480),'reference' if mismatch else 'cpu_parallel'))
            self.assertEqual(modes,['reference','cpu_parallel']);self.assertEqual(len(calls),6);self.assertFalse(live)
        self.assertEqual(tuning.tune(clip[:1],360,640,2,bridge.RAW_LIMIT_BYTES,infer,probe_submit,finish,cancel,lambda:None).mode,'cpu_parallel')
        self.assertEqual(tuning.CUTOFF_SECONDS,20.)
    def test_calibration_slow_worker_start_and_warmup_barrier(self):
        # rc.8 aborted at a one-second readiness wait, even with ample overall
        # time. The constructor here deliberately exceeds that hidden timeout.
        import time,ast
        clip=torch.zeros((3,640,360,3));events=[];calls=[]
        def infer(sample):
            for frame in sample:
                calls.append(1)
                if len(calls)>3:
                    events.append('replay');time.sleep(.09)
                yield (frame.numpy()*255).astype(np.uint8)
        def probe_submit(geometry,size,timeout):return submit(geometry,None,None,center_size=size)
        class Engine:
            def __init__(self,size,mode):
                self.size=size;self.mode=mode;self.accel=types.SimpleNamespace(device='cuda');self.n=0
                if mode=='cpu_parallel':time.sleep(1.15)
            def single(self,source,center,raw):
                self.n+=1
                if self.mode=='cpu_parallel':
                    events.append('warm' if self.n==1 else 'measured');time.sleep(.07)
                self.audit_fields=[(np.zeros(self.size[::-1],np.float32),None)]*2
                out=raw.copy();out[0,0,0]=1;return out,None
            def close(self):events.append('closed_'+self.mode)
        with patch.object(stab,'candidate',side_effect=lambda w,h,strength,size,mode:Engine(size,mode)),patch.object(tuning,'MIN_INFERENCE_OVERLAP',1.1),self.assertLogs(tuning.log,level='INFO') as logged:
            plan=tuning.tune(clip,360,640,2,bridge.RAW_LIMIT_BYTES,infer,probe_submit,finish,cancel,lambda:None)
        self.assertEqual(plan,tuning.Plan((270,480),'cpu_parallel'))
        line=next(l for l in logged.output if 'concurrent trials=' in l)
        trials=ast.literal_eval(line.split('concurrent trials=',1)[1].split(', selected=',1)[0]);alt=trials['270x480:cpu_parallel']
        self.assertTrue(alt['accepted']);self.assertGreater(alt['worker_warmup'],1.)
        self.assertGreater(alt['inference_overlap_fraction'],0.)
        self.assertLess(events.index('warm'),events.index('replay'));self.assertEqual(events.count('measured'),2)
        self.assertEqual(len(calls),6);self.assertIn('closed_cpu_parallel',events);self.assertFalse(live)
    def test_calibration_worker_warmup_deadline_cleanup(self):
        clip=torch.zeros((3,640,360,3));closed=[]
        class Clock:
            now=0.
            def __call__(self):return self.now
        clock=Clock()
        def infer(sample):
            for frame in sample:
                clock.now+=.2;yield (frame.numpy()*255).astype(np.uint8)
        def probe_submit(geometry,size,timeout):return submit(geometry,None,None,center_size=size)
        class Engine:
            def __init__(self,size,mode):self.size=size;self.mode=mode;self.accel=types.SimpleNamespace(device='cuda')
            def single(self,source,center,raw):
                self.audit_fields=[(np.zeros(self.size[::-1],np.float32),None)]*2
                if self.mode=='cpu_parallel':clock.now+=21.
                else:clock.now+=.1
                out=raw.copy();out[0,0,0]=1;return out,None
            def close(self):closed.append(self.mode)
        with patch.object(stab,'candidate',side_effect=lambda w,h,strength,size,mode:Engine(size,mode)):
            plan=tuning.tune(clip,360,640,2,bridge.RAW_LIMIT_BYTES,infer,probe_submit,finish,cancel,lambda:None,clock=clock)
        self.assertEqual(plan,tuning.Plan((270,480),'cpu_parallel'));self.assertEqual(len(jobs),3)
        self.assertEqual(closed,['reference','cpu_parallel']);self.assertFalse(live)
    def test_state_gap(self):
        m=Manager();e=types.SimpleNamespace(close=lambda:None);stab.put_state(m,'n',3,('sig',),e)
        with self.assertRaises(RuntimeError):stab.take_state(m,'n',4,('sig',),lambda:None)
        self.assertFalse(m._sharp_vr_stabilization)
if __name__=='__main__':unittest.main()
