"""Conservative chunk-boundary scheduling of identical CPU eye proposals.
No global thread settings, history changes, duplicate frames or GPU switches.
Natural consecutive chunks are not controlled A/Bs; only retain a substantial
observed throughput gain under approximately similar workload.
"""
import os

class EyeSchedule:
    def __init__(self):
        self.mode='parallel';self.baseline=None;self.cooldown=0;self.reason='initial_parallel'
    def begin(self):
        override=os.environ.get('SHARP_VR_STAB_EYES','auto')
        if os.environ.get('SHARP_VR_STAB_LEGACY')=='1':return 'parallel','legacy_override'
        if override in ('parallel','serial'):return override,'manual_override'
        return self.mode,self.reason
    def finish(self,metrics):
        if os.environ.get('SHARP_VR_STAB_LEGACY')=='1' or os.environ.get('SHARP_VR_STAB_EYES','auto') in ('parallel','serial'):return
        if metrics['frames']<16:return
        wall=metrics['completion'];worker=metrics['worker'];wait=metrics['queue_wait']
        if self.baseline is not None:
            a=self.baseline;self.baseline=None
            # Do not attribute a scene-complexity shift to the scheduling change.
            similar=all(abs(metrics[k]-a[k])<=max(.15*a[k],floor) for k,floor in [('lines',12.),('reconstruct',.025),('browser',.025)])
            if similar and wall<=a['completion']*.95 and worker<=a['worker']*1.05:
                self.mode='serial';self.reason='retained_serial_observed_gain'
            else:self.mode='parallel';self.reason='reverted_serial_no_clear_gain_or_changed_workload'
            self.cooldown=4;return
        if self.cooldown:self.cooldown-=1;return
        if self.mode=='serial':
            # If serial becomes the limiting stage, test parallel again rather
            # than permanently committing to a scene-specific result.
            if wait>.035 and worker>=wall*.9:
                self.mode='parallel';self.reason='serial_backpressure_return_to_parallel';self.cooldown=4
            return
        if wait>.025 and worker>=wall*.9:
            self.baseline=dict(metrics);self.mode='serial';self.reason='probe_serial_next_chunk_backpressure'
