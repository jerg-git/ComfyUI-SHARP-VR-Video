"""Bounded CPU staggering inside an experimental frame, no change to history.
A serial/parallel calibration checks exact DIS output parity and elapsed time.
No process-wide OpenCV thread settings are modified.
"""
import time
import cv2
import numpy as np

class ParallelCorrespondence:
    def __init__(self,estimator,pool):
        self.est=estimator;self.pool=pool
        self.reverse=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.reverse.setUseSpatialPropagation(True)
        self.mode='calibrating';self.samples=[];self.errors=[];self.calls=0;self.serial_seconds=0.;self.parallel_seconds=0.;self.calibration_extra_seconds=0.
    def _serial(self,a,b):
        return self.est.flow(a,b),self.est.flow(b,a)
    def _parallel(self,a,b):
        def reverse():return np.nan_to_num(self.reverse.calc(b,a,None),nan=0.,posinf=0.,neginf=0.)
        future=self.pool.submit(reverse)
        try:f=self.est.flow(a,b)
        finally:r=future.result()
        return f,r
    def __call__(self,a,b,horizontal=False):
        self.calls+=1
        if self.mode=='calibrating':
            # Return the original serial result during calibration. Alternate
            # timing order to avoid favoring the warmed-up implementation.
            funcs=[('serial',self._serial),('parallel',self._parallel)]
            if len(self.samples)%2:funcs.reverse()
            vals={};times={}
            for key,fn in funcs:
                t=time.perf_counter()
                try:vals[key]=fn(a,b)
                except Exception as exc:
                    if key=='serial':raise
                    self.errors.append(str(exc));self.mode='serial_parallel_error'
                    f,r=vals['serial'] if 'serial' in vals else self._serial(a,b)
                    return self.est._correspondence_check(a,b,f,r,horizontal)
                times[key]=time.perf_counter()-t
            equal=all(np.array_equal(x,y) for x,y in zip(vals['serial'],vals['parallel']))
            self.samples.append(dict(**times,exact=equal));self.calibration_extra_seconds+=times['parallel']
            f,r=vals['serial']
            if not equal:self.mode='serial_parity_failed'
            elif len(self.samples)>=4:
                s=sum(v['serial'] for v in self.samples);p=sum(v['parallel'] for v in self.samples)
                self.mode='parallel' if p<s*.95 else 'serial'
        elif self.mode=='parallel':
            t=time.perf_counter()
            try:f,r=self._parallel(a,b)
            except Exception as exc:
                self.errors.append(str(exc));self.mode='serial_parallel_error';f,r=self._serial(a,b)
            self.parallel_seconds+=time.perf_counter()-t
        else:
            t=time.perf_counter();f,r=self._serial(a,b);self.serial_seconds+=time.perf_counter()-t
        return self.est._correspondence_check(a,b,f,r,horizontal)
    def report(self):
        return dict(mode=self.mode,errors=self.errors,calibration=self.samples,calls=self.calls,serial_seconds=self.serial_seconds,parallel_seconds=self.parallel_seconds,calibration_extra_seconds=self.calibration_extra_seconds)
