"""Private experiment: source-motion transported binocular disparity filtering.

No geometry or renderer changes. All flow is computed at analysis resolution;
only the final horizontal resampling runs at full eye resolution.
"""
import cv2
import numpy as np


def sample(img, x, y, interpolation=cv2.INTER_LINEAR):
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), interpolation,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class DisparityStabilizer:
    strengths = (0.5, 0.8)

    def __init__(self, eye_w, eye_h, analysis_size, guard=False):
        self.guard = guard
        self.w, self.h = eye_w, eye_h
        self.aw, self.ah = analysis_size
        self.x, self.y = np.meshgrid(np.arange(self.aw, dtype=np.float32),
                                     np.arange(self.ah, dtype=np.float32))
        self.full_x, self.full_y = np.meshgrid(np.arange(eye_w, dtype=np.float32),
                                               np.arange(eye_h, dtype=np.float32))
        self.scale = eye_w / self.aw
        if not hasattr(cv2, 'DISOpticalFlow_create'):
            raise RuntimeError('Stabilization test requires OpenCV with DIS optical flow')
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.dis.setUseSpatialPropagation(True)
        self.prev_source = None
        self.prev_valid = None
        self.filtered = {}
        self.accel = None
        self.flow_cache = None
        self.edge_fade = np.clip(np.minimum(self.full_x,self.w-1-self.full_x)/10.,0.,1.)

    def gray(self, rgb):
        return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (self.aw, self.ah),
                          interpolation=cv2.INTER_AREA)

    def flow(self, a, b):
        if self.accel is not None: return self.accel.flow(self.dis,a,b,self.flow_cache)
        f = self.dis.calc(a, b, None)
        return np.nan_to_num(f, nan=0., posinf=0., neginf=0.)

    def inside(self, x, y):
        return (x >= 2) & (x < self.aw-2) & (y >= 2) & (y < self.ah-2)

    def correspondence(self, a, b, horizontal=False):
        f = self.flow(a, b)
        r = self.flow(b, a)
        if self.accel is not None:
            return self.accel.timed('correspondence_checks',lambda:self._correspondence_check(a,b,f,r,horizontal))
        return self._correspondence_check(a,b,f,r,horizontal)

    def _correspondence_check(self,a,b,f,r,horizontal):
        x, y = self.x+f[...,0], self.y+f[...,1]
        back = sample(r, x, y)
        photo = np.abs(a.astype(np.float32)-sample(b, x, y).astype(np.float32))
        valid = self.inside(x, y) & (np.linalg.norm(f+back, axis=2) < 1.0) & (photo < 25)
        if horizontal:
            valid &= np.abs(f[...,1]) < 1.0
        return f, r, valid

    def warp(self, eye, inverse, correction, valid, diagnostics=None):
        # Map raw eye pixels back to the center grid. Small inverse-warp
        # approximation: output x samples raw x minus desired displacement.
        cx, cy = self.x+inverse[...,0], self.y+inverse[...,1]
        weight = sample(valid.astype(np.float32), cx, cy)
        dx = sample(correction, cx, cy) * (weight > .95)
        if getattr(self,'capture_redistribution',False):
            known=sample(self.redistribution_safe.astype(np.float32),cx,cy)>.95
            geom=sample(self.redistribution_geometry.astype(np.float32),cx,cy)>.95
            z=sample(self.redistribution_depth,cx,cy)*self.scale
            self.redistribution_fields.append((dx*self.scale,known&(weight>.95),(self._packed_eye_gray if getattr(self,"proxy_only",False) else self.gray(eye)),z,geom))
        if getattr(self,"proxy_only",False):return eye
        if getattr(self,"defer_warp",False):
            from .ipd_deformation_guard import DISPARITY_SLOPE
            field,info=self.accel.guard_low(dx*self.scale,DISPARITY_SLOPE,self.w,self.h,10.,horizontal=True)
            self.eye_fields.append(field)
            if diagnostics is not None:diagnostics.update(info)
            return eye
        if getattr(self,'low_grid',False):
            from .ipd_deformation_guard import DISPARITY_SLOPE
            out,_,info=self.accel.warp_low(eye,dx*self.scale,DISPARITY_SLOPE,self.full_x,self.full_y,10.,horizontal=True)
            if diagnostics is not None:diagnostics.update(info)
            return out
        dx = cv2.resize(dx, (self.w,self.h), interpolation=cv2.INTER_LINEAR)*self.scale
        # Keep border pixels original; do not synthesize missing content.
        dx *= self.edge_fade
        if self.guard:
            from .ipd_deformation_guard import limit_component, field_stats, DISPARITY_SLOPE
            before = dx
            if self.accel is not None:
                out,dx,_=self.accel.warp(eye,dx,None,DISPARITY_SLOPE,self.full_x,self.full_y)
                if diagnostics is not None: diagnostics.update(field_stats(before,dx))
                return out
            dx = limit_component(dx, DISPARITY_SLOPE)
            if diagnostics is not None: diagnostics.update(field_stats(before, dx))
        return cv2.remap(eye, self.full_x-dx, self.full_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def apply(self, source, center_rgb, target_rgb, prepared=None, precomputed_stereo=None):
        src, center, eye_grays = prepared if prepared is not None else (self.gray(source),self.gray(center_rgb[:,:self.w]),None)
        self.eye_fields=[];self.shared_motion=None;self.shared_stereo=None
        if getattr(self,"capture_redistribution",False):self.redistribution_fields=[]
        left, right = target_rgb[:,:self.w], target_rgb[:,self.w:]
        lg,rg=eye_grays if eye_grays is not None else (self.gray(left),self.gray(right))
        if precomputed_stereo is None:
            lf, li, lv = self.correspondence(center, lg, horizontal=True)
            rf, ri, rv = self.correspondence(center, rg, horizontal=True)
        else:
            (lf,li,lv),(rf,ri,rv)=precomputed_stereo
        if getattr(self,"defer_warp",False) or getattr(self,"capture_shared",False):
            self.shared_stereo=((lf,li),(rf,ri))
        # Signed half-disparity. Left and right get equal/opposite correction;
        # the estimated cyclopean midpoint is not deliberately moved.
        raw = (lf[...,0]-rf[...,0])*.5
        valid = lv & rv & (np.abs(lf[...,0]+rf[...,0]) < 3.)
        geometry = valid.copy()
        # Avoid low-texture and boundary pixels: flow there is underconstrained.
        texture = cv2.boxFilter(cv2.Sobel(center,cv2.CV_32F,1,0,ksize=3)**2 +
                               cv2.Sobel(center,cv2.CV_32F,0,1,ksize=3)**2,-1,(9,9))
        valid &= texture > 64.
        cut = self.prev_source is not None and float(cv2.absdiff(src,self.prev_source).mean()) > 45.
        reset = self.prev_source is None or cut
        if not reset:
            motion, reverse_motion, mv = self.correspondence(src,self.prev_source)
            self.shared_motion=(motion,reverse_motion,mv)
            px, py = self.x+motion[...,0], self.y+motion[...,1]
            hist_ok = (sample(self.prev_valid.astype(np.float32),px,py) > .95)
            use = valid & mv & hist_ok
        else:
            use = np.zeros_like(valid)
        outputs, diagnostics = {}, {}
        for strength in self.strengths:
            if reset:
                delta = np.zeros_like(raw)
                safe = use
            else:
                history = sample(self.filtered[strength],px,py)
                # Bounded temporal correction. Reject large innovations rather
                # than dragging a newly visible object to an old depth.
                innovation = history-raw
                safe = use & (np.abs(innovation)*self.scale <= 12.)
                cap = 6. * min(1., strength/.8) / self.scale if getattr(self, "scale_cap_with_strength", False) else 6./self.scale
                delta = np.where(safe, np.clip(strength*innovation,-cap,cap),0.)
            surface_stats = None
            warp_valid = valid
            if getattr(self, "surface", False) and not reset:
                from .ipd_surface import propagate
                # Extend only over stereo-matched geometry, not across depth edges.
                # Reject large known innovations even if the texture is weak.
                domain = geometry & mv & ((~hist_ok) | (np.abs(innovation)*self.scale <= 12.))
                delta, surface_stats = (self.accel.propagate if self.accel is not None else propagate)(delta*self.scale,safe,domain,raw*self.scale,center)
                delta /= self.scale
                warp_valid = domain
            else:
                # Original confidence feathering, unchanged in control branches.
                delta = cv2.GaussianBlur(delta,(5,5),0.8) * safe
            guard_stats = {}
            if self.guard:
                from .ipd_deformation_guard import depth_safe, limit_component, field_stats, DISPARITY_SLOPE
                before = delta*self.scale
                # Surface branch blocks cross-depth propagation on the graph,
                # instead of erasing every pixel adjacent to a depth edge.
                # The same center and final eye slope limits still apply.
                allowed = warp_valid if getattr(self,"surface",False) else depth_safe(raw, warp_valid, self.scale)
                coherent = np.where(allowed, before, 0.)
                delta = (self.accel.limit if self.accel is not None else limit_component)(coherent, DISPARITY_SLOPE, self.scale, self.h/self.ah)/self.scale
                guard_stats["center"] = field_stats(before, delta*self.scale)
            self.filtered[strength] = raw+delta
            if getattr(self,'capture_redistribution',False):
                self.redistribution_safe=safe;self.redistribution_geometry=geometry;self.redistribution_depth=raw
            left_stats, right_stats = {}, {}
            if np.any(delta):
                if getattr(self,"proxy_only",False):self._packed_eye_gray=lg
                a=self.warp(left,li,delta,warp_valid,left_stats)
                if getattr(self,"proxy_only",False):self._packed_eye_gray=rg
                b=self.warp(right,ri,-delta,warp_valid,right_stats)
                outputs[strength] = target_rgb if getattr(self,"defer_warp",False) else np.concatenate((a,b),axis=1)
            else:
                outputs[strength] = target_rgb
                if getattr(self,"defer_warp",False):self.eye_fields=[np.zeros_like(raw),np.zeros_like(raw)]
            if self.guard:
                guard_stats.update(left=left_stats,right=right_stats)
            values = np.abs(delta[valid])*self.scale
            diagnostics[str(strength)] = dict(
                correction_p95_px=float(np.percentile(values,95)) if values.size else None,
                corrected_fraction=float(np.mean(np.abs(delta)*self.scale > .05)),
                estimated_raw_abs_half_disparity_median_px=float(np.median(np.abs(raw[valid]))*self.scale) if valid.any() else None,
                estimated_filtered_abs_half_disparity_median_px=float(np.median(np.abs(self.filtered[strength][valid]))*self.scale) if valid.any() else None)
            if self.guard: diagnostics[str(strength)]["deformation_guard"] = guard_stats
            if surface_stats is not None: diagnostics[str(strength)]["surface"] = surface_stats
        self.prev_source, self.prev_valid = src, valid
        return outputs, dict(reset=bool(reset), cut=bool(cut), stereo_valid_fraction=float(valid.mean()),
                             temporal_valid_fraction=float(use.mean()), strengths=diagnostics)
